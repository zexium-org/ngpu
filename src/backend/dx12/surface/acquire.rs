use super::helpers::{wait_for_fence, wait_frame_latency};
use super::{
    Context, ContextHandle, DeviceHandle, Dx12State, FrameToken, MutexExt, Result, RwLockExt,
    SurfaceHandle, SwapchainImageHandle, TextureFlags, TextureFormat, TextureHandle, TextureKind,
    dxgi_to_format, saturating_u32, texture,
};

/// Binds the per-buffer UAV scratch texture for `frame.texture()`; backbuffers
/// cannot be UAVs, so `present` copies scratch to backbuffer.
pub(in crate::backend::dx12) fn acquire(
    state: &mut Dx12State,
    surface_handle: SurfaceHandle,
    ctx: ContextHandle,
) -> Result<(SwapchainImageHandle, u32)> {
    anyhow::ensure!(
        state
            .resources
            .surfaces
            .get(&surface_handle)
            .is_none_or(|s| s.current_image_index.is_none()),
        "surface already has an acquired image; present or abandon it first"
    );

    let (present_slot, device_handle, waitable, prev_fence) = {
        let surface = state
            .resources
            .surfaces
            .get(&surface_handle)
            .context("Invalid surface handle")?;
        let present_slot = surface.current_frame;
        (
            present_slot,
            surface.device_handle,
            surface.frame_latency_waitable.as_ref().map(|h| h.0),
            surface.frame_sync(present_slot)?.fence_value,
        )
    };

    if let Some(waitable_handle) = waitable {
        let _tz = crate::tracy_zone!("surface.acquire.dxgi_wait");
        wait_frame_latency(waitable_handle)?;
    }

    if prev_fence > 0 {
        {
            let _tz = crate::tracy_zone!("surface.acquire.fence_wait");
            let logical_device = state
                .devices
                .logical
                .get(&device_handle)
                .context("Surface's device is invalid")?;
            wait_for_fence(&logical_device.fence, prev_fence)?;
        }
        if let Some(sync) = state
            .resources
            .surfaces
            .get_mut(&surface_handle)
            .and_then(|surf| surf.frame_sync.get_mut(present_slot))
        {
            sync.fence_value = 0;
        }
    }

    if let Some(device) = state.devices.logical.get(&device_handle) {
        let _tz = crate::tracy_zone!("surface.acquire.deletion_queue");
        device.process_deletion_queue_up_to(&state.contexts.fences);
    }

    let surface = state
        .resources
        .surfaces
        .get_mut(&surface_handle)
        .context("Invalid surface handle")?;

    surface.frame_sync_mut(present_slot)?.render_pass_submitted = false;
    surface.pending_frame_compute.clear();

    let image_index = unsafe { surface.swapchain.GetCurrentBackBufferIndex() };
    surface.current_image_index = Some(image_index);

    let width = surface.width;
    let height = surface.height;
    let dxgi_format = surface.format;
    let ngpu_format = dxgi_to_format(dxgi_format).unwrap_or(TextureFormat::Bgra8Unorm);
    let idx = image_index as usize;

    let tex_handle = {
        let _tz = crate::tracy_zone!("surface.acquire.ensure_scratch");
        ensure_compute_scratch_texture(
            state,
            surface_handle,
            idx,
            width,
            height,
            ngpu_format,
            device_handle,
        )?
    };

    {
        let surface = state
            .resources
            .surfaces
            .get_mut(&surface_handle)
            .context("Invalid surface handle")?;
        surface.current_texture_handle = Some(tex_handle);
        surface.pending_acquire_count = surface.pending_acquire_count.saturating_add(1);
        surface.current_frame = (present_slot + 1) % surface.frames_in_flight.get() as usize;
    }

    if let Some(sc_arc) = state.contexts.map.read_unpoisoned().get(&ctx) {
        sc_arc
            .lock_unpoisoned()
            .signal_queue
            .push(crate::signal::Signal::SwapchainAcquired { image_index });
    }

    Ok((
        SwapchainImageHandle::from_raw(u64::from(image_index) + 1),
        saturating_u32(present_slot),
    ))
}

pub(in crate::backend::dx12) fn submit_frame(
    state: &mut Dx12State,
    frame: &FrameToken,
) -> Result<u64> {
    let device_handle = state
        .resources
        .surfaces
        .get(&frame.surface)
        .context("Invalid surface handle")?
        .device_handle;

    let pending = {
        let surf = state
            .resources
            .surfaces
            .get_mut(&frame.surface)
            .context("Invalid surface handle")?;
        std::mem::take(&mut surf.pending_frame_compute)
    };

    if !pending.is_empty() {
        return super::super::compute::submit(state, frame.context, pending, None);
    }

    let dev = state
        .devices
        .logical
        .get(&device_handle)
        .context("Surface's device is invalid")?;
    Ok(dev
        .timeline_next
        .load(std::sync::atomic::Ordering::Relaxed)
        .saturating_sub(1))
}

/// Flip-model backbuffers need no discard present: the buffer returns on
/// the next `Present`/`ResizeBuffers`. Reset the acquired record and
/// settle bookkeeping exactly once; no acquired image is a no-op.
pub(in crate::backend::dx12) fn abandon_frame(
    state: &mut Dx12State,
    surface_handle: SurfaceHandle,
    ctx: ContextHandle,
) {
    let Some(surface) = state.resources.surfaces.get_mut(&surface_handle) else {
        return;
    };
    let Some(image_index) = surface.current_image_index.take() else {
        return;
    };
    surface.current_texture_handle = None;
    surface.pending_frame_compute.clear();
    surface.pending_acquire_count = surface.pending_acquire_count.saturating_sub(1);
    if let Some(sc_arc) = state.contexts.map.read_unpoisoned().get(&ctx) {
        sc_arc
            .lock_unpoisoned()
            .signal_queue
            .push(crate::signal::Signal::SwapchainReturned { image_index });
    }
}

pub(in crate::backend::dx12) fn frame_texture(
    state: &Dx12State,
    surface_handle: SurfaceHandle,
) -> Option<TextureHandle> {
    state
        .resources
        .surfaces
        .get(&surface_handle)
        .and_then(|s| s.current_texture_handle)
}

fn ensure_compute_scratch_texture(
    state: &mut Dx12State,
    surface_handle: SurfaceHandle,
    idx: usize,
    width: u32,
    height: u32,
    format: TextureFormat,
    device_handle: DeviceHandle,
) -> Result<TextureHandle> {
    let reuse = {
        let surface = state
            .resources
            .surfaces
            .get(&surface_handle)
            .context("Invalid surface handle")?;
        let slot = surface.compute_scratch_textures.get(idx).copied().flatten();
        if let Some(h) = slot {
            {
                let textures_read = state.resources.textures.read_unpoisoned();
                if let Some(tex) = textures_read.entries.get(&h)
                    && tex.width == width
                    && tex.height == height
                    && tex.format == format
                {
                    return Ok(h);
                }
            }
            Some(h)
        } else {
            None
        }
    };

    if let Some(old) = reuse {
        texture::destroy(state, old);
        let surface = state
            .resources
            .surfaces
            .get_mut(&surface_handle)
            .context("Invalid surface handle")?;
        if let Some(entry) = surface.compute_scratch_textures.get_mut(idx) {
            *entry = None;
        }
    }

    let h = texture::create(
        state,
        device_handle,
        crate::backend::TextureExtent::single_level(width, height),
        format,
        TextureKind::Direct,
        TextureFlags::empty(),
    )?;
    let surface = state
        .resources
        .surfaces
        .get_mut(&surface_handle)
        .context("Invalid surface handle")?;
    *surface
        .compute_scratch_textures
        .get_mut(idx)
        .context("Scratch texture index out of range")? = Some(h);
    Ok(h)
}
