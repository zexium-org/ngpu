use super::super::super::{DeviceHandle, SurfaceHandle, SwapchainImageHandle, TextureHandle};
use super::super::mtl;
use super::super::objc_id::{id, nil};
use super::super::types::{MAX_FRAMES_IN_FLIGHT, MetalState};
use crate::checked::{CheckedAt, sat_u32_from_f64};
use crate::sync::MutexExt;
use crate::types::TextureFormat;
use anyhow::{Context, Result};
use objc2::msg_send;
use objc2::rc::autoreleasepool;
use objc2::runtime::AnyObject;
use objc2_foundation::NSSize;

struct AcquireSlot {
    device_handle: DeviceHandle,
    width: u32,
    height: u32,
    format: TextureFormat,
    frame_slot: usize,
    bindless_slot: u32,
}

fn begin_acquire(state: &mut MetalState, surface: SurfaceHandle) -> Result<AcquireSlot> {
    let ss = state
        .resources
        .surfaces
        .get_mut(&surface)
        .context("Invalid surface handle")?;
    // Zero area (created or resized to zero, or drawableSize collapsed)
    // is Occluded, not a 1x1 frame or a Timeout from nextDrawable.
    anyhow::ensure!(
        ss.width > 0 && ss.height > 0,
        crate::error::SurfaceError::Occluded
    );
    let layer = ss.layer as id;
    let size: NSSize = unsafe { msg_send![layer, drawableSize] };
    ss.width = sat_u32_from_f64(size.width);
    ss.height = sat_u32_from_f64(size.height);
    anyhow::ensure!(
        ss.width > 0 && ss.height > 0,
        crate::error::SurfaceError::Occluded
    );
    ss.current_frame = (ss.current_frame + 1) % MAX_FRAMES_IN_FLIGHT;
    let frame_slot = ss.current_frame;
    Ok(AcquireSlot {
        device_handle: ss.device_handle,
        width: ss.width,
        height: ss.height,
        format: ss.format,
        frame_slot,
        bindless_slot: *ss.bindless_storage_slots.at(frame_slot)?,
    })
}

fn wait_for_slot(
    state: &MetalState,
    surface: SurfaceHandle,
    ctx: super::super::ContextHandle,
    device_handle: DeviceHandle,
    frame_slot: usize,
) -> Result<()> {
    const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

    let ss = state
        .resources
        .surfaces
        .get(&surface)
        .context("Invalid surface handle")?;
    let mut slot_busy_until = *ss.bindless_slot_last_use.at(frame_slot)?;
    if ss.drawable_slots.at(frame_slot)?.is_some()
        && let Some(sc_arc) = state.contexts.map.get(&ctx)
    {
        slot_busy_until = slot_busy_until.max(
            sc_arc
                .lock_unpoisoned()
                .last_committed_timeline
                .unwrap_or(0),
        );
    }
    if slot_busy_until <= super::super::context::device_retired(state, device_handle) {
        return Ok(());
    }
    let _wz = crate::tracy_zone!("mtl.surface.acquire.wait_slot");
    anyhow::ensure!(
        super::super::context::wait_until_device_seq_at_least(
            state,
            device_handle,
            slot_busy_until,
            TIMEOUT,
        ),
        "surface acquire timed out waiting for timeline {slot_busy_until} to free bindless slot"
    );
    Ok(())
}

fn release_unpresented_drawable(
    state: &mut MetalState,
    surface: SurfaceHandle,
    frame_slot: usize,
) -> Result<()> {
    if let Some(tex_handle) = state
        .resources
        .surfaces
        .get(&surface)
        .map(|s| s.drawable_texture_handles.at(frame_slot).copied())
        .transpose()?
        .flatten()
    {
        tracing::warn!("Previous drawable in slot {frame_slot} was not presented; cleaning up");
        super::registry::unregister_surface_texture(state, tex_handle);
    }
    if let Some(ss) = state.resources.surfaces.get_mut(&surface) {
        if let Some(d) = ss.drawable_slots.at_mut(frame_slot)?.take() {
            unsafe {
                let (): () = msg_send![d as id, release];
            }
        }
        *ss.drawable_texture_handles.at_mut(frame_slot)? = None;
    }
    Ok(())
}

fn next_drawable(
    state: &mut MetalState,
    layer: id,
    slot: &AcquireSlot,
) -> Result<(*mut std::ffi::c_void, TextureHandle)> {
    autoreleasepool(|_| {
        let _dz = crate::tracy_zone!("mtl.surface.nextDrawable");
        let drawable: id = unsafe { msg_send![layer, nextDrawable] };

        if super::super::api_log::enabled() {
            super::super::api_log::log_next_drawable(drawable != nil);
        }
        anyhow::ensure!(drawable != nil, crate::error::SurfaceError::Timeout);
        unsafe {
            let () = msg_send![drawable, retain];
        }

        let texture_ptr: *mut AnyObject = unsafe { msg_send![drawable, texture] };
        let texture: &mtl::TextureRef = unsafe { &*(texture_ptr as *const mtl::TextureRef) };
        match super::registry::register_surface_texture(
            state,
            slot.device_handle,
            texture,
            slot.width,
            slot.height,
            slot.format,
            slot.bindless_slot,
        ) {
            Ok(tex_handle) => Ok((drawable.cast::<std::ffi::c_void>(), tex_handle)),
            Err(error) => {
                // The retain above is ours until record_acquired takes it.
                unsafe {
                    let (): () = msg_send![drawable, release];
                }
                Err(error)
            }
        }
    })
}

fn record_acquired(
    state: &mut MetalState,
    surface: SurfaceHandle,
    frame_slot: usize,
    drawable_ptr: *mut std::ffi::c_void,
    tex_handle: TextureHandle,
) -> Result<u32> {
    let ss = state
        .resources
        .surfaces
        .get_mut(&surface)
        .context("Invalid surface handle")?;
    let image_index = u32::try_from(frame_slot)?;
    *ss.drawable_slots.at_mut(frame_slot)? = Some(drawable_ptr);
    *ss.drawable_texture_handles.at_mut(frame_slot)? = Some(tex_handle);
    ss.current_texture_handle = Some(tex_handle);
    ss.last_acquired_image_index = Some(image_index);
    ss.pending_acquire_count = ss.pending_acquire_count.saturating_add(1);
    Ok(image_index)
}

/// `nextDrawable` in an autorelease pool; exactly one drawable and one texture
/// ref retained before the pool drains. Handle valid until `present()`.
pub(in crate::backend::metal) fn acquire(
    state: &mut MetalState,
    surface: SurfaceHandle,
    ctx: super::super::ContextHandle,
) -> Result<(SwapchainImageHandle, u32)> {
    let _tz = crate::tracy_zone!("mtl.surface.acquire");

    let slot = begin_acquire(state, surface)?;
    wait_for_slot(state, surface, ctx, slot.device_handle, slot.frame_slot)?;
    release_unpresented_drawable(state, surface, slot.frame_slot)?;

    let layer = state
        .resources
        .surfaces
        .get(&surface)
        .context("Invalid surface handle")?
        .layer as id;
    let (drawable_ptr, tex_handle) = next_drawable(state, layer, &slot)?;
    let image_index =
        match record_acquired(state, surface, slot.frame_slot, drawable_ptr, tex_handle) {
            Ok(image_index) => image_index,
            Err(error) => {
                super::registry::unregister_surface_texture(state, tex_handle);
                unsafe {
                    let (): () = msg_send![drawable_ptr as id, release];
                }
                return Err(error);
            }
        };

    if let Some(sc_arc) = state.contexts.map.get(&ctx) {
        sc_arc
            .lock_unpoisoned()
            .signal_queue
            .push(crate::signal::Signal::SwapchainAcquired { image_index });
    }

    if let Some(ld) = state.devices.logical.get(&slot.device_handle) {
        if let Some(sc_arc) = state.contexts.map.get(&ctx) {
            super::super::drain_context_deletion_queue_to_signaled(sc_arc);
        }
        let retired = super::super::context::device_retired(state, slot.device_handle);
        ld.process_deletion_queue_up_to(
            retired,
            Some(&super::super::context::snapshot_context_completed_values(
                state,
                slot.device_handle,
            )),
        );
    }

    Ok((image_index as SwapchainImageHandle, image_index))
}

/// Releases the retained drawable through the existing unpresented-drawable
/// path and settles bookkeeping exactly once; no acquired drawable (e.g.
/// present already took it) is a no-op.
pub(in crate::backend::metal) fn abandon_frame(
    state: &mut MetalState,
    surface: SurfaceHandle,
    ctx: super::super::ContextHandle,
) -> Result<()> {
    let Some((image_index, frame_slot)) = state.resources.surfaces.get(&surface).and_then(|s| {
        s.last_acquired_image_index
            .map(|index| (index, s.current_frame))
    }) else {
        return Ok(());
    };
    release_unpresented_drawable(state, surface, frame_slot)?;
    if let Some(ss) = state.resources.surfaces.get_mut(&surface) {
        ss.last_acquired_image_index = None;
        ss.current_texture_handle = None;
        ss.frame_pending_gpu_commands.clear();
        ss.pending_acquire_count = ss.pending_acquire_count.saturating_sub(1);
    }
    if let Some(sc_arc) = state.contexts.map.get(&ctx) {
        sc_arc
            .lock_unpoisoned()
            .signal_queue
            .push(crate::signal::Signal::SwapchainReturned { image_index });
    }
    Ok(())
}

pub(in crate::backend::metal) fn frame_texture(
    state: &MetalState,
    surface: SurfaceHandle,
) -> Option<TextureHandle> {
    state
        .resources
        .surfaces
        .get(&surface)
        .and_then(|s| s.current_texture_handle)
}
