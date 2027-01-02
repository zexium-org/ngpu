use super::helpers::{name_backbuffers, resolve_present_mode, wait_for_gpu};
use super::{
    Context, DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING,
    DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT, Dx12State, ID3D12Resource, IDXGISwapChain3,
    Result, SurfaceHandle, TextureFormat, TextureHandle, dxgi_to_format, texture,
};

fn collect_backbuffers(
    swapchain: &IDXGISwapChain3,
    buffer_count: u32,
) -> Result<Vec<ID3D12Resource>> {
    let mut buffers = Vec::with_capacity(buffer_count as usize);
    for i in 0..buffer_count {
        buffers.push(unsafe { swapchain.GetBuffer(i) }.context("Failed to get swapchain buffer")?);
    }
    Ok(buffers)
}

pub(in crate::backend::dx12) fn resize(
    state: &mut Dx12State,
    surface_handle: SurfaceHandle,
    width: u32,
    height: u32,
) -> Result<()> {
    anyhow::ensure!(
        width > 0 && height > 0,
        "DX12 surface resize requires a nonzero size (zero area is Occluded at the API layer)"
    );
    let (device_handle, surface_format, buffer_count) = {
        let surface = state
            .resources
            .surfaces
            .get(&surface_handle)
            .context("Invalid surface handle")?;
        (
            surface.device_handle,
            surface.format,
            surface.swapchain_buffer_count(),
        )
    };

    // Drain worker, context queues, and device queue before touching
    // the swapchain; on failure the surface is left exactly as it was.
    {
        let logical_device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Surface's device is invalid")?
            .clone();
        wait_for_gpu(state, device_handle, &logical_device)
            .context("Failed to drain GPU before surface resize")?;
    }

    let resize_flags = {
        let mut flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
        if state.allow_tearing {
            flags = DXGI_SWAP_CHAIN_FLAG(flags.0 | DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0);
        }
        flags
    };

    // ResizeBuffers requires every backbuffer reference released first.
    let swapchain = {
        let surface = state
            .resources
            .surfaces
            .get_mut(&surface_handle)
            .context("Invalid surface handle")?;
        surface.current_texture_handle = None;
        surface.current_image_index = None;
        let old_buffers = std::mem::take(&mut surface.render_targets);
        drop(old_buffers);
        surface.swapchain.clone()
    };

    if let Err(e) = unsafe {
        swapchain.ResizeBuffers(buffer_count, width, height, surface_format, resize_flags)
    } {
        // Restore the old backbuffers so the surface stays usable at its
        // previous size instead of half-destroyed.
        match collect_backbuffers(&swapchain, buffer_count) {
            Ok(buffers) => {
                if let Some(surface) = state.resources.surfaces.get_mut(&surface_handle) {
                    if let Some(label) = surface.debug_name.clone() {
                        name_backbuffers(&buffers, &label);
                    }
                    surface.render_targets = buffers;
                }
            }
            Err(restore_error) => {
                tracing::error!(
                    "surface resize failed and backbuffer restore failed: {restore_error:#}"
                );
            }
        }
        return Err(e).context("Failed to resize swapchain");
    }

    let buffers = collect_backbuffers(&swapchain, buffer_count)?;

    let scratch_destroy: Vec<TextureHandle> = {
        let surface = state
            .resources
            .surfaces
            .get_mut(&surface_handle)
            .context("Invalid surface handle")?;
        if let Some(label) = surface.debug_name.clone() {
            name_backbuffers(&buffers, &label);
        }
        surface.render_targets = buffers;
        surface.width = width;
        surface.height = height;
        surface.current_frame = 0;
        surface.current_image_index = None;
        surface.current_texture_handle = None;
        surface.pending_acquire_count = 0;
        surface.pending_swapchain_returns.clear();
        let scratch: Vec<TextureHandle> = surface
            .compute_scratch_textures
            .iter_mut()
            .filter_map(std::option::Option::take)
            .collect();
        surface.compute_scratch_textures = vec![None; buffer_count as usize];
        scratch
    };
    for h in scratch_destroy {
        texture::destroy(state, h);
    }

    tracing::debug!("Resized surface to {}x{}", width, height);
    Ok(())
}

pub(in crate::backend::dx12) fn size(
    state: &Dx12State,
    surface_handle: SurfaceHandle,
) -> (u32, u32) {
    state
        .resources
        .surfaces
        .get(&surface_handle)
        .map_or((0, 0), |s| (s.width, s.height))
}

pub(in crate::backend::dx12) fn format(
    state: &Dx12State,
    surface_handle: SurfaceHandle,
) -> TextureFormat {
    state
        .resources
        .surfaces
        .get(&surface_handle)
        .and_then(|s| dxgi_to_format(s.format))
        .unwrap_or(TextureFormat::Bgra8Unorm)
}

pub(in crate::backend::dx12) fn capabilities(
    state: &Dx12State,
    surface_handle: SurfaceHandle,
) -> Result<crate::types::SurfaceCapabilities> {
    use crate::types::{PresentMode, SurfaceAlphaMode, SurfaceCapabilities};
    let surface = state
        .resources
        .surfaces
        .get(&surface_handle)
        .context("Invalid surface handle")?;
    let mut present_modes = vec![PresentMode::Fifo];
    if state.allow_tearing {
        present_modes.push(PresentMode::Immediate);
    }
    Ok(SurfaceCapabilities {
        formats: dxgi_to_format(surface.format).into_iter().collect(),
        present_modes,
        alpha_modes: vec![SurfaceAlphaMode::Opaque],
    })
}

/// Takes effect on the next `Present` call. Unsupported modes fail
/// instead of silently presenting as Fifo.
pub(in crate::backend::dx12) fn set_present_mode(
    state: &mut Dx12State,
    surface_handle: SurfaceHandle,
    mode: crate::types::PresentMode,
) -> Result<()> {
    let resolved = resolve_present_mode(mode, state.allow_tearing)?;
    let surface = state
        .resources
        .surfaces
        .get_mut(&surface_handle)
        .context("Invalid surface handle")?;
    surface.present_mode = resolved;
    tracing::debug!(?mode, "DX12 present mode set");
    Ok(())
}
