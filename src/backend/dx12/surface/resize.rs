use super::helpers::wait_for_gpu;
use super::{
    Context, D3D12_CLEAR_VALUE, D3D12_CLEAR_VALUE_0, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
    D3D12_DEPTH_STENCIL_VALUE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_UNKNOWN, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_SAMPLE_DESC,
    DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING,
    DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT, Dx12State, ID3D12Resource,
    MAX_FRAMES_IN_FLIGHT, Result, SurfaceHandle, TextureFormat, TextureHandle,
    depth_format_to_dxgi, dxgi_to_format, saturating_u32, texture,
};

#[expect(clippy::too_many_lines)]
pub(in crate::backend::dx12) fn resize(
    state: &mut Dx12State,
    surface_handle: SurfaceHandle,
    width: u32,
    height: u32,
) -> Result<()> {
    let (device_handle, surface_format) = {
        let surface = state
            .resources
            .surfaces
            .get(&surface_handle)
            .context("Invalid surface handle")?;
        (surface.device_handle, surface.format)
    };

    {
        let logical_device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Surface's device is invalid")?;
        let _ = wait_for_gpu(logical_device);
    }

    let scratch_destroy: Vec<TextureHandle> = {
        let surface = state
            .resources
            .surfaces
            .get_mut(&surface_handle)
            .context("Invalid surface handle")?;
        surface
            .compute_scratch_textures
            .iter_mut()
            .filter_map(std::option::Option::take)
            .collect()
    };
    for h in scratch_destroy {
        texture::destroy(state, h);
    }

    let depth_format = {
        let surface = state
            .resources
            .surfaces
            .get_mut(&surface_handle)
            .context("Invalid surface handle")?;
        let logical_device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Surface's device is invalid")?;
        logical_device.free_rtv_slots(surface.rtv_offsets.drain(..));
        if let Some(old_dsv) = surface.dsv_offset.take() {
            logical_device.free_dsv_slot(old_dsv);
        }
        surface.render_targets.clear();
        surface.depth_texture = None;
        let df = surface.depth_format;

        let resize_flags = {
            let mut flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
            if state.allow_tearing {
                flags = DXGI_SWAP_CHAIN_FLAG(flags.0 | DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0);
            }
            flags
        };
        unsafe {
            surface.swapchain.ResizeBuffers(
                saturating_u32(MAX_FRAMES_IN_FLIGHT),
                width,
                height,
                surface_format,
                resize_flags,
            )
        }
        .context("Failed to resize swapchain")?;

        surface.width = width;
        surface.height = height;
        df
    };

    let (rtv_heap, rtv_descriptor_size, device) = {
        let logical_device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Surface's device is invalid")?;
        (
            logical_device.rtv_heap.clone(),
            logical_device.rtv_descriptor_size,
            logical_device.device.clone(),
        )
    };

    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let surface = state
            .resources
            .surfaces
            .get(&surface_handle)
            .context("Invalid surface handle")?;
        let buffer: ID3D12Resource = unsafe { surface.swapchain.GetBuffer(saturating_u32(i)) }
            .context("Failed to get swapchain buffer")?;

        let rtv_offset = state
            .devices
            .logical
            .get(&device_handle)
            .context("Surface's device is invalid")?
            .alloc_rtv_slot()?;

        let rtv_handle = unsafe {
            let mut handle = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (rtv_offset * rtv_descriptor_size) as usize;
            handle
        };

        unsafe {
            device.CreateRenderTargetView(&buffer, None, rtv_handle);
        }

        let surface = state
            .resources
            .surfaces
            .get_mut(&surface_handle)
            .context("Invalid surface handle")?;
        surface.render_targets.push(buffer);
        surface.rtv_offsets.push(rtv_offset);
    }

    if let Some(df) = depth_format {
        let logical_device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Surface's device is invalid")?;

        let heap_properties = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
            MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
            CreationNodeMask: 0,
            VisibleNodeMask: 0,
        };

        let w = width.max(1);
        let h = height.max(1);
        let depth_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: u64::from(w),
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: depth_format_to_dxgi(df),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        };

        let depth_clear = D3D12_CLEAR_VALUE {
            Format: depth_format_to_dxgi(df),
            Anonymous: D3D12_CLEAR_VALUE_0 {
                DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                    Depth: 1.0,
                    Stencil: 0,
                },
            },
        };

        let mut depth_tex: Option<ID3D12Resource> = None;
        unsafe {
            logical_device.device.CreateCommittedResource(
                &raw const heap_properties,
                D3D12_HEAP_FLAG_NONE,
                &raw const depth_desc,
                D3D12_RESOURCE_STATE_COMMON,
                Some(&raw const depth_clear),
                &raw mut depth_tex,
            )
        }
        .context("Failed to create surface depth buffer on resize")?;
        let depth_tex = depth_tex.context("CreateCommittedResource returned null for depth")?;

        let dsv_off = logical_device.alloc_dsv_slot()?;

        let dsv_handle = unsafe {
            let mut handle = logical_device.dsv_heap.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (dsv_off * logical_device.dsv_descriptor_size) as usize;
            handle
        };
        unsafe {
            logical_device
                .device
                .CreateDepthStencilView(&depth_tex, None, dsv_handle);
        }

        let surface = state
            .resources
            .surfaces
            .get_mut(&surface_handle)
            .context("Invalid surface handle")?;
        surface.depth_texture = Some(depth_tex);
        surface.dsv_offset = Some(dsv_off);
    }

    let surface = state
        .resources
        .surfaces
        .get_mut(&surface_handle)
        .context("Invalid surface handle")?;
    surface.current_frame = 0;
    surface.current_image_index = None;
    surface.current_texture_handle = None;
    surface.compute_scratch_textures = vec![None; MAX_FRAMES_IN_FLIGHT];
    surface.pending_acquire_count = 0;
    surface.pending_swapchain_returns.clear();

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

/// Takes effect on the next `Present` call.
pub(in crate::backend::dx12) fn set_present_mode(
    state: &mut Dx12State,
    surface_handle: SurfaceHandle,
    mode: crate::types::PresentMode,
) -> Result<()> {
    let surface = state
        .resources
        .surfaces
        .get_mut(&surface_handle)
        .context("Invalid surface handle")?;
    surface.present_mode = mode;
    tracing::debug!(?mode, "DX12 present mode set");
    Ok(())
}
