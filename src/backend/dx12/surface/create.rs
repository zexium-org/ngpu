use super::helpers::wait_for_gpu;
use super::{
    CloseHandle, Context, D3D12_CLEAR_VALUE, D3D12_CLEAR_VALUE_0, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_DEPTH_STENCIL_VALUE, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_UNKNOWN, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_ALPHA_MODE_UNSPECIFIED,
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
    DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING,
    DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT, DXGI_SWAP_EFFECT_FLIP_DISCARD,
    DXGI_USAGE_RENDER_TARGET_OUTPUT, DeviceHandle, Dx12State, FrameSync, GetClientRect, HWND,
    ID3D12CommandAllocator, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
    IDXGISwapChain1, IDXGISwapChain2, IDXGISwapChain3, Interface, LogicalDevice,
    MAX_FRAMES_IN_FLIGHT, RECT, RawWindowHandle, Result, SendSyncHandle, SurfaceHandle,
    SurfaceState, TextureHandle, depth_format_to_dxgi, saturating_u32, texture,
};

/// Frees RTV/DSV slots and the frame-latency waitable on early return from
/// surface creation; disarmed once they move into `SurfaceState`.
struct SurfaceCreateGuard<'a> {
    logical_device: &'a LogicalDevice,
    rtv_offsets: Vec<u32>,
    dsv_offset: Option<u32>,
    waitable: Option<SendSyncHandle>,
    armed: bool,
}

impl Drop for SurfaceCreateGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.logical_device
            .free_rtv_slots(std::mem::take(&mut self.rtv_offsets));
        if let Some(dsv_off) = self.dsv_offset.take() {
            self.logical_device.free_dsv_slot(dsv_off);
        }
        if let Some(SendSyncHandle(waitable)) = self.waitable.take() {
            unsafe { CloseHandle(waitable) }.ok();
        }
    }
}

/// Swapchain is `B8G8R8A8_UNORM` opaque: other preferences fall back to it, and
/// `PreMultiplied` alpha is rejected (needs a composition swapchain).
#[expect(clippy::too_many_lines)]
pub(in crate::backend::dx12) fn create(
    state: &mut Dx12State,
    device_handle: DeviceHandle,
    window: &dyn raw_window_handle::HasWindowHandle,
    _display: &dyn raw_window_handle::HasDisplayHandle,
    config: &crate::types::SurfaceConfig,
) -> Result<SurfaceHandle> {
    let depth_format = config.depth_format;
    anyhow::ensure!(
        config.alpha_mode != crate::types::SurfaceAlphaMode::PreMultiplied,
        "DX12 surfaces support only opaque composite alpha"
    );
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;

    let window_handle = window
        .window_handle()
        .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e:?}"))?;

    let hwnd = match window_handle.as_raw() {
        RawWindowHandle::Win32(h) => HWND(h.hwnd.get() as *mut std::ffi::c_void),
        _ => anyhow::bail!("Expected Win32 window handle"),
    };

    let mut rect = RECT::default();
    unsafe { GetClientRect(hwnd, &raw mut rect) }.context("Failed to get window rect")?;

    let width = (rect.right - rect.left).max(0).cast_unsigned();
    let height = (rect.bottom - rect.top).max(0).cast_unsigned();

    let swap_chain_flags = {
        let mut flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
        if state.allow_tearing {
            flags = DXGI_SWAP_CHAIN_FLAG(flags.0 | DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0);
        }
        flags
    };
    let swap_chain_desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: width,
        Height: height,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        Stereo: false.into(),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: saturating_u32(MAX_FRAMES_IN_FLIGHT),
        Scaling: DXGI_SCALING_STRETCH,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
        AlphaMode: DXGI_ALPHA_MODE_UNSPECIFIED,
        Flags: swap_chain_flags.0.cast_unsigned(),
    };

    let swapchain: IDXGISwapChain1 = unsafe {
        state.factory.CreateSwapChainForHwnd(
            &logical_device.command_queue,
            hwnd,
            &raw const swap_chain_desc,
            None,
            None,
        )
    }
    .context("Failed to create swapchain")?;

    let swapchain: IDXGISwapChain3 = swapchain
        .cast()
        .context("Failed to cast swapchain to IDXGISwapChain3")?;

    let frame_latency_waitable: Option<SendSyncHandle> = {
        let sc2: IDXGISwapChain2 = swapchain
            .cast()
            .context("Failed to cast swapchain to IDXGISwapChain2")?;
        unsafe { sc2.SetMaximumFrameLatency(saturating_u32(MAX_FRAMES_IN_FLIGHT)) }
            .context("Failed to set swapchain maximum frame latency")?;
        let handle = unsafe { sc2.GetFrameLatencyWaitableObject() };
        if handle.0.is_null() {
            tracing::warn!("GetFrameLatencyWaitableObject returned null; waitable disabled");
            None
        } else {
            Some(SendSyncHandle(handle))
        }
    };

    let mut guard = SurfaceCreateGuard {
        logical_device,
        rtv_offsets: Vec::new(),
        dsv_offset: None,
        waitable: frame_latency_waitable,
        armed: true,
    };
    let mut render_targets = Vec::new();

    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let buffer: ID3D12Resource = unsafe { swapchain.GetBuffer(saturating_u32(i)) }
            .context("Failed to get swapchain buffer")?;

        let rtv_offset = logical_device.alloc_rtv_slot()?;

        let rtv_handle = unsafe {
            let mut handle = logical_device.rtv_heap.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (rtv_offset * logical_device.rtv_descriptor_size) as usize;
            handle
        };

        unsafe {
            logical_device
                .device
                .CreateRenderTargetView(&buffer, None, rtv_handle);
        }

        render_targets.push(buffer);
        guard.rtv_offsets.push(rtv_offset);
    }

    let (depth_texture, dsv_offset) = if let Some(df) = depth_format {
        let heap_properties = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
            MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
            CreationNodeMask: 0,
            VisibleNodeMask: 0,
        };

        let depth_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: u64::from(width.max(1)),
            Height: height.max(1),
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
        .context("Failed to create surface depth buffer")?;
        let depth_tex = depth_tex.context("CreateCommittedResource returned null for depth")?;

        let dsv_off = logical_device.alloc_dsv_slot()?;
        guard.dsv_offset = Some(dsv_off);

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

        (Some(depth_tex), Some(dsv_off))
    } else {
        (None, None)
    };

    let mut frame_sync = Vec::new();
    for _ in 0..MAX_FRAMES_IN_FLIGHT {
        let command_allocator: ID3D12CommandAllocator = unsafe {
            logical_device
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
        }
        .context("Failed to create command allocator")?;

        let command_list: ID3D12GraphicsCommandList = unsafe {
            logical_device.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &command_allocator,
                None,
            )
        }
        .context("Failed to create command list")?;
        let command_list: ID3D12GraphicsCommandList7 =
            command_list.cast().context("ID3D12GraphicsCommandList7")?;

        unsafe { command_list.Close() }.ok();

        frame_sync.push(FrameSync {
            command_list,
            command_allocator,
            fence_value: 0,
            render_pass_submitted: false,
        });
    }

    let handle = state.resources.next_surface_handle;
    state.resources.next_surface_handle += 1;

    state.resources.surfaces.insert(
        handle,
        SurfaceState {
            device_handle,
            swapchain,
            render_targets,
            rtv_offsets: std::mem::take(&mut guard.rtv_offsets),
            width,
            height,
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            depth_format,
            depth_texture,
            dsv_offset,
            current_frame: 0,
            current_image_index: None,
            frame_sync,
            current_texture_handle: None,
            compute_scratch_textures: vec![None; MAX_FRAMES_IN_FLIGHT],
            present_mode: crate::types::PresentMode::Fifo,
            frame_latency_waitable: guard.waitable.take(),
            pending_frame_compute: Vec::new(),
            pending_acquire_count: 0,
            pending_swapchain_returns: Vec::new(),
        },
    );

    guard.armed = false;
    tracing::info!("Created surface {}x{}", width, height);
    Ok(handle)
}

pub(in crate::backend::dx12) fn destroy(state: &mut Dx12State, surface_handle: SurfaceHandle) {
    let scratch_handles: Vec<TextureHandle> = state
        .resources
        .surfaces
        .get(&surface_handle)
        .map_or_default(|s| {
            s.compute_scratch_textures
                .iter()
                .filter_map(|x| *x)
                .collect()
        });

    if state
        .resources
        .surfaces
        .get(&surface_handle)
        .and_then(|s| s.current_texture_handle)
        .is_some()
    {
        tracing::warn!(
            "Surface destroyed with an acquired frame; scratch textures freed separately"
        );
    }

    for h in scratch_handles {
        texture::destroy(state, h);
    }

    if let Some(surface_state) = state.resources.surfaces.remove(&surface_handle) {
        if let Some(logical_device) = state.devices.logical.get(&surface_state.device_handle) {
            let _ = wait_for_gpu(logical_device);
            logical_device.free_rtv_slots(surface_state.rtv_offsets);
            if let Some(dsv_off) = surface_state.dsv_offset {
                logical_device.free_dsv_slot(dsv_off);
            }
        }
        if let Some(SendSyncHandle(waitable)) = surface_state.frame_latency_waitable {
            unsafe { CloseHandle(waitable) }.ok();
        }
    }
}
