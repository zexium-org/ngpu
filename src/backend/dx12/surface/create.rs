use super::helpers::{gpu_retired, resolve_present_mode, wait_for_gpu};
use super::{
    Context, D3D12_COMMAND_LIST_TYPE_DIRECT, DXGI_ALPHA_MODE_UNSPECIFIED,
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
    DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING,
    DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT, DXGI_SWAP_EFFECT_FLIP_DISCARD,
    DXGI_USAGE_RENDER_TARGET_OUTPUT, DeviceHandle, Dx12State, FrameSync, GetClientRect, HWND,
    ID3D12CommandAllocator, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
    IDXGISwapChain1, IDXGISwapChain2, IDXGISwapChain3, Interface, RECT, RawWindowHandle, Result,
    SendSyncHandle, SurfaceHandle, SurfaceState, TextureHandle, swapchain_buffer_count, texture,
};

/// Swapchain is `B8G8R8A8_UNORM` opaque: other preferences fall back to it, and
/// `PreMultiplied` alpha is rejected (needs a composition swapchain). A
/// depth buffer is rejected too: the frame texture is the color scratch
/// texture, so a surface depth attachment would never be bound.
#[expect(clippy::too_many_lines)]
pub(in crate::backend::dx12) fn create(
    state: &mut Dx12State,
    device_handle: DeviceHandle,
    window: &dyn raw_window_handle::HasWindowHandle,
    _display: &dyn raw_window_handle::HasDisplayHandle,
    config: &crate::types::SurfaceDesc<'_>,
) -> Result<SurfaceHandle> {
    anyhow::ensure!(
        config.alpha_mode != crate::types::SurfaceAlphaMode::PreMultiplied,
        "DX12 surfaces support only opaque composite alpha"
    );
    anyhow::ensure!(
        config.depth_format.is_none(),
        "DX12 surfaces do not support a depth buffer"
    );
    let present_mode = resolve_present_mode(config.present_mode, state.allow_tearing)?;
    let frames_in_flight = config.resolved_frames_in_flight();
    // DXGI flip-model BufferCount and SetMaximumFrameLatency both
    // cap at 16; reject instead of clamping the requested depth.
    anyhow::ensure!(
        frames_in_flight.get() <= 16,
        "DX12 frames_in_flight {} exceeds the DXGI flip-model limit of 16",
        frames_in_flight.get()
    );
    let buffer_count = swapchain_buffer_count(frames_in_flight);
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

    // Zero area is kept as (0, 0): the API layer reports Occluded until a
    // nonzero resize. DXGI infers the size from the HWND for a 0 desc.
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
        BufferCount: buffer_count,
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
        unsafe { sc2.SetMaximumFrameLatency(frames_in_flight.get()) }
            .context("Failed to set swapchain maximum frame latency")?;
        let handle = unsafe { sc2.GetFrameLatencyWaitableObject() };
        if handle.0.is_null() {
            tracing::warn!("GetFrameLatencyWaitableObject returned null; waitable disabled");
            None
        } else {
            Some(SendSyncHandle(handle))
        }
    };

    // On early return the waitable handle and backbuffers drop with the
    // locals; no descriptor slots are held.
    let mut render_targets = Vec::new();
    for i in 0..buffer_count {
        let buffer: ID3D12Resource =
            unsafe { swapchain.GetBuffer(i) }.context("Failed to get swapchain buffer")?;
        render_targets.push(buffer);
    }

    let mut frame_sync = Vec::new();
    for _ in 0..frames_in_flight.get() {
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

    let handle = SurfaceHandle::alloc(&mut state.resources.next_surface_handle);

    state.resources.surfaces.insert(
        handle,
        SurfaceState {
            device_handle,
            swapchain,
            render_targets,
            width,
            height,
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            frames_in_flight,
            current_frame: 0,
            current_image_index: None,
            frame_sync,
            current_texture_handle: None,
            compute_scratch_textures: vec![None; buffer_count as usize],
            present_mode,
            frame_latency_waitable,
            pending_frame_compute: Vec::new(),
            pending_acquire_count: 0,
            pending_swapchain_returns: Vec::new(),
            debug_name: None,
        },
    );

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
        let device_handle = surface_state.device_handle;
        if let Some(logical_device) = state.devices.logical.get(&device_handle) {
            if let Err(e) = wait_for_gpu(state, device_handle, logical_device) {
                tracing::error!("surface destroy gpu wait failed: {e:#}");
            }
            if !gpu_retired(state, device_handle, logical_device) {
                // In-flight work may still reference the backbuffers and
                // frame-sync lists; leak instead of final-releasing them.
                tracing::error!(
                    "surface {surface_handle} fence never retired; leaking surface state"
                );
                std::mem::forget(surface_state);
                return;
            }
        }
        // Dropping closes the frame-latency waitable handle.
        drop(surface_state);
    }
}
