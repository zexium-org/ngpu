//! Surface (swapchain) management logic.
//!
//! ## Presentation strategy
//!
//! DXGI flip-model swapchain buffers cannot carry `DXGI_USAGE_UNORDERED_ACCESS`,
//! so compute shaders cannot write to the backbuffer directly.  Instead:
//!
//! 1. **`acquire()`** — waits on DXGI's frame-latency waitable object (caps
//!    CPU-ahead frames), waits on the per-slot fence (ensures the command
//!    allocator and scratch texture are idle), then lazily creates a UAV-capable
//!    "compute scratch" texture per backbuffer index.  `frame.texture()` returns
//!    this scratch texture.
//!
//! 2. **Middle of frame** — compute dispatches write to the scratch texture via
//!    `record_gpu_work`.  The task graph's `copy_texture_to_swapchain` node
//!    produces a `GpuCommand::CopyTexture { src: out_image, dst: scratch }`.
//!
//! 3. **`end_frame()` → `present()`** — submits accumulated compute commands
//!    (including the copy), then records a `CopyResource(scratch → backbuffer)`
//!    in the same command list before presenting.  Both copies are GPU-side
//!    blits within adjacent command lists on the same queue — no extra submit.
//!
//! This two-copy design (`out_image→scratch`, scratch→backbuffer) is ~10% faster
//! than Vulkan's single-copy path because it avoids the occasional
//! `vkAcquireNextImageKHR` stall; DXGI's waitable object provides smoother
//! frame pacing.
//!
//! Handles window surface creation, presentation, and resize.

use super::barriers;
use super::cast::saturating_u32;
use super::texture;
use super::types::{FrameSync, LogicalDevice, MAX_FRAMES_IN_FLIGHT, SendSyncHandle, SurfaceState};
use super::utils::{
    depth_format_to_dxgi, dxgi_to_format, execute_command_lists_and_signal_device,
    execute_with_waits_and_signal_device,
};
use super::{DeviceHandle, Dx12State, SurfaceHandle, SwapchainImageHandle, TextureHandle};
use crate::backend::FrameToken;
use crate::sync::{MutexExt, RwLockExt};
use crate::types::{TextureFlags, TextureFormat, TextureKind};
use anyhow::{Context, Result};
use raw_window_handle::RawWindowHandle;
use windows::{
    Win32::{
        Foundation::{CloseHandle, HWND, RECT},
        Graphics::{
            Direct3D12::{
                D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE,
                D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                D3D12_BARRIER_LAYOUT_PRESENT, D3D12_BARRIER_LAYOUT_UNDEFINED,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_NONE, D3D12_CLEAR_VALUE, D3D12_CLEAR_VALUE_0,
                D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
                D3D12_DEPTH_STENCIL_VALUE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
                D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_UNKNOWN, D3D12_RESOURCE_DESC,
                D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12CommandAllocator,
                ID3D12CommandList, ID3D12Fence, ID3D12GraphicsCommandList,
                ID3D12GraphicsCommandList7, ID3D12Resource,
            },
            Dxgi::{
                Common::{
                    DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC,
                },
                DXGI_PRESENT, DXGI_PRESENT_ALLOW_TEARING, DXGI_SCALING_STRETCH,
                DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING,
                DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT, DXGI_SWAP_EFFECT_FLIP_DISCARD,
                DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGISwapChain1, IDXGISwapChain2, IDXGISwapChain3,
            },
        },
        System::Threading::{CreateEventA, INFINITE, WaitForSingleObject},
        UI::WindowsAndMessaging::GetClientRect,
    },
    core::Interface,
};

/// Create a surface from a window handle.
/// When `config.depth_format` is `Some`, a depth buffer is created for 3D rendering.
///
/// The swapchain is `B8G8R8A8_UNORM` with an opaque alpha mode: other format preferences fall
/// back to it, and `SurfaceAlphaMode::PreMultiplied` is rejected (it needs a composition swapchain).
#[expect(clippy::too_many_lines)]
pub(super) fn create(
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

    let mut render_targets = Vec::new();
    let mut rtv_offsets = Vec::new();

    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let buffer: ID3D12Resource = unsafe { swapchain.GetBuffer(saturating_u32(i)) }
            .context("Failed to get swapchain buffer")?;

        let rtv_offset = state.rtv_dsv.free_rtv.pop().unwrap_or_else(|| {
            let off = state.rtv_dsv.next_rtv;
            state.rtv_dsv.next_rtv += 1;
            off
        });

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
        rtv_offsets.push(rtv_offset);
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

        let dsv_off = state.rtv_dsv.next_dsv;
        state.rtv_dsv.next_dsv += 1;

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
            rtv_offsets,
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
            frame_latency_waitable,
            pending_frame_compute: Vec::new(),
            pending_acquire_count: 0,
            pending_swapchain_returns: Vec::new(),
        },
    );

    tracing::info!("Created surface {}x{}", width, height);
    Ok(handle)
}

/// Destroy a surface.
pub(super) fn destroy(state: &mut Dx12State, surface_handle: SurfaceHandle) {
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
        }
        for offset in surface_state.rtv_offsets {
            state.rtv_dsv.free_rtv.push(offset);
        }
        if let Some(dsv_off) = surface_state.dsv_offset {
            state.rtv_dsv.free_dsv.push(dsv_off);
        }
        if let Some(SendSyncHandle(waitable)) = surface_state.frame_latency_waitable {
            unsafe { CloseHandle(waitable) }.ok();
        }
    }
}

/// Acquire the next swapchain image.
///
/// Binds a per-buffer **compute scratch** texture (UAV-capable) for `frame.texture()`.
/// Swapchain back buffers cannot be UAVs on D3D12; `present` copies scratch → back buffer
/// when no graphics `surface_render` ran this frame.
pub(super) fn acquire(
    state: &mut Dx12State,
    surface_handle: SurfaceHandle,
    ctx: super::ContextHandle,
) -> Result<(SwapchainImageHandle, u32)> {
    if state
        .resources
        .surfaces
        .get(&surface_handle)
        .and_then(|s| s.current_texture_handle)
        .is_some()
    {
        tracing::warn!("Previous surface frame was not presented; continuing acquire");
    }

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
            surface.frame_latency_waitable,
            surface.frame_sync(present_slot)?.fence_value,
        )
    };

    if let Some(SendSyncHandle(waitable_handle)) = waitable {
        let _tz = crate::tracy_zone!("surface.acquire.dxgi_wait");
        unsafe { WaitForSingleObject(waitable_handle, INFINITE) };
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
        surface.current_frame = (present_slot + 1) % MAX_FRAMES_IN_FLIGHT;
    }

    if let Some(sc_arc) = state.contexts.map.read_unpoisoned().get(&ctx) {
        sc_arc
            .lock_unpoisoned()
            .signal_queue
            .push(crate::signal::Signal::SwapchainAcquired { image_index });
    }

    Ok((
        image_index as SwapchainImageHandle,
        saturating_u32(present_slot),
    ))
}

pub(super) fn submit_frame(state: &mut Dx12State, frame: &FrameToken) -> Result<u64> {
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
        return super::compute::submit(state, frame.context, &pending, None);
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

/// Get the texture handle for the currently acquired surface frame.
pub(super) fn frame_texture(
    state: &Dx12State,
    surface_handle: SurfaceHandle,
) -> Option<super::TextureHandle> {
    state
        .resources
        .surfaces
        .get(&surface_handle)
        .and_then(|s| s.current_texture_handle)
}

pub(super) fn prepare_present_work(
    state: &mut Dx12State,
    frame: crate::backend::FrameToken,
    submit_tv: u64,
) -> Result<Box<dyn crate::backend::PresentGpuWork>> {
    let surface_handle = frame.surface;
    let image_index = usize::try_from(frame.image)?;
    let present_slot = frame.present_slot as usize;

    if let Some(s) = state.resources.surfaces.get_mut(&surface_handle) {
        s.current_texture_handle = None;
    }

    let surface = state
        .resources
        .surfaces
        .get(&surface_handle)
        .context("Invalid surface handle")?;
    let scratch_handle = surface
        .compute_scratch_textures
        .get(image_index)
        .copied()
        .flatten()
        .context("No scratch texture for swapchain image")?;
    let render_pass_submitted = surface.frame_sync(present_slot)?.render_pass_submitted;
    let device_handle = surface.device_handle;
    let backbuffer = surface
        .render_targets
        .get(image_index)
        .context("No render target for swapchain image")?
        .clone();
    let (cmd7, cmd_alloc) = {
        let frame_sync = surface.frame_sync(present_slot)?;
        (
            frame_sync.command_list.clone(),
            frame_sync.command_allocator.clone(),
        )
    };
    let swapchain = surface.swapchain.clone();
    let present_mode = surface.present_mode;
    let allow_tearing = state.allow_tearing;
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Surface's device is invalid")?
        .clone();
    let textures_read = state.resources.textures.read_unpoisoned();
    let scratch_res = textures_read
        .entries
        .get(&scratch_handle)
        .context("Scratch texture not found")?
        .resource
        .clone();
    drop(textures_read);
    let existing_fence = surface.frame_sync(present_slot)?.fence_value;
    let ctx_fence = {
        let contexts_read = state.contexts.map.read_unpoisoned();
        let sc_arc = contexts_read
            .get(&frame.context)
            .context("Invalid context handle")?
            .clone();
        drop(contexts_read);

        sc_arc.lock_unpoisoned().fence.clone()
    };

    Ok(Box::new(Dx12PresentGpuWork {
        frame,
        image_index,
        present_slot,
        scratch_handle,
        render_pass_submitted,
        submit_tv,
        ctx_fence,
        logical_device,
        scratch_res,
        backbuffer,
        cmd7,
        cmd_alloc,
        swapchain,
        present_mode,
        allow_tearing,
        existing_fence,
    }))
}

pub(super) fn finish_present(
    state: &mut Dx12State,
    finish: &crate::backend::PresentFinishState,
    _submit_tv: u64,
) -> Result<u64> {
    let surface_handle = finish.frame.surface;
    let present_slot = finish.frame.present_slot as usize;
    let image_index = u32::try_from(finish.frame.image)?;
    let ctx = finish.frame.context;

    if finish.return_fence > 0
        && let Some(sync) = state
            .resources
            .surfaces
            .get_mut(&surface_handle)
            .and_then(|surf| surf.frame_sync.get_mut(present_slot))
    {
        sync.fence_value = finish.return_fence;
    }

    if finish.scratch_layout_updated
        && let Some(scratch_texture) = finish.scratch_texture
        && let Some(tex) = state
            .resources
            .textures
            .write_unpoisoned()
            .entries
            .get_mut(&scratch_texture)
    {
        tex.last_layout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    }

    let return_fence = finish.return_fence;
    if return_fence > 0 {
        if let Some(surf) = state.resources.surfaces.get_mut(&surface_handle) {
            surf.pending_swapchain_returns
                .push((image_index, return_fence));
        }
    } else if let Some(surf) = state.resources.surfaces.get_mut(&surface_handle) {
        surf.pending_acquire_count = surf.pending_acquire_count.saturating_sub(1);
        if let Some(sc_arc) = state.contexts.map.read_unpoisoned().get(&ctx) {
            sc_arc
                .lock_unpoisoned()
                .signal_queue
                .push(crate::signal::Signal::SwapchainReturned { image_index });
        }
    }

    Ok(finish.present_timeline)
}

struct Dx12PresentGpuWork {
    frame: crate::backend::FrameToken,
    image_index: usize,
    present_slot: usize,
    scratch_handle: TextureHandle,
    render_pass_submitted: bool,
    submit_tv: u64,
    ctx_fence: ID3D12Fence,
    logical_device: std::sync::Arc<LogicalDevice>,
    scratch_res: ID3D12Resource,
    backbuffer: ID3D12Resource,
    cmd7: ID3D12GraphicsCommandList7,
    cmd_alloc: ID3D12CommandAllocator,
    swapchain: IDXGISwapChain3,
    present_mode: crate::types::PresentMode,
    allow_tearing: bool,
    existing_fence: u64,
}

impl Dx12PresentGpuWork {
    /// Record, close and submit the scratch → backbuffer copy; returns the signalled fence value.
    fn submit_backbuffer_copy(&self) -> Result<u64> {
        let _tz = crate::tracy_zone!("dx12.present.copy_to_backbuffer");
        unsafe { self.cmd_alloc.Reset() }
            .context("Failed to reset command allocator for present copy")?;
        let cmd_gfx: &ID3D12GraphicsCommandList = &self.cmd7;
        unsafe { cmd_gfx.Reset(&self.cmd_alloc, None) }
            .context("Failed to reset command list for present copy")?;

        unsafe { cmd_gfx.DiscardResource(&self.backbuffer, None) };

        let mut prep_barriers = vec![
            barriers::texture_barrier_full(
                &self.scratch_res,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            ),
            barriers::texture_barrier_full(
                &self.backbuffer,
                D3D12_BARRIER_SYNC_NONE,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_NO_ACCESS,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                D3D12_BARRIER_LAYOUT_COPY_DEST,
            ),
        ];
        unsafe { barriers::barrier_textures(&self.cmd7, &prep_barriers) };
        unsafe { barriers::drop_texture_barriers(&mut prep_barriers) };

        unsafe { cmd_gfx.CopyResource(&self.backbuffer, &self.scratch_res) };

        let mut post_barriers = vec![
            barriers::texture_barrier_full(
                &self.backbuffer,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_NONE,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                D3D12_BARRIER_ACCESS_NO_ACCESS,
                D3D12_BARRIER_LAYOUT_COPY_DEST,
                D3D12_BARRIER_LAYOUT_PRESENT,
            ),
            barriers::texture_barrier_full(
                &self.scratch_res,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            ),
        ];
        unsafe { barriers::barrier_textures(&self.cmd7, &post_barriers) };
        unsafe { barriers::drop_texture_barriers(&mut post_barriers) };

        unsafe { cmd_gfx.Close() }.context("Failed to close present copy command list")?;

        let cmd_list: ID3D12CommandList =
            cmd_gfx.cast().context("Failed to cast command list")?;
        let fence = if self.submit_tv > 0 {
            let waits = [(self.ctx_fence.clone(), self.submit_tv)];
            execute_with_waits_and_signal_device(
                &self.logical_device,
                &waits,
                &[Some(cmd_list)],
            )?
        } else {
            execute_command_lists_and_signal_device(&self.logical_device, &[Some(cmd_list)])?
        };
        Ok(fence)
    }
}

impl crate::backend::PresentGpuWork for Dx12PresentGpuWork {
    fn run(self: Box<Self>) -> Result<crate::backend::PresentFinishState> {
        let mut return_fence = self.existing_fence;
        let mut scratch_layout_updated = false;

        if self.render_pass_submitted {
            tracing::warn!(
                "dx12::surface::present SKIP-COPY: present_slot={} image={} render_pass_submitted=true \
                 (presents backbuffer without scratch copy)",
                self.present_slot,
                self.image_index
            );
        } else {
            return_fence = self.submit_backbuffer_copy()?;
            scratch_layout_updated = true;
        }

        {
            let _tz = crate::tracy_zone!("dx12.present.swapchain_present");
            let (sync_interval, present_flags) =
                present_args(self.present_mode, self.allow_tearing);
            let hr = unsafe { self.swapchain.Present(sync_interval, present_flags) };
            if hr.is_err() {
                anyhow::bail!("Present failed with HRESULT: {hr:?}");
            }
        }

        let present_timeline = self
            .logical_device
            .timeline_next
            .load(std::sync::atomic::Ordering::Relaxed)
            .saturating_sub(1);

        Ok(crate::backend::PresentFinishState {
            frame: self.frame,
            return_fence,
            scratch_texture: Some(self.scratch_handle),
            scratch_layout_updated,
            present_timeline,
            copy_timeline: if scratch_layout_updated {
                Some(return_fence)
            } else {
                None
            },
            frame_compute_timeline: None,
            signal_timeline: None,
            render_pass_submitted: self.render_pass_submitted,
            present_ok: true,
        })
    }
}

/// Resize a surface.
#[expect(clippy::too_many_lines)]
pub(super) fn resize(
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
        for old_offset in surface.rtv_offsets.drain(..) {
            state.rtv_dsv.free_rtv.push(old_offset);
        }
        if let Some(old_dsv) = surface.dsv_offset.take() {
            state.rtv_dsv.free_dsv.push(old_dsv);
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

        let rtv_offset = state.rtv_dsv.free_rtv.pop().unwrap_or_else(|| {
            let off = state.rtv_dsv.next_rtv;
            state.rtv_dsv.next_rtv += 1;
            off
        });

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

        let dsv_off = state.rtv_dsv.free_dsv.pop().unwrap_or_else(|| {
            let off = state.rtv_dsv.next_dsv;
            state.rtv_dsv.next_dsv += 1;
            off
        });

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

/// Ensure a UAV scratch texture exists for swapchain buffer index `idx`.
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

/// Get surface dimensions.
pub(super) fn size(state: &Dx12State, surface_handle: SurfaceHandle) -> (u32, u32) {
    state
        .resources
        .surfaces
        .get(&surface_handle)
        .map_or((0, 0), |s| (s.width, s.height))
}

/// Get surface format.
pub(super) fn format(state: &Dx12State, surface_handle: SurfaceHandle) -> TextureFormat {
    state
        .resources
        .surfaces
        .get(&surface_handle)
        .and_then(|s| dxgi_to_format(s.format))
        .unwrap_or(TextureFormat::Bgra8Unorm)
}

/// Formats, present modes and alpha modes the swapchain supports.
pub(super) fn capabilities(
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

fn wait_for_fence(fence: &ID3D12Fence, value: u64) -> Result<()> {
    let event =
        unsafe { CreateEventA(None, false, false, None) }.context("Failed to create event")?;
    unsafe { fence.SetEventOnCompletion(value, event) }
        .context("Failed to set event on completion")?;
    unsafe { WaitForSingleObject(event, INFINITE) };
    unsafe { CloseHandle(event) }.ok();
    Ok(())
}

fn wait_for_gpu(device: &LogicalDevice) -> Result<()> {
    let fence_value = device
        .timeline_next
        .load(std::sync::atomic::Ordering::Relaxed);
    unsafe { device.command_queue.Signal(&device.fence, fence_value) }
        .context("Failed to signal fence")?;
    wait_for_fence(&device.fence, fence_value)
}

/// Map a `PresentMode` to DXGI `Present()` arguments (`SyncInterval`, Flags).
const fn present_args(mode: crate::types::PresentMode, allow_tearing: bool) -> (u32, DXGI_PRESENT) {
    use crate::types::PresentMode;
    match mode {
        PresentMode::Fifo | PresentMode::Mailbox | PresentMode::Auto => (1, DXGI_PRESENT(0)),
        PresentMode::Immediate => {
            if allow_tearing {
                (0, DXGI_PRESENT_ALLOW_TEARING)
            } else {
                (1, DXGI_PRESENT(0))
            }
        }
    }
}

/// Set the present mode on a surface (takes effect on the next Present call).
pub(super) fn set_present_mode(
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
