use super::{
    Context, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE,
    D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_PRESENT,
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_ALL,
    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_NONE,
    DXGI_PRESENT, DXGI_PRESENT_ALLOW_TEARING, Dx12State, ID3D12CommandAllocator, ID3D12CommandList,
    ID3D12Fence, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
    IDXGISwapChain3, Interface, LogicalDevice, MutexExt, Result, RwLockExt, TextureHandle,
    barriers, execute_with_waits_and_signal_device,
};

pub(in crate::backend::dx12) fn prepare_present_work(
    state: &mut Dx12State,
    frame: crate::backend::FrameToken,
    submit_tv: u64,
) -> Result<Box<dyn crate::backend::PresentGpuWork>> {
    let surface_handle = frame.surface;
    let image_index = usize::try_from(frame.image.raw() - 1)?;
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

pub(in crate::backend::dx12) fn finish_present(
    state: &mut Dx12State,
    finish: &crate::backend::PresentFinishState,
    _submit_tv: u64,
) -> Result<u64> {
    let surface_handle = finish.frame.surface;
    let present_slot = finish.frame.present_slot as usize;
    let image_index = u32::try_from(finish.frame.image.raw() - 1)?;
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
        tex.last_layout.set(D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    }

    // Clear the acquired record so a later abandon is a no-op.
    if let Some(surf) = state.resources.surfaces.get_mut(&surface_handle)
        && surf.current_image_index == Some(image_index)
    {
        surf.current_image_index = None;
        surf.current_texture_handle = None;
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
    fn submit_backbuffer_copy(&self) -> Result<u64> {
        let _tz = crate::tracy_zone!("dx12.present.copy_to_backbuffer");
        unsafe { self.cmd_alloc.Reset() }
            .context("Failed to reset command allocator for present copy")?;
        let cmd_gfx: &ID3D12GraphicsCommandList = &self.cmd7;
        unsafe { cmd_gfx.Reset(&self.cmd_alloc, None) }
            .context("Failed to reset command list for present copy")?;

        // No legacy DiscardResource here: the backbuffer is in PRESENT
        // layout, not RENDER_TARGET, and the full CopyResource below
        // overwrites it after the UNDEFINED -> COPY_DEST transition.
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

        let cmd_list: ID3D12CommandList = cmd_gfx.cast().context("Failed to cast command list")?;
        let waits: Vec<(ID3D12Fence, u64)> = if self.submit_tv > 0 {
            vec![(self.ctx_fence.clone(), self.submit_tv)]
        } else {
            Vec::new()
        };
        // Signal the context fence too: present returns this value as the
        // context's submission index, and waits/polling judge completion
        // on the context fence, which the device fence alone never reaches.
        let fence = execute_with_waits_and_signal_device(
            &self.logical_device,
            &waits,
            &[Some(cmd_list)],
            Some(&self.ctx_fence),
        )?;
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

        // The copy's own fence value (signalled on the context fence), or
        // the frame submission when no copy ran. Never the device horizon:
        // it can name another context's value this fence never reaches.
        let present_timeline = if scratch_layout_updated {
            return_fence
        } else {
            self.submit_tv.max(self.existing_fence)
        };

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
            suboptimal: false,
            outdated: false,
        })
    }
}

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
