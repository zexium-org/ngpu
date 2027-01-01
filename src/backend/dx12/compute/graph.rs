use super::{
    CmdCtx, ContextHandle, D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COPY_DEST,
    D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
    D3D12_BARRIER_ACCESS_INDEX_BUFFER, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
    D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_VERTEX_BUFFER,
    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
    D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
    D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
    D3D12_BARRIER_SYNC_INDEX_INPUT, D3D12_BARRIER_SYNC_PIXEL_SHADING,
    D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_SYNC_VERTEX_SHADING, D3D12_GLOBAL_BARRIER,
    DeviceHandle, Dx12State, Dx12SubmitScope, GpuCommand, GraphCommand, ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandList7, Result, StagingFinish, SubmitFinish, SubmitSync, TimelineValue,
    UploadPrepass, acquire_submit_slot, barriers, begin_gpu_profile, claim_pending_texture_inits,
    collect_bindless_slots_from_graph_commands, compute_submit_tail_barrier,
    dx12_collect_dispatch_labels_graph, end_gpu_profile, finish_submission,
    is_device_queue_command, is_upload_command, reclaim_staging, record_gpu_command,
    release_device_direct_slot, scope_from_state, stage_uploads, tracy_zone,
};
use crate::sync::{MutexExt as _, RwLockExt as _};
use anyhow::Context as _;
use windows::core::Interface as _;

pub(in crate::backend::dx12) const fn compute_to_render_barrier() -> D3D12_GLOBAL_BARRIER {
    D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_COPY.0,
        ),
        SyncAfter: D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_RENDER_TARGET.0
                | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0
                | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
                | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
                | D3D12_BARRIER_SYNC_INDEX_INPUT.0
                | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0,
        ),
        AccessBefore: D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0,
        ),
        AccessAfter: D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_RENDER_TARGET.0
                | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                | D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
                | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0,
        ),
    }
}

pub(in crate::backend::dx12) fn record_graph_commands(
    scope: &Dx12SubmitScope<'_>,
    device_handle: DeviceHandle,
    ctx: ContextHandle,
    cmd_ctx: &mut CmdCtx<'_>,
    row_guard: &mut super::super::frame_table::RowReservation<'_>,
    commands: &[GraphCommand],
) -> Result<()> {
    let mut frame_table_prologue_in_cb = false;
    for graph_cmd in commands {
        record_graph_command(
            scope,
            device_handle,
            ctx,
            cmd_ctx,
            row_guard,
            &mut frame_table_prologue_in_cb,
            graph_cmd,
        )?;
    }
    Ok(())
}

pub(in crate::backend::dx12) fn record_graph_command(
    scope: &Dx12SubmitScope<'_>,
    device_handle: DeviceHandle,
    ctx: ContextHandle,
    cmd_ctx: &mut CmdCtx<'_>,
    row_guard: &mut super::super::frame_table::RowReservation<'_>,
    frame_table_prologue_in_cb: &mut bool,
    graph_cmd: &GraphCommand,
) -> Result<()> {
    let list7 = cmd_ctx.command_list7;
    match graph_cmd {
        GraphCommand::Compute(gpu_cmd) => {
            if matches!(gpu_cmd, GpuCommand::FrameTableStaging { .. }) {
                *frame_table_prologue_in_cb = true;
            }
            record_gpu_command(scope, device_handle, ctx, cmd_ctx, gpu_cmd)?;
            if let Some(row) = cmd_ctx.frame_table_row {
                row_guard.set(row);
            }
        }
        GraphCommand::Render {
            target,
            colors,
            commands: render_cmds,
            ..
        } => {
            let _tz = tracy_zone!("dx12.render_pass");
            let compute_to_render = compute_to_render_barrier();
            unsafe {
                barriers::barrier_globals(list7, &[compute_to_render]);
            };

            let (touched, prologue_row) =
                super::super::render_target::record_render_pass_to_list_with_record(
                    &scope.record,
                    device_handle,
                    Some(ctx),
                    *target,
                    colors,
                    render_cmds,
                    list7,
                    *frame_table_prologue_in_cb,
                    cmd_ctx.frame_table_row,
                )?;
            if let Some(row) = prologue_row {
                cmd_ctx.frame_table_row = Some(row);
                row_guard.set(row);
            }
            *frame_table_prologue_in_cb |= touched;
            {
                let render_targets_read = scope.render_targets().read_unpoisoned();
                if let Some(rt) = render_targets_read.entries.get(target)
                    && let Some(ref depth_res) = rt.depth_texture
                {
                    let mut depth_after = barriers::texture_barrier_full(
                        depth_res,
                        D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                        D3D12_BARRIER_SYNC_ALL,
                        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
                        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
                    );
                    unsafe {
                        barriers::barrier_textures(list7, std::slice::from_ref(&depth_after));
                        barriers::drop_texture_barriers(std::slice::from_mut(&mut depth_after));
                    }
                    rt.set_depth_layout(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ);
                }
            }
        }
    }
    Ok(())
}

/// One command list and one execute/signal for all segments: no CPU waits between.
pub(in crate::backend::dx12) fn submit_graph_with_scope(
    scope: &Dx12SubmitScope<'_>,
    ctx: ContextHandle,
    commands: &[GraphCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let _tz = tracy_zone!("dx12.submit_graph");
    let route_device = commands.iter().any(|c| match c {
        GraphCommand::Compute(gpu_cmd) => is_device_queue_command(gpu_cmd),
        GraphCommand::Render { .. } => true,
    });
    let (command_list, slot_idx, on_device_queue) = acquire_submit_slot(scope, route_device)?;
    let result = submit_graph_with_slot(
        scope,
        ctx,
        commands,
        sync,
        &command_list,
        slot_idx,
        on_device_queue,
    );
    if result.is_err() {
        // Recording failed before submission, or the finish path already
        // released the slot; clearing again is a no-op in the latter case.
        if on_device_queue {
            release_device_direct_slot(scope, slot_idx, None);
        } else if let Some(slot) = scope
            .sc
            .lock_unpoisoned()
            .compute_allocator_pool
            .get_mut(slot_idx)
        {
            slot.in_recording = false;
        }
    }
    result
}

fn submit_graph_with_slot(
    scope: &Dx12SubmitScope<'_>,
    ctx: ContextHandle,
    commands: &[GraphCommand],
    sync: Option<&SubmitSync>,
    command_list: &ID3D12GraphicsCommandList,
    slot_idx: usize,
    on_device_queue: bool,
) -> Result<TimelineValue> {
    let device_handle = scope.device_handle;
    let has_upload = commands.iter().any(|c| match c {
        GraphCommand::Compute(gpu_cmd) => is_upload_command(gpu_cmd),
        GraphCommand::Render { .. } => false,
    });
    if has_upload {
        reclaim_staging(scope);
    }

    let command_list7: ID3D12GraphicsCommandList7 = command_list
        .cast()
        .context("ID3D12GraphicsCommandList7 required")?;

    let uploads = if has_upload {
        stage_uploads(
            scope,
            commands.iter().filter_map(|c| match c {
                GraphCommand::Compute(gpu_cmd) => Some(gpu_cmd),
                GraphCommand::Render { .. } => None,
            }),
        )?
    } else {
        UploadPrepass::default()
    };

    let mut dx_gpu_profile = begin_gpu_profile(
        scope,
        command_list,
        dx12_collect_dispatch_labels_graph(commands),
    );

    claim_pending_texture_inits(scope, &command_list7, on_device_queue);

    let mut row_guard = super::super::frame_table::RowReservation::new(scope.frame_table());
    let (belt_idx_final, pending_deletions, frame_table_row, _rt_geom_keep);
    {
        let _tz_cmds = tracy_zone!("dx12.submit_graph.record_commands");
        let mut cmd_ctx = CmdCtx::new(
            command_list,
            &command_list7,
            on_device_queue,
            &uploads,
            &mut dx_gpu_profile,
        );

        record_graph_commands(
            scope,
            device_handle,
            ctx,
            &mut cmd_ctx,
            &mut row_guard,
            commands,
        )?;

        debug_assert_eq!(
            cmd_ctx.texture_upload_idx,
            uploads.texture_uploads.len(),
            "WriteTexture command count mismatch vs staging pre-pass"
        );
        belt_idx_final = cmd_ctx.belt_idx;
        pending_deletions = cmd_ctx.pending_deletions;
        frame_table_row = row_guard.take();
        _rt_geom_keep = cmd_ctx.rt_geom_descs;
    }

    let tail = compute_submit_tail_barrier(on_device_queue);
    unsafe { barriers::barrier_globals(&command_list7, &[tail]) };

    end_gpu_profile(command_list, dx_gpu_profile.as_ref());

    let used_slots = collect_bindless_slots_from_graph_commands(
        scope,
        commands,
        &scope.buffers().read_unpoisoned().entries,
    );
    let result = finish_submission(
        scope,
        command_list,
        dx_gpu_profile.take(),
        on_device_queue.then_some("device owner handle missing for device-queue render submit"),
        SubmitFinish {
            ctx,
            device_handle,
            slot_idx,
            used_slots,
            frame_table_row,
            pending_deletions,
        },
        StagingFinish {
            texture_uploads: uploads.texture_uploads,
            belt_slices_len: uploads.belt_slices.len(),
            belt_idx: belt_idx_final,
        },
        sync,
    )?;

    Ok(result)
}

pub(in crate::backend::dx12) fn submit_graph(
    state: &Dx12State,
    ctx: ContextHandle,
    commands: &[GraphCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    submit_graph_with_scope(&scope_from_state(state, ctx)?, ctx, commands, sync)
}

#[expect(
    dead_code,
    reason = "retained for deprecated fence-based paths; timeline uses fence internally"
)]
pub(in crate::backend::dx12) fn is_fence_complete(
    state: &Dx12State,
    device_handle: DeviceHandle,
    token: TimelineValue,
) -> bool {
    let Some(logical_device) = state.devices.logical.get(&device_handle) else {
        return false;
    };
    (unsafe { logical_device.fence.GetCompletedValue() }) >= token
}

#[expect(dead_code, reason = "retained for deprecated fence-based paths")]
pub(in crate::backend::dx12) fn wait_fence(
    state: &Dx12State,
    device_handle: DeviceHandle,
    token: TimelineValue,
) -> Result<()> {
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    super::super::utils::wait_for_fence(&logical_device.fence, token)?;

    let completed = unsafe { logical_device.fence.GetCompletedValue() };
    if completed == u64::MAX {
        let reason = unsafe { logical_device.device.GetDeviceRemovedReason() };
        anyhow::bail!("GPU device removed (TDR) after fence wait: {reason:?}");
    }
    Ok(())
}

#[expect(dead_code, reason = "retained for deprecated fence-based paths")]
pub(in crate::backend::dx12) fn wait_fence_timeout(
    state: &Dx12State,
    device_handle: DeviceHandle,
    token: TimelineValue,
    timeout_ms: u32,
) -> Result<bool> {
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    super::super::utils::wait_for_fence_timeout(&logical_device.fence, token, timeout_ms)
}
