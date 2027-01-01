use super::enqueue::{begin_command_buffer, enqueue_graph_submission, stage_graph_uploads};
use super::lifecycle::submit_with_scope;
use super::profile::{collect_dispatch_labels_graph, create_vulkan_gpu_profile_pool};
use super::recorder::GpuCommandRecorder;
use super::{
    Context, DeviceHandle, GpuCommand, GraphCommand, MutexExt, Result, RwLockExt, SubmitSync,
    TimelineValue, VulkanSubmitScope, VulkanSubmitView, sys, tracy_zone,
};

pub(in super::super) fn submit(
    state: &super::super::types::VulkanState,
    ctx: super::super::ContextHandle,
    commands: Vec<GpuCommand>,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    submit_with_scope(
        &super::super::submit_session::scope_from_state(state, ctx)?,
        ctx,
        commands,
        sync,
    )
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy GpuBackendMut::submit_graph entry point retained for backend parity"
    )
)]
pub(in super::super) fn submit_graph(
    state: &super::super::types::VulkanState,
    ctx: super::super::ContextHandle,
    commands: &[GraphCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    submit_graph_with_scope(
        &super::super::submit_session::scope_from_state(state, ctx)?,
        ctx,
        commands,
        sync,
    )
}

/// Recorded with `ONE_TIME_SUBMIT`; freed once the GPU retires it.
pub(in super::super) fn submit_graph_with_scope(
    scope: &VulkanSubmitScope<'_>,
    ctx: super::super::ContextHandle,
    commands: &[GraphCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    scope.assert_ctx(ctx);
    let _tz = tracy_zone!("vk.submit_graph");
    let route_device = commands
        .iter()
        .any(|c| matches!(c, GraphCommand::Render { .. }));
    let mut uploads = stage_graph_uploads(scope, commands)?;
    let recorded = (|| -> Result<_> {
        let cmd = begin_command_buffer(scope, route_device)?;
        let (dispatch_count, dispatch_labels) = collect_dispatch_labels_graph(commands);
        let vk_gpu_profile = unsafe {
            let ld = scope
                .view
                .devices
                .get(&scope.device_handle)
                .context("Invalid device handle")?;
            create_vulkan_gpu_profile_pool(ld, false, dispatch_count, dispatch_labels)?
        };
        let mut recorder = GpuCommandRecorder::for_graph(
            scope,
            cmd,
            route_device,
            vk_gpu_profile.as_ref(),
            &uploads,
        )?;
        recorder.begin(sync);
        for graph_cmd in commands {
            match graph_cmd {
                GraphCommand::Compute(gpu_cmd) => recorder.record_gpu_command(gpu_cmd)?,
                GraphCommand::Render {
                    target,
                    colors,
                    commands: render_cmds,
                    ..
                } => recorder.record_render_pass((
                    target,
                    colors.as_slice(),
                    render_cmds.as_slice(),
                ))?,
            }
        }
        let finished = recorder.finish()?;
        Ok((finished, vk_gpu_profile))
    })();
    let (finished, vk_gpu_profile) = match recorded {
        Ok(parts) => parts,
        Err(e) => {
            uploads.release_belt_session(scope);
            return Err(e);
        }
    };
    enqueue_graph_submission(
        scope,
        ctx,
        sync,
        commands,
        finished,
        uploads,
        vk_gpu_profile,
    )
}

pub(in super::super) fn reap_timeline_cmd_buffers_up_to_with_view(
    view: &VulkanSubmitView<'_>,
    ctx: super::super::ContextHandle,
    max_completed_value: u64,
) {
    let (device, _ctx_pool, ctx_keys, gfx_keys): (
        DeviceHandle,
        sys::CommandPool,
        Vec<u64>,
        Vec<u64>,
    ) = {
        let Some(sc_arc) = view.contexts.read_unpoisoned().get(&ctx).cloned() else {
            return;
        };
        let sc = sc_arc.lock_unpoisoned();
        if sc.timeline_cmd_buffers.is_empty() && sc.graphics_timeline_cmd_buffers.is_empty() {
            return;
        }
        let ctx_keys: Vec<u64> = sc
            .timeline_cmd_buffers
            .keys()
            .copied()
            .filter(|k| *k <= max_completed_value)
            .collect();
        let gfx_keys: Vec<u64> = sc
            .graphics_timeline_cmd_buffers
            .keys()
            .copied()
            .filter(|k| *k <= max_completed_value)
            .collect();
        (sc.device, sc.command_pool, ctx_keys, gfx_keys)
    };
    let (ctx_cbs, gfx_cbs): (Vec<sys::CommandBuffer>, Vec<sys::CommandBuffer>) = {
        let Some(sc_arc) = view.contexts.read_unpoisoned().get(&ctx).cloned() else {
            return;
        };
        let mut sc = sc_arc.lock_unpoisoned();
        let mut ctx_cbs = Vec::new();
        let mut gfx_cbs = Vec::new();
        for k in &ctx_keys {
            if let Some(cbs) = sc.timeline_cmd_buffers.remove(k) {
                ctx_cbs.extend(cbs);
            }
        }
        for k in &gfx_keys {
            if let Some(cbs) = sc.graphics_timeline_cmd_buffers.remove(k) {
                gfx_cbs.extend(cbs);
            }
        }
        (ctx_cbs, gfx_cbs)
    };
    if let Some(ld) = view.devices.get(&device) {
        if !ctx_cbs.is_empty()
            && let Some(sc_arc) = view.contexts.read_unpoisoned().get(&ctx)
        {
            sc_arc.lock_unpoisoned().free_cmd_buffers.extend(ctx_cbs);
        }
        if !gfx_cbs.is_empty() {
            ld.recycle_device_cmd_buffers(&gfx_cbs);
        }
    }
}

pub(in super::super) fn reap_timeline_cmd_buffers_up_to(
    state: &super::super::types::VulkanState,
    ctx: super::super::ContextHandle,
    max_completed_value: u64,
) {
    reap_timeline_cmd_buffers_up_to_with_view(&state.submit_view(), ctx, max_completed_value);
}
