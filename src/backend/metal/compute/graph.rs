use super::{
    CommitRequest, ContextHandle, DeviceHandle, GpuCommand, GraphCommand, MetalState,
    RecordContext, RenderCommand, RenderPassSubmit, Result, SubmissionUploads, SubmitSync,
    TimelineValue, autoreleasepool, commit_submission, context_signaled_value, device_of,
    encode_wait_for_epochs, ensure_device_alive, graph_slot_set, open_command_buffer,
    record_commands_to_buffer, record_render_pass_to_buffer, stage_uploads, summarise_commands,
    tracy_zone,
};

/// One command buffer for compute + render: encoder switching preserves GPU
/// ordering without CPU waits between batches.
pub(in super::super) fn submit_graph(
    state: &MetalState,
    ctx: ContextHandle,
    commands: &[super::super::super::GraphCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    autoreleasepool(|_| submit_graph_inner(state, ctx, commands, sync))
}

pub(in super::super) struct GraphRecording<'a> {
    cx: RecordContext<'a>,
    graph: &'a [GraphCommand],
    device_handle: DeviceHandle,
    completed: TimelineValue,
    prologue_row: Option<u32>,
    uploads: SubmissionUploads<'a>,
    compute_batch: Vec<&'a GpuCommand>,
}

impl<'a> GraphRecording<'a> {
    pub(in super::super) fn record(&mut self, cmd: &'a GraphCommand) -> Result<()> {
        match cmd {
            GraphCommand::Compute(compute) => {
                self.compute_batch.push(compute);
                Ok(())
            }
            GraphCommand::Render {
                target,
                colors,
                commands,
                ..
            } => {
                self.flush_compute()?;
                self.record_render(*target, colors, commands)
            }
        }
    }

    pub(in super::super) fn flush_compute(&mut self) -> Result<()> {
        if self.compute_batch.is_empty() {
            return Ok(());
        }
        record_commands_to_buffer(
            self.cx,
            &self.compute_batch,
            self.prologue_row,
            &mut self.uploads,
        )?;
        self.compute_batch.clear();
        Ok(())
    }

    pub(in super::super) fn record_render(
        &mut self,
        target: super::super::super::RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        render_cmds: &[RenderCommand],
    ) -> Result<()> {
        let state = self.cx.state;
        let (render_staging, lowered_render, has_render_bindings) =
            super::super::frame_table::prepare_render_commands(
                state.validation,
                &state.resources.buffers,
                &state.resources.pipelines,
                render_cmds,
            )?;
        if has_render_bindings {
            self.sync_render_bindings(&render_staging)?;
        }
        record_render_pass_to_buffer(
            state,
            self.cx.command_buffer,
            self.cx.logical_device,
            self.device_handle,
            RenderPassSubmit {
                target,
                color_ops: colors,
                commands: &lowered_render,
                prologue_row: self.prologue_row,
            },
        )
    }

    pub(in super::super) fn sync_render_bindings(&mut self, render_staging: &[u32]) -> Result<()> {
        let ld = self.cx.logical_device;
        let Some(row) = self.prologue_row else {
            self.prologue_row = Some(super::super::frame_table::run_prologue_for_device(
                self.cx.state,
                self.device_handle,
                ld,
                render_staging,
                self.completed,
            )?);
            return Ok(());
        };
        let graph_staging = super::super::frame_table::extract_staging_from_graph(self.graph)
            .map_or_else(
                || vec![0u32; crate::frame_table::FRAME_TABLE_TABLE_U32S],
                |data| data.to_vec(),
            );
        let sync_data = super::super::frame_table::merge_staging_for_render_sync(
            &graph_staging,
            render_staging,
        );
        super::super::frame_table::sync_table_row_to_device(ld, &sync_data, row)
    }
}

pub(in super::super) fn log_graph_submit_diag(commands: &[GraphCommand]) {
    if !tracing::enabled!(target: "ngpu::diag::submit", tracing::Level::INFO) {
        return;
    }
    let gpu_cmds = commands.iter().filter_map(|c| match c {
        GraphCommand::Compute(gc) => Some(gc),
        GraphCommand::Render { .. } => None,
    });
    let (dispatch_count, pipeline_names) = summarise_commands(gpu_cmds);
    let render_passes = commands
        .iter()
        .filter(|c| matches!(c, GraphCommand::Render { .. }))
        .count();
    tracing::info!(
        target: "ngpu::diag::submit",
        dispatch_count,
        render_passes,
        ?pipeline_names,
        "gpu.submit kind=graph"
    );
}

pub(in super::super) fn submit_graph_inner(
    state: &MetalState,
    ctx: ContextHandle,
    commands: &[GraphCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let _tz = tracy_zone!("mtl.submit_graph");
    ensure_device_alive(state)?;
    log_graph_submit_diag(commands);

    let device_handle = super::super::context::context_device(state, ctx)?;
    let ld = device_of(state, device_handle)?;
    let completed = context_signaled_value(state, ctx);
    let prologue_row = super::super::frame_table::extract_staging_from_graph(commands)
        .map(|data| {
            super::super::frame_table::run_prologue_for_device(
                state,
                device_handle,
                ld,
                &data,
                completed,
            )
        })
        .transpose()?;

    let (_capture_session, command_buffer) = open_command_buffer(ld, "ngpu.capture.submit_graph")?;
    encode_wait_for_epochs(state, command_buffer.as_ref(), sync)?;

    let all_compute_cmds: Vec<&GpuCommand> = commands
        .iter()
        .filter_map(|c| match c {
            GraphCommand::Compute(gpu_cmd) => Some(gpu_cmd),
            GraphCommand::Render { .. } => None,
        })
        .collect();
    let (belt_slices, texture_scratches, gpu_idle) =
        stage_uploads(state, ctx, device_handle, &all_compute_cmds)?;

    let mut recording = GraphRecording {
        cx: RecordContext {
            state,
            command_buffer: command_buffer.as_ref(),
            logical_device: ld,
            ctx,
            gpu_idle,
        },
        graph: commands,
        device_handle,
        completed,
        prologue_row,
        uploads: SubmissionUploads::new(&belt_slices, &texture_scratches),
        compute_batch: Vec::with_capacity(all_compute_cmds.len()),
    };
    for cmd in commands {
        recording.record(cmd)?;
    }
    recording.flush_compute()?;
    let GraphRecording {
        prologue_row,
        uploads,
        ..
    } = recording;
    let accel_uploads = uploads.into_accel_uploads();

    commit_submission(
        state,
        ctx,
        device_handle,
        graph_slot_set(state, commands).iter().copied(),
        CommitRequest {
            command_buffer,
            sync,
            log_kind: "graph",
            api_log_commit: false,
            commit_instant: None,
            prologue_row,
            texture_scratches,
            accel_uploads,
        },
    )
}
