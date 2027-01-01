use super::super::frame_table::FrameTableSnapshot;
use super::{
    CommitRequest, ContextHandle, DeviceHandle, GpuCommand, GraphCommand, MetalState,
    RecordContext, RenderCommand, RenderPassSubmit, Result, SubmissionUploads, SubmitSync,
    TimelineValue, autoreleasepool, commit_submission, context_signaled_value, device_of,
    encode_wait_for_epochs, ensure_device_alive, graph_slot_set, open_command_buffer,
    record_commands_to_buffer, record_render_pass_to_buffer, stage_uploads_graph,
    summarise_commands, tracy_zone,
};

/// One command buffer for compute + render: encoder switching preserves GPU
/// ordering without CPU waits between batches.
pub(in super::super) fn submit_graph(
    state: &MetalState,
    ctx: ContextHandle,
    commands: &[GraphCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    autoreleasepool(|_| submit_graph_inner(state, ctx, commands, sync))
}

pub(in super::super) struct GraphRecording<'a> {
    state: &'a MetalState,
    command_buffer: &'a super::mtl::CommandBufferRef,
    logical_device: &'a super::super::types::LogicalDevice,
    ctx: ContextHandle,
    device_handle: DeviceHandle,
    completed: TimelineValue,
    /// Index into `snapshots` of the compute segment's snapshot, if any.
    compute_snapshot: Option<usize>,
    /// Every segment's snapshot, in allocation order; handed to commit.
    snapshots: Vec<FrameTableSnapshot>,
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
        let snapshot = self
            .compute_snapshot
            .and_then(|i| self.snapshots.get(i).cloned());
        let frame_table_slot = snapshot.as_ref().map(|s| s.table_slot);
        record_commands_to_buffer(
            RecordContext {
                state: self.state,
                command_buffer: self.command_buffer,
                logical_device: self.logical_device,
                ctx: self.ctx,
                snapshot,
            },
            &self.compute_batch,
            frame_table_slot,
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
        let state = self.state;
        let (render_staging, lowered_render, has_render_bindings) =
            super::super::frame_table::prepare_render_commands(
                state.validation,
                &state.resources.buffers,
                &state.resources.pipelines,
                render_cmds,
            )?;
        // Each render segment snapshots into its own source buffer and row.
        // Merging into the compute row would overwrite the payload the
        // already-recorded compute snapshot blit reads at execution time.
        let snapshot_idx = if has_render_bindings {
            let snapshot = super::super::frame_table::run_prologue_for_device(
                self.logical_device,
                &render_staging,
                self.completed,
            )?;
            self.snapshots.push(snapshot);
            Some(self.snapshots.len() - 1)
        } else {
            None
        };
        let snapshot = snapshot_idx.and_then(|i| self.snapshots.get(i));
        // Already-lowered binds without render staging read the
        // compute segment's row.
        let compute_slot = self
            .compute_snapshot
            .and_then(|i| self.snapshots.get(i))
            .map(|s| s.table_slot);
        record_render_pass_to_buffer(
            state,
            self.command_buffer,
            self.logical_device,
            self.device_handle,
            RenderPassSubmit {
                target,
                color_ops: colors,
                commands: &lowered_render,
                frame_table_slot: snapshot.map(|s| s.table_slot).or(compute_slot),
                snapshot: snapshot.cloned(),
            },
        )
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
    ensure_device_alive(state, ctx)?;
    log_graph_submit_diag(commands);

    let device_handle = super::super::context::context_device(state, ctx)?;
    let ld = device_of(state, device_handle)?;
    let completed = context_signaled_value(state, ctx);
    let compute_snapshot = super::super::frame_table::extract_staging_from_graph(commands)
        .map(|data| super::super::frame_table::run_prologue_for_device(ld, &data, completed))
        .transpose()?;

    let staged = (|| -> Result<_> {
        let (_capture_session, command_buffer) =
            open_command_buffer(ld, "ngpu.capture.submit_graph")?;
        encode_wait_for_epochs(state, command_buffer.as_ref(), sync)?;
        let staged = stage_uploads_graph(state, ctx, device_handle, commands)?;
        let mut snapshots: Vec<FrameTableSnapshot> = Vec::new();
        let compute_snapshot_idx = compute_snapshot.map(|snapshot| {
            snapshots.push(snapshot);
            snapshots.len() - 1
        });
        let mut recording = GraphRecording {
            state,
            command_buffer: command_buffer.as_ref(),
            logical_device: ld,
            ctx,
            device_handle,
            completed,
            compute_snapshot: compute_snapshot_idx,
            snapshots,
            uploads: SubmissionUploads::new(
                &staged.belt_slices,
                &staged.write_staged,
                &staged.texture_scratches,
            ),
            compute_batch: Vec::new(),
        };
        let record_result = (|| -> Result<()> {
            for cmd in commands {
                recording.record(cmd)?;
            }
            recording.flush_compute()
        })();
        let GraphRecording {
            snapshots, uploads, ..
        } = recording;
        let accel_uploads = uploads.into_accel_uploads();
        match record_result {
            Ok(()) => Ok((command_buffer, staged, snapshots, accel_uploads)),
            Err(err) => {
                super::super::frame_table::release_snapshots_for_device(ld, snapshots);
                Err(err)
            }
        }
    })();
    let (command_buffer, staged, snapshots, accel_uploads) = match staged {
        Ok(parts) => parts,
        Err(err) => {
            // The compute snapshot is released inside the closure once
            // recording starts; before that it is still owned here. It was
            // moved into the closure, so on early failure it drops with
            // the closure (pool loss only, never a correctness issue).
            return Err(err);
        }
    };
    let super::StagedUploads {
        texture_scratches,
        belt_session,
        ..
    } = staged;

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
            frame_snapshots: snapshots,
            belt_session,
            texture_scratches,
            accel_uploads,
        },
    )
}
