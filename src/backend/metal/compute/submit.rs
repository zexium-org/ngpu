use super::{
    CommitRequest, Context, ContextHandle, DeviceHandle, GpuCommand, MTLCommandBuffer,
    MTLCommandQueue, MTLSharedEvent, MetalSlotKey, MetalState, MutexExt, Ordering, RecordContext,
    Result, SubmissionUploads, SubmitSync, TimelineValue, autoreleasepool,
    collect_metal_slots_from_gpu_commands, encode_wait_for_epochs, maybe_log_mem_diag, mtl,
    record_commands_to_buffer, resolve_host_sidecar, stage_uploads, summarise_commands, tracy_zone,
};

/// Non-blocking submit; returns the signaled timeline value.
pub(in super::super) fn submit(
    state: &MetalState,
    ctx: ContextHandle,
    commands: &[GpuCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    autoreleasepool(|_| submit_inner(state, ctx, commands, sync))
}

/// Reject work after a wait timeout marked the device lost.
pub(in super::super) fn ensure_device_alive(state: &MetalState) -> Result<()> {
    anyhow::ensure!(
        !state.device_lost.load(Ordering::Relaxed),
        "GPU device is lost (earlier wait timed out); refusing to submit new work"
    );
    Ok(())
}

pub(in super::super) fn device_of(
    state: &MetalState,
    device_handle: DeviceHandle,
) -> Result<&super::super::types::SharedLogicalDevice> {
    state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")
}

pub(in super::super) fn context_signaled_value(
    state: &MetalState,
    ctx: ContextHandle,
) -> TimelineValue {
    state.contexts.map.get(&ctx).map_or(0, |sc_arc| {
        sc_arc.lock_unpoisoned().timeline_event.signaledValue()
    })
}

pub(in super::super) fn open_command_buffer(
    ld: &super::super::types::LogicalDevice,
    label: &str,
) -> Result<(
    super::super::metal_capture::CaptureSession,
    mtl::CommandBuffer,
)> {
    let capture_session =
        super::super::metal_capture::CaptureSession::start(ld.command_queue.as_ref());
    let command_buffer = ld
        .command_queue
        .commandBuffer()
        .map(mtl::CommandBuffer::from)
        .context("commandBuffer returned nil")?;
    if capture_session.is_active() {
        command_buffer.setLabel(Some(&mtl::NSString::from_str(label)));
    }
    Ok((capture_session, command_buffer))
}

pub(in super::super) fn commit_submission(
    state: &MetalState,
    ctx: ContextHandle,
    device_handle: DeviceHandle,
    used_slots: impl IntoIterator<Item = MetalSlotKey>,
    request: CommitRequest<'_>,
) -> Result<TimelineValue> {
    let ld = device_of(state, device_handle)?.clone();
    let sc_arc = state
        .contexts
        .map
        .get(&ctx)
        .context("Invalid context handle")?
        .clone();
    let (waiter, timeline_event) = {
        let sc = sc_arc.lock_unpoisoned();
        (sc.timeline_waiter.clone(), sc.timeline_event.clone())
    };

    // Resolve before allocating (bad sync must not burn a timeline value); hold the
    // commit-order lock across allocation + enqueue so queue order matches
    // timeline order. See `LogicalDevice::commit_order_lock`.
    let host_sidecar = resolve_host_sidecar(state, request.sync)?;
    let signal_value = {
        let _commit_order = ld.commit_order_lock.lock_unpoisoned();
        let signal_value = super::super::pending_submit::preallocate_device_timeline(&ld);
        ld.descriptors
            .lock_unpoisoned()
            .record_slot_usage(ctx, signal_value, used_slots);
        super::super::pending_submit::enqueue_metal_commit(
            &ld,
            request.command_buffer,
            signal_value,
            timeline_event,
            waiter,
            host_sidecar,
            Some(&sc_arc),
            request.log_kind,
            request.api_log_commit,
            request.commit_instant,
        )?;
        signal_value
    };

    {
        let mut sc = sc_arc.lock_unpoisoned();
        sc.staging_belt.finish(signal_value);
        sc.texture_staging_pool
            .release(signal_value, request.texture_scratches);
        // Parallel submissions may arrive out of order; never move watermarks back.
        sc.last_committed_timeline = Some(
            sc.last_committed_timeline
                .map_or(signal_value, |last| last.max(signal_value)),
        );
        sc.last_submitted_seq = sc.last_submitted_seq.max(signal_value);
        for buffer in request.accel_uploads {
            sc.deletion_queue.queue(
                signal_value,
                super::super::types::PendingDeletion::AccelUpload { buffer },
            );
        }
    }
    if let Some(row) = request.prologue_row {
        super::super::frame_table::record_submission_for_device(&ld, row, signal_value);
    }
    super::super::drain_context_deletion_queue_to_signaled(&sc_arc);
    let retired = super::super::context::device_retired(state, device_handle);
    super::super::process_device_deletions_up_to(state, device_handle, retired);
    maybe_log_mem_diag(&ld);

    Ok(signal_value)
}

pub(in super::super) fn submit_inner(
    state: &MetalState,
    ctx: ContextHandle,
    commands: &[GpuCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let _tz = tracy_zone!("mtl.submit");
    ensure_device_alive(state)?;

    let mut owned_commands = commands.to_vec();
    crate::frame_table::lower_gpu_commands(&mut owned_commands);
    let commands = owned_commands.as_slice();

    if tracing::enabled!(target: "ngpu::diag::submit", tracing::Level::INFO) {
        let (dispatch_count, pipeline_names) = summarise_commands(commands.iter());
        tracing::info!(
            target: "ngpu::diag::submit",
            dispatch_count,
            ?pipeline_names,
            "gpu.submit kind=compute"
        );
    }

    let device_handle = super::super::context::context_device(state, ctx)?;
    let ld = device_of(state, device_handle)?;
    let completed = context_signaled_value(state, ctx);
    let prologue_row = super::super::frame_table::extract_staging_from_commands(commands)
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

    let (_capture_session, command_buffer) = open_command_buffer(ld, "ngpu.capture.submit")?;
    encode_wait_for_epochs(state, command_buffer.as_ref(), sync)?;

    let (belt_slices, texture_scratches, gpu_idle) =
        stage_uploads(state, ctx, device_handle, commands)?;
    let mut uploads = SubmissionUploads::new(&belt_slices, &texture_scratches);
    record_commands_to_buffer(
        RecordContext {
            state,
            command_buffer: command_buffer.as_ref(),
            logical_device: ld,
            ctx,
            gpu_idle,
        },
        commands,
        prologue_row,
        &mut uploads,
    )?;
    let accel_uploads = uploads.into_accel_uploads();

    commit_submission(
        state,
        ctx,
        device_handle,
        collect_metal_slots_from_gpu_commands(state, commands),
        CommitRequest {
            command_buffer,
            sync,
            log_kind: "compute",
            api_log_commit: true,
            commit_instant: Some(std::time::Instant::now()),
            prologue_row,
            texture_scratches,
            accel_uploads,
        },
    )
}
