use super::{
    CommitRequest, Context, ContextHandle, DeviceHandle, GpuCommand, MTLCommandBuffer,
    MTLCommandQueue, MTLSharedEvent, MetalSlotKey, MetalState, MutexExt, RecordContext, Result,
    SubmissionUploads, SubmitSync, TimelineValue, autoreleasepool,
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

/// Reject work on a device lost to a command-buffer error; other devices
/// are unaffected.
pub(in super::super) fn ensure_device_alive(state: &MetalState, ctx: ContextHandle) -> Result<()> {
    let device_handle = super::super::context::context_device(state, ctx)?;
    device_of(state, device_handle)?.ensure_alive()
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
    let CommitRequest {
        command_buffer,
        sync,
        log_kind,
        api_log_commit,
        commit_instant,
        frame_snapshots,
        belt_session,
        texture_scratches,
        accel_uploads,
    } = request;
    // On any pre-commit failure the belt chunks and snapshot sources were
    // never read by the GPU, so they return to their pools.
    let release_uncommitted = |belt_session, frame_snapshots| {
        sc_arc
            .lock_unpoisoned()
            .staging_belt
            .release_session(belt_session);
        super::super::frame_table::release_snapshots_for_device(&ld, frame_snapshots);
    };

    // Resolve before allocating (bad sync must not burn a timeline value); hold the
    // commit-order lock across allocation + enqueue so queue order matches
    // timeline order. See `LogicalDevice::commit_order_lock`.
    let host_sidecar = match resolve_host_sidecar(state, sync) {
        Ok(sidecar) => sidecar,
        Err(err) => {
            release_uncommitted(belt_session, frame_snapshots);
            return Err(err);
        }
    };
    let signal_value = {
        let commit_order = ld.commit_order_lock.lock_unpoisoned();
        let signal_value = super::super::pending_submit::preallocate_device_timeline(&ld);
        ld.descriptors
            .lock_unpoisoned()
            .record_slot_usage(ctx, signal_value, used_slots);
        match super::super::pending_submit::enqueue_metal_commit(
            &ld,
            command_buffer,
            signal_value,
            timeline_event,
            waiter,
            host_sidecar,
            Some(&sc_arc),
            log_kind,
            api_log_commit,
            commit_instant,
        ) {
            Ok(()) => signal_value,
            Err(err) => {
                drop(commit_order);
                release_uncommitted(belt_session, frame_snapshots);
                return Err(err);
            }
        }
    };

    {
        let mut sc = sc_arc.lock_unpoisoned();
        sc.staging_belt.finish_session(belt_session, signal_value);
        sc.texture_staging_pool
            .release(signal_value, texture_scratches);
        // Parallel submissions may arrive out of order; never move watermarks back.
        sc.last_committed_timeline = Some(
            sc.last_committed_timeline
                .map_or(signal_value, |last| last.max(signal_value)),
        );
        sc.last_submitted_seq = sc.last_submitted_seq.max(signal_value);
        for buffer in accel_uploads {
            sc.deletion_queue.queue(
                signal_value,
                super::super::types::PendingDeletion::AccelUpload { buffer },
            );
        }
    }
    super::super::frame_table::recycle_snapshots_for_device(&ld, frame_snapshots, signal_value);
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
    ensure_device_alive(state, ctx)?;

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
    let snapshot = super::super::frame_table::extract_staging_from_commands(commands)
        .map(|data| super::super::frame_table::run_prologue_for_device(ld, &data, completed))
        .transpose()?;
    let prologue_row = snapshot.as_ref().map(|s| s.row);

    let staged = (|| -> Result<_> {
        let (_capture_session, command_buffer) = open_command_buffer(ld, "ngpu.capture.submit")?;
        encode_wait_for_epochs(state, command_buffer.as_ref(), sync)?;
        let staged = stage_uploads(state, ctx, device_handle, commands)?;
        let mut uploads = SubmissionUploads::new(
            &staged.belt_slices,
            &staged.write_staged,
            &staged.texture_scratches,
        );
        record_commands_to_buffer(
            RecordContext {
                state,
                command_buffer: command_buffer.as_ref(),
                logical_device: ld,
                ctx,
                snapshot: snapshot.clone(),
            },
            commands,
            prologue_row,
            &mut uploads,
        )?;
        let accel_uploads = uploads.into_accel_uploads();
        Ok((command_buffer, staged, accel_uploads))
    })();
    let (command_buffer, staged, accel_uploads) = match staged {
        Ok(parts) => parts,
        Err(err) => {
            if let Some(snapshot) = snapshot {
                super::super::frame_table::release_snapshots_for_device(ld, vec![snapshot]);
            }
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
        collect_metal_slots_from_gpu_commands(state, commands),
        CommitRequest {
            command_buffer,
            sync,
            log_kind: "compute",
            api_log_commit: true,
            commit_instant: Some(std::time::Instant::now()),
            frame_snapshots: snapshot.into_iter().collect(),
            belt_session,
            texture_scratches,
            accel_uploads,
        },
    )
}
