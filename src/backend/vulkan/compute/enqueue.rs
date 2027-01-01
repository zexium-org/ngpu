use super::profile::{VulkanGpuProfilePool, enqueue_vulkan_compute_with_housekeeping};
use super::recorder::RecordedCommands;
use super::slots::{collect_slot_keys_from_gpu_commands, collect_slot_keys_from_graph_commands};
use super::submit_helpers::{
    acquire_cmd_buffer, build_submit_signals, context_queue_target, device_graphics_queue_target,
    record_last_submitted, register_submit_timeline,
};
use super::upload_staging::{StagedUploads, reclaim_upload_staging};
use super::{
    Context, GpuCommand, GraphCommand, MutexExt, Ordering, Result, SubmitSync, TimelineValue,
    VulkanSubmitScope, allocate_timeline_value, staging, sys, tracy_zone,
};

pub(in super::super) fn begin_command_buffer(
    scope: &VulkanSubmitScope<'_>,
    on_graphics_queue: bool,
) -> Result<sys::CommandBuffer> {
    let view = &scope.view;
    let device_handle = scope.device_handle;
    let ld = view
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let begin_info = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
        flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
    });
    if on_graphics_queue {
        let cb = ld.acquire_device_cmd_buffer()?;
        if let Err(e) = unsafe { ld.device.begin_command_buffer(cb, &begin_info) } {
            ld.recycle_device_cmd_buffer(cb);
            return Err(anyhow::anyhow!(
                "Failed to begin device command buffer: {e:?}"
            ));
        }
        Ok(cb)
    } else {
        let mut sc = scope.sc.lock_unpoisoned();
        let cb = acquire_cmd_buffer(ld, &mut sc)?;
        if let Err(e) = unsafe { ld.device.begin_command_buffer(cb, &begin_info) } {
            sc.free_cmd_buffers.push(cb);
            drop(sc);
            return Err(anyhow::anyhow!("Failed to begin command buffer: {e:?}"));
        }
        Ok(cb)
    }
}

pub(super) fn stage_graph_uploads(
    scope: &VulkanSubmitScope<'_>,
    commands: &[GraphCommand],
) -> Result<StagedUploads> {
    let compute_commands = || {
        commands.iter().filter_map(|c| match c {
            GraphCommand::Compute(gpu) => Some(gpu),
            GraphCommand::Render { .. } => None,
        })
    };
    let has_write_texture = compute_commands().any(|c| {
        matches!(
            c,
            GpuCommand::WriteTexture { .. } | GpuCommand::WriteTextureRegion { .. }
        )
    });
    let has_upload = has_write_texture
        || compute_commands().any(|c| matches!(c, GpuCommand::WriteBuffer { .. }));
    let mut uploads = StagedUploads::default();
    if has_upload {
        let _rz = tracy_zone!("vk.submit_graph.belt_reclaim");
        let staged = (|| -> Result<()> {
            reclaim_upload_staging(scope, true, has_write_texture)?;
            for command in compute_commands() {
                uploads.stage_write_buffer(scope, command)?;
                uploads.stage_texture_upload(scope, command)?;
            }
            Ok(())
        })();
        if let Err(e) = staged {
            uploads.release_belt_session(scope);
            return Err(e);
        }
    }
    Ok(uploads)
}

pub(super) fn enqueue_compute_submission(
    scope: &VulkanSubmitScope<'_>,
    ctx: super::super::ContextHandle,
    sync: Option<&SubmitSync>,
    commands: &[GpuCommand],
    recorded: RecordedCommands<'_>,
    uploads: StagedUploads,
    vk_gpu_profile: Option<VulkanGpuProfilePool>,
) -> Result<TimelineValue> {
    let view = &scope.view;
    let device_handle = scope.device_handle;
    let RecordedCommands {
        cmd,
        belt_idx,
        row_guard,
        accel_uploads,
        layout_journal,
        ..
    } = recorded;
    let StagedUploads {
        belt_slices,
        texture_scratch: texture_upload_scratch,
        belt_session,
    } = uploads;
    let ld = view
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    // Allocation through enqueue is atomic: worker FIFO order then matches
    // timeline allocation order on this context's semaphore.
    let _order = ld.submit_order_lock.lock_unpoisoned();
    let signal_value = allocate_timeline_value(&ld.timeline_next);
    register_submit_timeline(ld, signal_value, false, ctx);

    let mut used_slots = collect_slot_keys_from_gpu_commands(
        ld.resource_registry.capacity(),
        commands,
        view.compute_pipelines,
        view.rt_pipelines,
        view.buffers,
    );
    // Frame-table row slots are pushed on every bind.
    used_slots.extend(
        scope
            .frame_table
            .row_slots()
            .into_iter()
            .map(super::super::types::SlotKey::StorageBuffer),
    );
    ld.descriptors
        .lock_unpoisoned()
        .record_slot_usage(ctx, signal_value, used_slots);

    let (queue, queue_lock) = context_queue_target(scope);
    let signals = match build_submit_signals(scope, false, signal_value) {
        Ok(signals) => signals,
        Err(e) => {
            retire_unsubmitted(
                scope,
                ld,
                queue,
                &queue_lock,
                signal_value,
                belt_session,
                texture_upload_scratch,
            );
            return Err(e);
        }
    };
    let timeline_sem = scope.sc.lock_unpoisoned().timeline_semaphore;

    row_guard.commit(signal_value);
    record_last_submitted(scope, false, signal_value);
    super::super::accel::queue_uploads(scope, signal_value, accel_uploads);
    {
        let mut sc = scope.sc.lock_unpoisoned();
        sc.timeline_cmd_buffers
            .entry(signal_value)
            .or_default()
            .push(cmd);
    }

    debug_assert_eq!(
        belt_idx,
        belt_slices.len(),
        "WriteBuffer DEVICE_LOCAL count must match belt pre-pass"
    );

    let texture_entries: Vec<staging::TextureStagingEntry> = texture_upload_scratch
        .into_iter()
        .map(|s| s.entry)
        .collect();
    let gpu_profile_work = vk_gpu_profile
        .map(|prof| super::super::pending_submit::VulkanGpuProfileWork { ctx, cmd, prof });

    enqueue_vulkan_compute_with_housekeeping(
        scope,
        device_handle,
        queue,
        queue_lock,
        timeline_sem,
        signal_value,
        signals,
        Some(cmd),
        sync,
        belt_session,
        texture_entries,
        gpu_profile_work,
        layout_journal,
    )?;

    Ok(signal_value)
}

fn record_graph_cmd_buffer(
    scope: &VulkanSubmitScope<'_>,
    route_device: bool,
    signal_value: TimelineValue,
    cmd: sys::CommandBuffer,
) {
    let mut sc = scope.sc.lock_unpoisoned();
    if route_device {
        sc.graphics_timeline_cmd_buffers
            .entry(signal_value)
            .or_default()
            .push(cmd);
    } else {
        sc.timeline_cmd_buffers
            .entry(signal_value)
            .or_default()
            .push(cmd);
    }
}

pub(super) fn enqueue_graph_submission(
    scope: &VulkanSubmitScope<'_>,
    ctx: super::super::ContextHandle,
    sync: Option<&SubmitSync>,
    commands: &[GraphCommand],
    recorded: RecordedCommands<'_>,
    uploads: StagedUploads,
    vk_gpu_profile: Option<VulkanGpuProfilePool>,
) -> Result<TimelineValue> {
    let view = &scope.view;
    let device_handle = scope.device_handle;
    let RecordedCommands {
        cmd,
        on_graphics_queue: route_device,
        row_guard,
        accel_uploads,
        layout_journal,
        ..
    } = recorded;
    let StagedUploads {
        texture_scratch: texture_upload_scratch,
        belt_session,
        ..
    } = uploads;
    let bindless_capacity = view
        .devices
        .get(&device_handle)
        .map_or(0, |ld| ld.resource_registry.capacity());
    let mut used_slots = collect_slot_keys_from_graph_commands(
        bindless_capacity,
        commands,
        view.compute_pipelines,
        view.rt_pipelines,
        view.pipelines,
        view.buffers,
    );
    used_slots.extend(
        scope
            .frame_table
            .row_slots()
            .into_iter()
            .map(super::super::types::SlotKey::StorageBuffer),
    );

    let submit_device = view
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let (queue, queue_lock) = if route_device {
        device_graphics_queue_target(submit_device)
    } else {
        context_queue_target(scope)
    };

    // Allocation through enqueue is atomic (see enqueue_compute_submission).
    let _order = submit_device.submit_order_lock.lock_unpoisoned();
    let signal_value = if route_device {
        super::super::context::reserve_device_owner_timeline_locked(submit_device)
    } else {
        let value = submit_device.timeline_next.fetch_add(1, Ordering::Relaxed);
        register_submit_timeline(submit_device, value, false, ctx);
        value
    };
    submit_device
        .descriptors
        .lock_unpoisoned()
        .record_slot_usage(ctx, signal_value, used_slots.iter().copied());
    let signals = match build_submit_signals(scope, route_device, signal_value) {
        Ok(signals) => signals,
        Err(e) => {
            retire_unsubmitted(
                scope,
                submit_device,
                queue,
                &queue_lock,
                signal_value,
                belt_session,
                texture_upload_scratch,
            );
            return Err(e);
        }
    };
    let timeline_sem = scope.sc.lock_unpoisoned().timeline_semaphore;

    row_guard.commit(signal_value);
    record_last_submitted(scope, route_device, signal_value);
    super::super::accel::queue_uploads(scope, signal_value, accel_uploads);
    record_graph_cmd_buffer(scope, route_device, signal_value, cmd);

    let texture_entries: Vec<staging::TextureStagingEntry> = texture_upload_scratch
        .into_iter()
        .map(|s| s.entry)
        .collect();
    let gpu_profile_work = vk_gpu_profile
        .map(|prof| super::super::pending_submit::VulkanGpuProfileWork { ctx, cmd, prof });

    enqueue_vulkan_compute_with_housekeeping(
        scope,
        device_handle,
        queue,
        queue_lock,
        timeline_sem,
        signal_value,
        signals,
        Some(cmd),
        sync,
        belt_session,
        texture_entries,
        gpu_profile_work,
        layout_journal,
    )?;

    Ok(signal_value)
}

/// A value was allocated but its submission never reached the worker:
/// retire it in FIFO order and release staging against it.
fn retire_unsubmitted(
    scope: &VulkanSubmitScope<'_>,
    ld: &super::super::types::SharedLogicalDevice,
    queue: sys::Queue,
    queue_lock: &std::sync::Arc<std::sync::Mutex<()>>,
    signal_value: TimelineValue,
    belt_session: staging::BeltSession,
    texture_scratch: Vec<super::super::texture::ComputeTextureScratch>,
) {
    let timeline_sem = scope.sc.lock_unpoisoned().timeline_semaphore;
    super::super::pending_submit::enqueue_retire(
        ld,
        queue,
        std::sync::Arc::clone(queue_lock),
        signal_value,
        Vec::new(),
        vec![super::SemaphoreSignal {
            semaphore: timeline_sem,
            value: signal_value,
        }],
    );
    let texture_entries: Vec<staging::TextureStagingEntry> =
        texture_scratch.into_iter().map(|s| s.entry).collect();
    let mut sc = scope.sc.lock_unpoisoned();
    sc.staging_belt.release_session(belt_session, ld);
    if !texture_entries.is_empty() {
        sc.texture_staging_pool
            .release(signal_value, texture_entries);
    }
}
