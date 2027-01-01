use super::{
    ContextHandle, DeferredSlot, DeviceHandle, Dx12GpuProfileResources, Dx12SubmitScope,
    ID3D12CommandList, ID3D12Fence, ID3D12GraphicsCommandList, Result, SubmitSync, TimelineValue,
    allocate_timeline_value, discard_device_direct_slot, drain_info_queue, dump_info_queue,
    release_device_direct_slot, resolve_epoch_waits, tracy_zone,
};
use crate::sync::MutexExt as _;
use crate::sync::RwLockExt as _;
use anyhow::Context as _;
use windows::core::Interface as _;

pub(in crate::backend::dx12) struct SubmitFinish {
    pub(in crate::backend::dx12) ctx: ContextHandle,
    pub(in crate::backend::dx12) device_handle: DeviceHandle,
    pub(in crate::backend::dx12) slot_idx: usize,
    pub(in crate::backend::dx12) used_slots: Vec<DeferredSlot>,
    pub(in crate::backend::dx12) frame_table_row: Option<u32>,
    pub(in crate::backend::dx12) pending_deletions: Vec<super::super::types::PendingDeletion>,
}

pub(in crate::backend::dx12) struct StagingFinish {
    pub(in crate::backend::dx12) texture_uploads: Vec<super::super::texture::StagedTextureUpload>,
    pub(in crate::backend::dx12) belt_slices_len: usize,
    pub(in crate::backend::dx12) belt_idx: usize,
}

fn release_compute_slot(scope: &Dx12SubmitScope<'_>, slot_idx: usize, drop_list: bool) {
    if let Some(slot) = scope
        .sc
        .lock_unpoisoned()
        .compute_allocator_pool
        .get_mut(slot_idx)
    {
        slot.in_recording = false;
        if drop_list {
            slot.command_list = None;
            slot.pre_reset = false;
        }
    }
}

fn signal_recovery_fence(
    queue: &super::ID3D12CommandQueue,
    queue_lock: &std::sync::Arc<std::sync::Mutex<()>>,
    fence: &ID3D12Fence,
    fence_value: TimelineValue,
) {
    let _guard = queue_lock.lock_unpoisoned();
    if let Err(e) = unsafe { queue.Signal(fence, fence_value) } {
        tracing::error!("enqueue failure recovery signal {fence_value} failed: {e}");
    }
}

pub(in crate::backend::dx12) fn execute_signal_and_finish(
    scope: &Dx12SubmitScope<'_>,
    command_list: &ID3D12GraphicsCommandList,
    gpu_profile: Option<Dx12GpuProfileResources>,
    submit: SubmitFinish,
    staging_finish: StagingFinish,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let SubmitFinish {
        ctx,
        device_handle,
        slot_idx,
        used_slots,
        frame_table_row,
        pending_deletions,
    } = submit;
    let StagingFinish {
        texture_uploads: staged_texture_uploads,
        belt_slices_len,
        belt_idx,
    } = staging_finish;

    debug_assert_eq!(
        belt_idx, belt_slices_len,
        "WriteBuffer storage count mismatch vs belt prepass"
    );

    if let Err(e) = unsafe { command_list.Close() } {
        release_compute_slot(scope, slot_idx, true);
        return Err(close_failure_error(
            scope,
            device_handle,
            frame_table_row,
            "command list",
            &e,
        ));
    }

    dump_info_queue(&scope.ld().device, "command list close");
    let cmd_list: ID3D12CommandList = match command_list.cast() {
        Ok(list) => list,
        Err(e) => {
            release_compute_slot(scope, slot_idx, true);
            return Err(close_failure_error(
                scope,
                device_handle,
                frame_table_row,
                "command list cast",
                &e,
            ));
        }
    };

    let logical_device = scope.ld();
    let ctx_fence = scope.ctx_fence.clone();
    let (queue, queue_lock) = {
        let sc = scope.sc.lock_unpoisoned();
        (
            sc.command_queue.clone(),
            std::sync::Arc::clone(&sc.queue_lock),
        )
    };
    // Drain before taking the order lock: deletion may signal the device
    // fence, which takes the same lock.
    drain_completed_context_work(scope, logical_device, &ctx_fence);
    // Allocate and enqueue atomically: otherwise a parallel submit can
    // enqueue (and signal) a larger value first, retiring this submit's
    // deletions, staging, and allocator slot before its work executes.
    let submit_order_lock = std::sync::Arc::clone(&logical_device.submit_order_lock);
    let _order_guard = submit_order_lock.lock_unpoisoned();
    let fence_value = allocate_timeline_value(&logical_device.timeline_next);
    if let Some(row) = frame_table_row {
        super::super::frame_table::record_submission(scope.frame_table(), row, fence_value);
    }

    register_submission(
        scope,
        ctx,
        fence_value,
        slot_idx,
        &used_slots,
        pending_deletions,
    );

    let staged_texture_entries = pooled_upload_entries(staged_texture_uploads);

    let recovery_queue = queue.clone();
    let recovery_queue_lock = std::sync::Arc::clone(&queue_lock);
    let recovery_fence = ctx_fence.clone();
    if let Err(err) = super::super::pending_submit::enqueue_compute_submit(
        logical_device,
        scope.context_fences,
        scope.buffers(),
        scope.sc.clone(),
        queue,
        queue_lock,
        ctx_fence,
        slot_idx,
        vec![Some(cmd_list)],
        sync,
        fence_value,
        route_switch_wait(scope, false),
    ) {
        // The allocated value will never submit; advance the epoch so a
        // later flush waiting on the horizon does not hang on the gap.
        logical_device
            .submission_worker
            .advance_synchronous_epoch(fence_value);
        release_compute_slot(scope, slot_idx, false);
        // The value was registered for deletions, staging, and the
        // frame-table row; signal it so they retire instead of hanging.
        signal_recovery_fence(
            &recovery_queue,
            &recovery_queue_lock,
            &recovery_fence,
            fence_value,
        );
        finish_staging(scope, fence_value, staged_texture_entries);
        return Err(err);
    }
    publish_submission(scope, fence_value, gpu_profile, false);

    finish_staging(scope, fence_value, staged_texture_entries);

    Ok(fence_value)
}

pub(in crate::backend::dx12) fn register_submission(
    scope: &Dx12SubmitScope<'_>,
    ctx: ContextHandle,
    fence_value: TimelineValue,
    slot_idx: usize,
    used_slots: &[DeferredSlot],
    pending_deletions: Vec<super::super::types::PendingDeletion>,
) {
    scope.ld().descriptors.lock_unpoisoned().record_slot_usage(
        ctx,
        fence_value,
        used_slots.iter().copied(),
    );
    let mut sc = scope.sc.lock_unpoisoned();
    for resource in pending_deletions {
        sc.deletion_queue.queue(fence_value, resource);
    }
    if let Some(slot) = sc.compute_allocator_pool.get_mut(slot_idx) {
        slot.fence_value = fence_value;
    }
}

/// `(ctx_fence, previous_value)` to `Wait` on when this submit switches
/// queue relative to the context's previous submit; `None` otherwise.
pub(in crate::backend::dx12) fn route_switch_wait(
    scope: &Dx12SubmitScope<'_>,
    on_device_queue: bool,
) -> Option<(ID3D12Fence, u64)> {
    let sc = scope.sc.lock_unpoisoned();
    if sc.last_submit_on_device_queue == on_device_queue {
        return None;
    }
    let previous = sc
        .last_submitted_seq
        .load(std::sync::atomic::Ordering::Relaxed);
    drop(sc);
    (previous > 0).then(|| (scope.ctx_fence.clone(), previous))
}

pub(in crate::backend::dx12) fn publish_submission(
    scope: &Dx12SubmitScope<'_>,
    fence_value: TimelineValue,
    gpu_profile: Option<Dx12GpuProfileResources>,
    on_device_queue: bool,
) {
    let mut sc = scope.sc.lock_unpoisoned();
    sc.last_submit_on_device_queue = on_device_queue;
    sc.last_submitted_seq
        .store(fence_value, std::sync::atomic::Ordering::Relaxed);
    if let Some(prof) = gpu_profile {
        sc.pending_gpu_profiles.push((fence_value, prof));
    }
}

pub(in crate::backend::dx12) fn close_failure_error(
    scope: &Dx12SubmitScope<'_>,
    device_handle: DeviceHandle,
    frame_table_row: Option<u32>,
    label: &str,
    error: &windows::core::Error,
) -> anyhow::Error {
    if let Some(row) = frame_table_row {
        super::super::frame_table::record_submission(scope.frame_table(), row, 0);
    }
    let diag = scope
        .devices()
        .get(&device_handle)
        .and_then(|dev| drain_info_queue(&dev.device))
        .unwrap_or_else(|| "  (no debug-layer messages; enable NGPU_DX12_DEBUG=1)\n".to_string());
    anyhow::anyhow!(
        "Failed to close {label}: {error} (HRESULT {:#010x})\nDebug layer messages:\n{diag}",
        error.code().0
    )
}

pub(in crate::backend::dx12) fn drain_completed_context_work(
    scope: &Dx12SubmitScope<'_>,
    logical_device: &super::super::types::LogicalDevice,
    ctx_fence: &ID3D12Fence,
) {
    let _tz = crate::tracy_zone!("ngpu.submit.dx12.deletion_drain");
    let ctx_completed = unsafe { ctx_fence.GetCompletedValue() };
    let mut sc_guard = scope.sc.lock_unpoisoned();
    super::super::context::drain_context_deletion_queue_up_to(
        logical_device,
        &mut sc_guard,
        ctx_completed,
    );
    super::super::context::drain_pending_gpu_profiles_up_to(
        logical_device,
        &mut sc_guard,
        ctx_completed,
    );
}

pub(in crate::backend::dx12) fn pooled_upload_entries(
    uploads: Vec<super::super::texture::StagedTextureUpload>,
) -> Vec<super::super::staging::TextureStagingEntry> {
    uploads
        .into_iter()
        .filter_map(|u| match u.source {
            super::super::texture::TextureUploadSource::Pooled(entry) => Some(entry),
            super::super::texture::TextureUploadSource::Direct(_) => None,
        })
        .collect()
}

pub(in crate::backend::dx12) fn finish_staging(
    scope: &Dx12SubmitScope<'_>,
    fence_value: TimelineValue,
    staged_texture_entries: Vec<super::super::staging::TextureStagingEntry>,
) {
    let _tz = crate::tracy_zone!("ngpu.submit.dx12.staging_finish");
    let mut sc = scope.sc.lock_unpoisoned();
    sc.staging_belt.finish(fence_value);
    if !staged_texture_entries.is_empty() {
        sc.texture_staging_pool
            .release(fence_value, staged_texture_entries);
    }
}

/// The direct queue runs asynchronously: resources recorded into the list
/// (e.g. the TLAS instance-descriptor upload) must retire on the submission
/// fence, exactly as on the compute route. Dropping them at submit freed
/// the instance buffer while the build could still read it.
pub(in crate::backend::dx12) fn retire_pending_deletions(
    scope: &Dx12SubmitScope<'_>,
    fence_value: TimelineValue,
    pending_deletions: Vec<super::super::types::PendingDeletion>,
) {
    if super::super::rt_trace_enabled() && !pending_deletions.is_empty() {
        eprintln!(
            "[ngpu dx12 rt] direct-queue submit fence={fence_value} \
             deferring {} pending deletions",
            pending_deletions.len()
        );
    }
    let mut sc = scope.sc.lock_unpoisoned();
    for resource in pending_deletions {
        sc.deletion_queue.queue(fence_value, resource);
    }
}

pub(in crate::backend::dx12) fn execute_signal_and_finish_device(
    scope: &Dx12SubmitScope<'_>,
    command_list: &ID3D12GraphicsCommandList,
    gpu_profile: Option<Dx12GpuProfileResources>,
    finish: SubmitFinish,
    staging: StagingFinish,
    stamp_ctx: ContextHandle,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let SubmitFinish {
        device_handle,
        slot_idx,
        used_slots,
        frame_table_row,
        pending_deletions,
        ..
    } = finish;
    let StagingFinish {
        texture_uploads: staged_texture_uploads,
        ..
    } = staging;
    if let Err(e) = unsafe { command_list.Close() } {
        discard_device_direct_slot(scope, slot_idx);
        return Err(close_failure_error(
            scope,
            device_handle,
            frame_table_row,
            "device render command list",
            &e,
        ));
    }

    dump_info_queue(&scope.ld().device, "device command list close");
    let cmd_list: ID3D12CommandList = match command_list.cast() {
        Ok(list) => list,
        Err(e) => {
            release_device_direct_slot(scope, slot_idx, None);
            return Err(e).context("Failed to cast command list");
        }
    };
    let logical_device = scope.ld();
    let fence_value = {
        let _tz = tracy_zone!("dx12.execute_and_signal_device");
        let mut waits = match resolve_epoch_waits(scope, sync) {
            Ok(waits) => waits,
            Err(e) => {
                release_device_direct_slot(scope, slot_idx, None);
                if let Some(row) = frame_table_row {
                    super::super::frame_table::record_submission(scope.frame_table(), row, 0);
                }
                return Err(e);
            }
        };
        waits.extend(route_switch_wait(scope, true));
        match super::super::utils::execute_with_waits_and_signal_device(
            logical_device,
            &waits,
            &[Some(cmd_list)],
            Some(&scope.ctx_fence),
        ) {
            Ok(v) => v,
            Err(e) => {
                // Execute may have happened without a signalled value;
                // retire the slot rather than reuse its allocator.
                release_device_direct_slot(scope, slot_idx, Some(u64::MAX));
                if let Some(row) = frame_table_row {
                    super::super::frame_table::record_submission(scope.frame_table(), row, 0);
                }
                return Err(e);
            }
        }
    };
    if let Some(row) = frame_table_row {
        super::super::frame_table::record_submission(scope.frame_table(), row, fence_value);
    }
    release_device_direct_slot(scope, slot_idx, Some(fence_value));

    scope
        .sc
        .lock_unpoisoned()
        .last_submitted_seq
        .store(fence_value, std::sync::atomic::Ordering::Relaxed);

    scope.ld().descriptors.lock_unpoisoned().record_slot_usage(
        stamp_ctx,
        fence_value,
        used_slots.iter().copied(),
    );

    {
        let fences = scope.context_fences.read_unpoisoned();
        let dev = scope.ld();
        let descriptors_arc = std::sync::Arc::clone(&dev.descriptors);
        let mut registry = descriptors_arc.lock_unpoisoned();
        registry.drain_ready_slot_reclamations(&fences);
    }

    retire_pending_deletions(scope, fence_value, pending_deletions);
    finish_staging(
        scope,
        fence_value,
        pooled_upload_entries(staged_texture_uploads),
    );
    publish_submission(scope, fence_value, gpu_profile, true);

    Ok(fence_value)
}
