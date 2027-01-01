use super::types::{
    self, SharedBufferTable, SharedContextMap, SharedLogicalDevice, SharedSubmissionContext,
};
use super::{ContextHandle, DeviceHandle};
use crate::backend::submission_worker::{ImmediateSubmit, PendingSubmit};
use crate::backend::vulkan::sys;
use crate::backend::{DeferredHostWrite, SubmitSync};
use crate::sync::{MutexExt, RwLockExt};
use crate::timeline::TimelineValue;
use anyhow::{Context as _, Result};

use std::sync::Arc;

/// Plain `Send` data; the submit info (with `pNext`) is built on the worker.
#[derive(Clone, Copy)]
pub(super) struct SemaphoreSignal {
    pub semaphore: sys::Semaphore,
    /// Ignored by binary semaphores.
    pub value: u64,
}

impl SemaphoreSignal {
    fn submit_infos(signals: &[Self]) -> Vec<sys::VkSemaphoreSubmitInfo> {
        signals
            .iter()
            .map(|signal| {
                sys::vk_struct!(sys::VkSemaphoreSubmitInfo {
                    semaphore: signal.semaphore.raw(),
                    value: signal.value,
                    stageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits()
                })
            })
            .collect()
    }
}

pub(super) fn resolve_cross_submit_waits(
    contexts: &SharedContextMap,
    sync: Option<&SubmitSync>,
) -> Result<Vec<(sys::Semaphore, u64)>> {
    let Some(s) = sync else {
        return Ok(Vec::new());
    };
    let mut waits = Vec::with_capacity(s.waits.len());
    for epoch in &s.waits {
        let sem = contexts
            .read_unpoisoned()
            .get(&epoch.context)
            .with_context(|| {
                format!(
                    "cross-submit wait: invalid producer context {:?}",
                    epoch.context
                )
            })?
            .lock_unpoisoned()
            .timeline_semaphore;
        waits.push((sem, epoch.value));
    }
    Ok(waits)
}

#[derive(Clone)]
pub(super) struct HostWait {
    semaphore: sys::Semaphore,
    value: u64,
}

fn resolve_epoch_host_wait(
    contexts: &SharedContextMap,
    epoch: &crate::timeline::Epoch,
    kind: &str,
) -> Result<HostWait> {
    let sem = contexts
        .read_unpoisoned()
        .get(&epoch.context)
        .with_context(|| format!("{kind}: invalid context {:?}", epoch.context))?
        .lock_unpoisoned()
        .timeline_semaphore;
    Ok(HostWait {
        semaphore: sem,
        value: epoch.value,
    })
}

pub(super) fn resolve_host_waits(
    contexts: &SharedContextMap,
    sync: Option<&SubmitSync>,
) -> Result<Vec<HostWait>> {
    let Some(s) = sync else {
        return Ok(Vec::new());
    };
    let mut waits = Vec::with_capacity(s.cpu_waits.len() + s.host_observed_waits.len());
    for epoch in &s.cpu_waits {
        waits.push(resolve_epoch_host_wait(
            contexts,
            epoch,
            "cross-submit cpu wait",
        )?);
    }
    for epoch in &s.host_observed_waits {
        waits.push(resolve_epoch_host_wait(
            contexts,
            epoch,
            "host-observed wait",
        )?);
    }
    Ok(waits)
}

fn apply_deferred_host_writes(
    buffers: &SharedBufferTable,
    deferred_writes: &[DeferredHostWrite],
) -> Result<()> {
    for w in deferred_writes {
        let buffers_read = buffers.read_unpoisoned();
        let buffer = buffers_read
            .entries
            .get(&w.buffer)
            .with_context(|| format!("deferred host write: invalid buffer handle {}", w.buffer))?;
        if w.offset + w.data.len() as u64 > buffer.size {
            anyhow::bail!(
                "deferred host write exceeds buffer bounds (handle={}, offset={}, len={}, size={})",
                w.buffer,
                w.offset,
                w.data.len(),
                buffer.size
            );
        }
        if let Some(base) = buffer.host_mapped {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    w.data.as_ptr(),
                    (base as *mut u8).add(usize::try_from(w.offset)?),
                    w.data.len(),
                );
            }
        } else {
            anyhow::bail!(
                "deferred host write requires CPU-writable mapped buffer (handle={})",
                w.buffer
            );
        }
        drop(buffers_read);
    }
    Ok(())
}

fn apply_host_sidecar_before_gpu(
    ld: &SharedLogicalDevice,
    host_waits: &[HostWait],
    buffers: &SharedBufferTable,
    deferred_writes: &[DeferredHostWrite],
) -> Result<()> {
    let _tz = crate::tracy_zone!("ngpu.vk.pending_submit.apply_host_sidecar_before_gpu");
    for wait in host_waits {
        ld.wait_timeline_sliced(wait.semaphore, wait.value)
            .context("host wait on timeline semaphore")?;
    }
    apply_deferred_host_writes(buffers, deferred_writes)
}

pub(super) fn vulkan_post_signal_cleanup(
    ld: &types::LogicalDevice,
    contexts: &SharedContextMap,
    device_handle: DeviceHandle,
    sc: &SharedSubmissionContext,
    completed_hint: u64,
) {
    let ctx_batch = sc
        .lock_unpoisoned()
        .deletion_queue
        .drain_up_to(completed_hint);
    if ctx_batch.is_empty() {
        let descriptors_arc = Arc::clone(&ld.descriptors);
        let completed_values =
            types::snapshot_context_completed_values(&ld.device, contexts, device_handle);
        descriptors_arc
            .lock_unpoisoned()
            .drain_ready_slot_reclamations(&completed_values);
        return;
    }
    let descriptors_arc = Arc::clone(&ld.descriptors);
    let mut registry = descriptors_arc.lock_unpoisoned();
    for r in ctx_batch {
        types::destroy_pending_deletion(ld, &mut registry, r);
    }
    let completed_values =
        types::snapshot_context_completed_values(&ld.device, contexts, device_handle);
    registry.drain_ready_slot_reclamations(&completed_values);
}

pub(super) fn vulkan_drain_context_deletion_up_to(
    ld: &types::LogicalDevice,
    contexts: &SharedContextMap,
    device_handle: DeviceHandle,
    sc: &SharedSubmissionContext,
    completed: u64,
) {
    let _tz = crate::tracy_zone!("ngpu.submit.vk.deletion_drain");
    vulkan_post_signal_cleanup(ld, contexts, device_handle, sc, completed);
}

pub(super) fn vulkan_drain_pending_gpu_profiles_up_to(
    ld: &types::LogicalDevice,
    sc: &mut types::SubmissionContext,
    completed: u64,
) {
    if sc.pending_gpu_profiles.is_empty() {
        return;
    }
    let _tz = crate::tracy_zone!("ngpu.gpu_profile_readback");
    let (ready, pending): (Vec<_>, Vec<_>) = sc
        .pending_gpu_profiles
        .drain(..)
        .partition(|(tv, _)| *tv <= completed);
    sc.pending_gpu_profiles = pending;
    for (tv, prof) in ready {
        if let Err(e) =
            unsafe { super::compute::vulkan_readback_gpu_profile(&ld.device, tv, &prof.prof) }
        {
            tracing::warn!("NGPU_GPU_PROFILE: Vulkan readback failed: {e}");
        }
        let _ = (prof.ctx, prof.cmd);
    }
}

pub(super) fn vulkan_finish_staging_after_enqueue(
    sc: &SharedSubmissionContext,
    signal_value: TimelineValue,
    belt_session: super::staging::BeltSession,
    texture_staging_entries: Vec<super::staging::TextureStagingEntry>,
) {
    if belt_session.active.is_empty() && texture_staging_entries.is_empty() {
        return;
    }
    let _tz = crate::tracy_zone!("ngpu.submit.vk.staging_finish");
    let mut sc_guard = sc.lock_unpoisoned();
    sc_guard
        .staging_belt
        .finish_session(belt_session, signal_value);
    if !texture_staging_entries.is_empty() {
        sc_guard
            .texture_staging_pool
            .release(signal_value, texture_staging_entries);
    }
}

/// One queue submit batch; `cmd: None` is the retire form that only waits
/// and signals, so a dropped submission still advances its timeline value
/// in queue order instead of burning it.
fn submit_batch(
    ld: &types::LogicalDevice,
    queue: sys::Queue,
    queue_lock: &std::sync::Mutex<()>,
    cmd: Option<sys::CommandBuffer>,
    waits: &[(sys::Semaphore, u64, sys::PipelineStageFlags2)],
    signals: &[SemaphoreSignal],
) -> sys::Result<()> {
    let signal_infos = SemaphoreSignal::submit_infos(signals);
    let wait_infos: Vec<sys::VkSemaphoreSubmitInfo> = waits
        .iter()
        .map(|(sem, val, stage)| {
            sys::vk_struct!(sys::VkSemaphoreSubmitInfo {
                semaphore: (*sem).raw(),
                value: *val,
                stageMask: stage.bits()
            })
        })
        .collect();
    let cmd_infos: Vec<sys::VkCommandBufferSubmitInfo> = cmd
        .map(|cmd| {
            sys::vk_struct!(sys::VkCommandBufferSubmitInfo {
                commandBuffer: cmd.raw()
            })
        })
        .into_iter()
        .collect();
    let submit_info2 = sys::vk_struct!(sys::VkSubmitInfo2 {
        waitSemaphoreInfoCount: sys::slice_len(&wait_infos),
        pWaitSemaphoreInfos: sys::slice_ptr(&wait_infos),
        commandBufferInfoCount: sys::slice_len(&cmd_infos),
        pCommandBufferInfos: sys::slice_ptr(&cmd_infos),
        signalSemaphoreInfoCount: sys::slice_len(&signal_infos),
        pSignalSemaphoreInfos: sys::slice_ptr(&signal_infos)
    });
    let _queue_guard = queue_lock.lock_unpoisoned();
    let result = unsafe {
        ld.device
            .queue_submit2(queue, std::slice::from_ref(&submit_info2), sys::Fence::NULL)
    };
    ld.note_sys_result(&result);
    result
}

fn retire_signals(
    ld: &types::LogicalDevice,
    queue: sys::Queue,
    queue_lock: &std::sync::Mutex<()>,
    waits: &[(sys::Semaphore, u64, sys::PipelineStageFlags2)],
    signals: &[SemaphoreSignal],
) -> Result<()> {
    submit_batch(ld, queue, queue_lock, None, waits, signals).map_err(|e| {
        // Mark timeline values burned so sliced waits error instead of
        // hanging; device-lost is also latched by submit_batch.
        for signal in signals {
            ld.note_burned_timeline_value(signal.value);
        }
        anyhow::anyhow!("Vulkan retire submit failed: {e:?}")
    })
}

struct VulkanRetirePending {
    ld: SharedLogicalDevice,
    queue: sys::Queue,
    queue_lock: Arc<std::sync::Mutex<()>>,
    waits: Vec<(sys::Semaphore, u64, sys::PipelineStageFlags2)>,
    signals: Vec<SemaphoreSignal>,
}

impl PendingSubmit for VulkanRetirePending {
    fn execute(self: Box<Self>) -> Result<()> {
        retire_signals(
            &self.ld,
            self.queue,
            &self.queue_lock,
            &self.waits,
            &self.signals,
        )
    }
}

/// Enqueue a retire job for a value whose real submission never ran. FIFO
/// worker order keeps the signal behind every earlier submission.
pub(super) fn enqueue_retire(
    ld: &SharedLogicalDevice,
    queue: sys::Queue,
    queue_lock: Arc<std::sync::Mutex<()>>,
    signal_value: TimelineValue,
    waits: Vec<(sys::Semaphore, u64, sys::PipelineStageFlags2)>,
    signals: Vec<SemaphoreSignal>,
) {
    if let Err(e) = ld.submission_worker.enqueue_retire(
        signal_value,
        Box::new(VulkanRetirePending {
            ld: Arc::clone(ld),
            queue,
            queue_lock,
            waits,
            signals,
        }),
    ) {
        ld.note_burned_timeline_value(signal_value);
        tracing::warn!("Vulkan retire enqueue failed for value {signal_value}: {e}");
    }
}

pub(super) struct VulkanQueueSubmitPending {
    ld: SharedLogicalDevice,
    queue: sys::Queue,
    queue_lock: Arc<std::sync::Mutex<()>>,
    signals: Vec<SemaphoreSignal>,
    cmd: Option<sys::CommandBuffer>,
    wait_semaphores: Vec<(sys::Semaphore, u64)>,
    host_waits: Vec<HostWait>,
    deferred_host_writes: Vec<DeferredHostWrite>,
    buffers: SharedBufferTable,
    /// Layout transitions recorded into `cmd`; settled in `execute`
    /// (kept on success, invalidated when the submit itself fails,
    /// rolled back when the work never reaches the submit).
    layout_journal: types::LayoutJournal,
}

pub(super) struct VulkanGpuProfileWork {
    pub ctx: ContextHandle,
    pub cmd: sys::CommandBuffer,
    pub prof: super::compute::VulkanGpuProfilePool,
}

impl PendingSubmit for VulkanQueueSubmitPending {
    fn execute(mut self: Box<Self>) -> Result<()> {
        let _tz = crate::tracy_zone!("ngpu.submit_worker.vk.queue_submit");
        let waits: Vec<_> = self
            .wait_semaphores
            .iter()
            .map(|(sem, val)| (*sem, *val, sys::PipelineStageFlags2::ALL_COMMANDS))
            .collect();
        let result = apply_host_sidecar_before_gpu(
            &self.ld,
            &self.host_waits,
            &self.buffers,
            &self.deferred_host_writes,
        )
        .and_then(|()| {
            // From here a failure leaves the real layouts unknown.
            self.layout_journal.arm_invalidate();
            submit_batch(
                &self.ld,
                self.queue,
                &self.queue_lock,
                self.cmd,
                &waits,
                &self.signals,
            )
            .map_err(|e| anyhow::anyhow!("Failed queue_submit2 on submission worker: {e:?}"))
        });
        match &result {
            Ok(()) => self.layout_journal.disarm(),
            Err(_) => self.layout_journal.settle_failed(),
        }
        if result.is_err() {
            // The work was dropped; signal the timeline value in queue order
            // so waits, deletion, and row reservation do not stall forever.
            let _ = retire_signals(
                &self.ld,
                self.queue,
                &self.queue_lock,
                &waits,
                &self.signals,
            );
        }
        result
    }
}

#[expect(clippy::too_many_arguments)]
pub(super) fn enqueue_vulkan_submit(
    ld: &SharedLogicalDevice,
    contexts: &SharedContextMap,
    buffers: &SharedBufferTable,
    queue: sys::Queue,
    queue_lock: Arc<std::sync::Mutex<()>>,
    _timeline_sem: sys::Semaphore,
    signal_value: TimelineValue,
    signals: Vec<SemaphoreSignal>,
    cmd: Option<sys::CommandBuffer>,
    sync: Option<&SubmitSync>,
    after: Option<(sys::Semaphore, u64)>,
    layout_journal: types::LayoutJournal,
) -> Result<()> {
    if ld.is_device_lost() {
        let waits = after
            .map_or_default(|(sem, val)| vec![(sem, val, sys::PipelineStageFlags2::ALL_COMMANDS)]);
        enqueue_retire(ld, queue, queue_lock, signal_value, waits, signals);
        anyhow::bail!(crate::error::BackendFailure::DeviceLost);
    }
    let resolved = (|| -> Result<_> {
        let mut wait_semaphores = resolve_cross_submit_waits(contexts, sync)?;
        wait_semaphores.extend(after);
        let host_waits = resolve_host_waits(contexts, sync)?;
        Ok((wait_semaphores, host_waits))
    })();
    let (wait_semaphores, host_waits) = match resolved {
        Ok(parts) => parts,
        Err(e) => {
            let waits = after.map_or_default(|(sem, val)| {
                vec![(sem, val, sys::PipelineStageFlags2::ALL_COMMANDS)]
            });
            enqueue_retire(ld, queue, queue_lock, signal_value, waits, signals);
            return Err(e);
        }
    };
    let deferred_host_writes = sync.map_or_default(|s| s.deferred_host_writes.clone());
    let inline =
        host_waits.is_empty() && deferred_host_writes.is_empty() && ld.submission_worker.is_idle();
    let retire_waits: Vec<_> = wait_semaphores
        .iter()
        .map(|(sem, val)| (*sem, *val, sys::PipelineStageFlags2::ALL_COMMANDS))
        .collect();
    let retire_signals_list = signals.clone();
    let work = Box::new(VulkanQueueSubmitPending {
        ld: Arc::clone(ld),
        queue,
        queue_lock: Arc::clone(&queue_lock),
        signals,
        cmd,
        wait_semaphores,
        host_waits,
        deferred_host_writes,
        buffers: Arc::clone(buffers),
        layout_journal,
    });
    let rejected = if inline {
        match ld
            .submission_worker
            .execute_immediately_checked(signal_value, work)
        {
            ImmediateSubmit::Executed(result) => return result,
            ImmediateSubmit::Rejected(error) => error,
        }
    } else {
        match ld.submission_worker.enqueue(signal_value, work) {
            Ok(()) => return Ok(()),
            Err(error) => error,
        }
    };
    // Never ran: retire the value in worker FIFO order. The latched error
    // that rejected it has been consumed into `rejected` for this caller.
    enqueue_retire(
        ld,
        queue,
        queue_lock,
        signal_value,
        retire_waits,
        retire_signals_list,
    );
    Err(rejected)
}

struct VulkanPresentCopyPendingSubmit {
    ld: SharedLogicalDevice,
    queue: sys::Queue,
    queue_lock: Arc<std::sync::Mutex<()>>,
    copy_cb: sys::CommandBuffer,
    timeline_sem: sys::Semaphore,
    frame_compute_timeline_value: u64,
    image_available_sem: sys::Semaphore,
    signals: Vec<SemaphoreSignal>,
}

impl PendingSubmit for VulkanPresentCopyPendingSubmit {
    fn execute(self: Box<Self>) -> Result<()> {
        let _tz = crate::tracy_zone!("ngpu.submit_worker.vk.present_copy");
        let waits = [
            (
                self.timeline_sem,
                self.frame_compute_timeline_value,
                sys::PipelineStageFlags2::TRANSFER,
            ),
            (
                self.image_available_sem,
                0,
                sys::PipelineStageFlags2::TRANSFER,
            ),
        ];
        let result = submit_batch(
            &self.ld,
            self.queue,
            &self.queue_lock,
            Some(self.copy_cb),
            &waits,
            &self.signals,
        )
        .map_err(|e| {
            anyhow::anyhow!("Failed queue_submit2 on submission worker (present copy): {e:?}")
        });
        if result.is_err() {
            // Consume the acquire wait and signal render-finished + owner
            // timeline so present and later frames do not hang.
            let _ = retire_signals(
                &self.ld,
                self.queue,
                &self.queue_lock,
                &waits,
                &self.signals,
            );
        }
        result
    }
}

#[expect(clippy::too_many_arguments)]
pub(super) fn enqueue_vulkan_present_copy(
    ld: &SharedLogicalDevice,
    queue: sys::Queue,
    queue_lock: Arc<std::sync::Mutex<()>>,
    copy_cb: sys::CommandBuffer,
    timeline_sem: sys::Semaphore,
    frame_compute_timeline_value: u64,
    image_available_sem: sys::Semaphore,
    _render_finished_sem: sys::Semaphore,
    signal_timeline_value: TimelineValue,
    signals: Vec<SemaphoreSignal>,
) -> Result<()> {
    if ld.is_device_lost() {
        enqueue_retire(
            ld,
            queue,
            queue_lock,
            signal_timeline_value,
            vec![
                (
                    timeline_sem,
                    frame_compute_timeline_value,
                    sys::PipelineStageFlags2::TRANSFER,
                ),
                (image_available_sem, 0, sys::PipelineStageFlags2::TRANSFER),
            ],
            signals,
        );
        anyhow::bail!(crate::error::BackendFailure::DeviceLost);
    }
    let retire_waits = vec![
        (
            timeline_sem,
            frame_compute_timeline_value,
            sys::PipelineStageFlags2::TRANSFER,
        ),
        (image_available_sem, 0, sys::PipelineStageFlags2::TRANSFER),
    ];
    let retire_signals_list = signals.clone();
    let result = ld.submission_worker.enqueue(
        signal_timeline_value,
        Box::new(VulkanPresentCopyPendingSubmit {
            ld: Arc::clone(ld),
            queue,
            queue_lock: Arc::clone(&queue_lock),
            copy_cb,
            timeline_sem,
            frame_compute_timeline_value,
            image_available_sem,
            signals,
        }),
    );
    if let Err(error) = result {
        enqueue_retire(
            ld,
            queue,
            queue_lock,
            signal_timeline_value,
            retire_waits,
            retire_signals_list,
        );
        return Err(error);
    }
    Ok(())
}
