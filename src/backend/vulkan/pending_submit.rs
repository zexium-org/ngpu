//! Async GPU submission work enqueued on the per-device submission worker.

use super::types::{
    self, SharedBufferTable, SharedContextMap, SharedLogicalDevice, SharedSubmissionContext,
};
use super::{ContextHandle, DeviceHandle};
use crate::backend::submission_worker::PendingSubmit;
use crate::backend::vulkan::sys;
use crate::backend::{DeferredHostWrite, SubmitSync};
use crate::sync::{MutexExt, RwLockExt};
use crate::timeline::TimelineValue;
use anyhow::{Context as _, Result};

use std::sync::Arc;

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

/// Host-side wait the submission worker performs before `queue_submit2`.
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

/// Resolve [`SubmitSync::cpu_waits`] and [`SubmitSync::host_observed_waits`] for the worker.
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
        let info = sys::vk_struct!(sys::VkSemaphoreWaitInfo {
            semaphoreCount: sys::slice_len(std::slice::from_ref(&wait.semaphore)),
            pSemaphores: sys::slice_ptr(std::slice::from_ref(&wait.semaphore)).cast(),
            pValues: sys::slice_ptr(std::slice::from_ref(&wait.value))
        });
        unsafe { ld.device.wait_semaphores(&info, u64::MAX) }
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

/// Per-context deletion drain + slot reclamation on the render/wait thread.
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

/// Read back deferred GPU profile results once `completed` covers each submit TV.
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
    staging_belt_finish: bool,
    texture_staging_entries: Vec<super::staging::TextureStagingEntry>,
) {
    if !staging_belt_finish && texture_staging_entries.is_empty() {
        return;
    }
    let _tz = crate::tracy_zone!("ngpu.submit.vk.staging_finish");
    let mut sc_guard = sc.lock_unpoisoned();
    if staging_belt_finish {
        sc_guard.staging_belt.finish(signal_value);
    }
    if !texture_staging_entries.is_empty() {
        sc_guard
            .texture_staging_pool
            .release(signal_value, texture_staging_entries);
    }
}

pub(super) struct VulkanQueueSubmitPending {
    ld: SharedLogicalDevice,
    queue: sys::Queue,
    queue_lock: Arc<std::sync::Mutex<()>>,
    signal_semaphore_infos: Vec<sys::VkSemaphoreSubmitInfo>,
    cmd: Option<sys::CommandBuffer>,
    wait_semaphores: Vec<(sys::Semaphore, u64)>,
    host_waits: Vec<HostWait>,
    deferred_host_writes: Vec<DeferredHostWrite>,
    buffers: SharedBufferTable,
}

pub(super) struct VulkanGpuProfileWork {
    pub ctx: ContextHandle,
    pub cmd: sys::CommandBuffer,
    pub prof: super::compute::VulkanGpuProfilePool,
}

// SAFETY: the only non-`Send` data are the `pNext` pointers in `signal_semaphore_infos`.
// Each is null: built by `vk_struct!` (`new_pnext()`) without `chain!`, never reassigned. Null pointers reference no memory, so moving the value
// across threads cannot create aliasing or dangling access. Remaining fields are `Send`:
// handle newtypes (`sys::Queue` is `Send`/`Sync`, queue use serialised by `queue_lock`),
// `Arc<_>` and plain integers.
#[expect(clippy::non_send_fields_in_send_ty, reason = "pNext pointers are null")]
unsafe impl Send for VulkanQueueSubmitPending {}

impl PendingSubmit for VulkanQueueSubmitPending {
    fn execute(self: Box<Self>) -> Result<()> {
        let _tz = crate::tracy_zone!("ngpu.submit_worker.vk.queue_submit");
        apply_host_sidecar_before_gpu(
            &self.ld,
            &self.host_waits,
            &self.buffers,
            &self.deferred_host_writes,
        )?;
        let wait_infos: Vec<sys::VkSemaphoreSubmitInfo> = self
            .wait_semaphores
            .iter()
            .map(|(sem, val)| {
                sys::vk_struct!(sys::VkSemaphoreSubmitInfo {
                    semaphore: (*sem).raw(),
                    value: *val,
                    stageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits()
                })
            })
            .collect();
        let queue_submit_result = {
            let _queue_guard = self.queue_lock.lock_unpoisoned();
            let _submit = crate::tracy_zone!("ngpu.submit_worker.vk.queue_submit2");
            match (self.cmd, wait_infos.is_empty()) {
                (Some(cmd), true) => {
                    let cmd_info = sys::vk_struct!(sys::VkCommandBufferSubmitInfo {
                        commandBuffer: cmd.raw()
                    });
                    let submit_info2 = sys::vk_struct!(sys::VkSubmitInfo2 {
                        commandBufferInfoCount: sys::slice_len(std::slice::from_ref(&cmd_info)),
                        pCommandBufferInfos: sys::slice_ptr(std::slice::from_ref(&cmd_info)),
                        signalSemaphoreInfoCount: sys::slice_len(&self.signal_semaphore_infos),
                        pSignalSemaphoreInfos: sys::slice_ptr(&self.signal_semaphore_infos)
                    });
                    unsafe {
                        self.ld.device.queue_submit2(
                            self.queue,
                            std::slice::from_ref(&submit_info2),
                            sys::Fence::NULL,
                        )
                    }
                }
                (Some(cmd), false) => {
                    let cmd_info = sys::vk_struct!(sys::VkCommandBufferSubmitInfo {
                        commandBuffer: cmd.raw()
                    });
                    let submit_info2 = sys::vk_struct!(sys::VkSubmitInfo2 {
                        commandBufferInfoCount: sys::slice_len(std::slice::from_ref(&cmd_info)),
                        pCommandBufferInfos: sys::slice_ptr(std::slice::from_ref(&cmd_info)),
                        waitSemaphoreInfoCount: sys::slice_len(&wait_infos),
                        pWaitSemaphoreInfos: sys::slice_ptr(&wait_infos),
                        signalSemaphoreInfoCount: sys::slice_len(&self.signal_semaphore_infos),
                        pSignalSemaphoreInfos: sys::slice_ptr(&self.signal_semaphore_infos)
                    });
                    unsafe {
                        self.ld.device.queue_submit2(
                            self.queue,
                            std::slice::from_ref(&submit_info2),
                            sys::Fence::NULL,
                        )
                    }
                }
                (None, true) => {
                    let submit_info2 = sys::vk_struct!(sys::VkSubmitInfo2 {
                        signalSemaphoreInfoCount: sys::slice_len(&self.signal_semaphore_infos),
                        pSignalSemaphoreInfos: sys::slice_ptr(&self.signal_semaphore_infos)
                    });
                    unsafe {
                        self.ld.device.queue_submit2(
                            self.queue,
                            std::slice::from_ref(&submit_info2),
                            sys::Fence::NULL,
                        )
                    }
                }
                (None, false) => {
                    let submit_info2 = sys::vk_struct!(sys::VkSubmitInfo2 {
                        waitSemaphoreInfoCount: sys::slice_len(&wait_infos),
                        pWaitSemaphoreInfos: sys::slice_ptr(&wait_infos),
                        signalSemaphoreInfoCount: sys::slice_len(&self.signal_semaphore_infos),
                        pSignalSemaphoreInfos: sys::slice_ptr(&self.signal_semaphore_infos)
                    });
                    unsafe {
                        self.ld.device.queue_submit2(
                            self.queue,
                            std::slice::from_ref(&submit_info2),
                            sys::Fence::NULL,
                        )
                    }
                }
            }
        };
        queue_submit_result.context("Failed queue_submit2 on submission worker")?;
        Ok(())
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
    signal_semaphore_infos: Vec<sys::VkSemaphoreSubmitInfo>,
    cmd: Option<sys::CommandBuffer>,
    sync: Option<&SubmitSync>,
) -> Result<()> {
    ld.submission_worker.check_error()?;
    let wait_semaphores = resolve_cross_submit_waits(contexts, sync)?;
    let host_waits = resolve_host_waits(contexts, sync)?;
    let deferred_host_writes = sync.map_or_default(|s| s.deferred_host_writes.clone());
    let inline =
        host_waits.is_empty() && deferred_host_writes.is_empty() && ld.submission_worker.is_idle();
    let work = Box::new(VulkanQueueSubmitPending {
        ld: Arc::clone(ld),
        queue,
        queue_lock,
        signal_semaphore_infos,
        cmd,
        wait_semaphores,
        host_waits,
        deferred_host_writes,
        buffers: Arc::clone(buffers),
    });
    if inline {
        ld.submission_worker.execute_immediately(signal_value, work)
    } else {
        ld.submission_worker.enqueue(signal_value, work)
    }
}

struct VulkanPresentCopyPendingSubmit {
    ld: SharedLogicalDevice,
    queue: sys::Queue,
    queue_lock: Arc<std::sync::Mutex<()>>,
    copy_cb: sys::CommandBuffer,
    timeline_sem: sys::Semaphore,
    frame_compute_timeline_value: u64,
    image_available_sem: sys::Semaphore,
    signal_semaphore_infos: Vec<sys::VkSemaphoreSubmitInfo>,
}

// SAFETY: the only non-`Send` data are the `pNext` pointers in `signal_semaphore_infos`.
// Each is null: built by `vk_struct!` (`new_pnext()`) without `chain!`, never reassigned. Null pointers reference no memory, so moving the value
// across threads cannot create aliasing or dangling access. Remaining fields are `Send`:
// handle newtypes (`sys::Queue` is `Send`/`Sync`, queue use serialised by `queue_lock`),
// `Arc<_>` and plain integers.
#[expect(clippy::non_send_fields_in_send_ty, reason = "pNext pointers are null")]
unsafe impl Send for VulkanPresentCopyPendingSubmit {}

impl PendingSubmit for VulkanPresentCopyPendingSubmit {
    fn execute(self: Box<Self>) -> Result<()> {
        let _tz = crate::tracy_zone!("ngpu.submit_worker.vk.present_copy");
        let _queue_guard = self.queue_lock.lock_unpoisoned();
        let cmd_info = sys::vk_struct!(sys::VkCommandBufferSubmitInfo {
            commandBuffer: self.copy_cb.raw()
        });
        let wait_compute_done = sys::vk_struct!(sys::VkSemaphoreSubmitInfo {
            semaphore: self.timeline_sem.raw(),
            value: self.frame_compute_timeline_value,
            stageMask: sys::PipelineStageFlags2::TRANSFER.bits()
        });
        let wait_acq = sys::vk_struct!(sys::VkSemaphoreSubmitInfo {
            semaphore: self.image_available_sem.raw(),
            value: 0,
            stageMask: sys::PipelineStageFlags2::TRANSFER.bits()
        });
        let waits = [wait_compute_done, wait_acq];
        let submit = sys::vk_struct!(sys::VkSubmitInfo2 {
            waitSemaphoreInfoCount: sys::slice_len(&waits),
            pWaitSemaphoreInfos: sys::slice_ptr(&waits),
            commandBufferInfoCount: sys::slice_len(std::slice::from_ref(&cmd_info)),
            pCommandBufferInfos: sys::slice_ptr(std::slice::from_ref(&cmd_info)),
            signalSemaphoreInfoCount: sys::slice_len(&self.signal_semaphore_infos),
            pSignalSemaphoreInfos: sys::slice_ptr(&self.signal_semaphore_infos)
        });
        let _submit = crate::tracy_zone!("ngpu.submit_worker.vk.queue_submit2");
        unsafe {
            self.ld.device.queue_submit2(
                self.queue,
                std::slice::from_ref(&submit),
                sys::Fence::NULL,
            )
        }
        .context("Failed queue_submit2 on submission worker (present copy)")?;
        Ok(())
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
    signal_semaphore_infos: Vec<sys::VkSemaphoreSubmitInfo>,
) -> Result<()> {
    ld.submission_worker.check_error()?;
    ld.submission_worker.enqueue(
        signal_timeline_value,
        Box::new(VulkanPresentCopyPendingSubmit {
            ld: Arc::clone(ld),
            queue,
            queue_lock,
            copy_cb,
            timeline_sem,
            frame_compute_timeline_value,
            image_available_sem,
            signal_semaphore_infos,
        }),
    )
}
