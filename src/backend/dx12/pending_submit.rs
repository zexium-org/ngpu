//! Async GPU submission work enqueued on the per-device submission worker.

use super::ContextHandle;
use super::host_wait::HostWait;
use super::types::{
    ContextFenceEntry, LogicalDevice, SharedBufferTable, SharedLogicalDevice,
    SharedSubmissionContext,
};
use crate::backend::submission_worker::PendingSubmit;
use crate::backend::{DeferredHostWrite, SubmitSync};
use crate::sync::{MutexExt, RwLockExt};
use crate::timeline::TimelineValue;
use anyhow::{Context as _, Result};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use windows::Win32::Graphics::Direct3D12::{ID3D12CommandList, ID3D12CommandQueue, ID3D12Fence};

pub(super) fn resolve_queue_waits(
    _ld: &LogicalDevice,
    context_fences: &Arc<RwLock<HashMap<ContextHandle, ContextFenceEntry>>>,
    sync: Option<&SubmitSync>,
) -> Result<Vec<(ID3D12Fence, u64)>> {
    let Some(s) = sync else {
        return Ok(Vec::new());
    };
    let mut waits = Vec::with_capacity(s.waits.len());
    for epoch in &s.waits {
        let producer_fence = context_fences
            .read_unpoisoned()
            .get(&epoch.context)
            .map(|(_, fence, _)| fence.clone())
            .with_context(|| {
                format!(
                    "cross-submit wait: unknown producer context {:?}",
                    epoch.context
                )
            })?;
        waits.push((producer_fence, epoch.value));
    }
    Ok(waits)
}

fn resolve_epoch_host_waits(
    context_fences: &Arc<RwLock<HashMap<ContextHandle, ContextFenceEntry>>>,
    epochs: &[crate::timeline::Epoch],
    kind: &str,
) -> Result<Vec<HostWait>> {
    if epochs.is_empty() {
        return Ok(Vec::new());
    }
    let mut waits = Vec::with_capacity(epochs.len());
    let fences = context_fences.read_unpoisoned();
    for epoch in epochs {
        let (_, producer_fence, _) = fences
            .get(&epoch.context)
            .with_context(|| format!("{kind}: unknown context {:?}", epoch.context))?;
        waits.push(HostWait::Fence {
            fence: producer_fence.clone(),
            value: epoch.value,
        });
    }
    drop(fences);
    Ok(waits)
}

/// Reuse-epoch waits for deferred host writes.
pub(super) fn resolve_host_observed_waits(
    context_fences: &Arc<RwLock<HashMap<ContextHandle, ContextFenceEntry>>>,
    sync: Option<&SubmitSync>,
) -> Result<Vec<HostWait>> {
    let Some(s) = sync else {
        return Ok(Vec::new());
    };
    resolve_epoch_host_waits(context_fences, &s.host_observed_waits, "host-observed wait")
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
        if let Some(base) = buffer.cpu_writable_upload_mapped {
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
    other_waits: &[HostWait],
    buffers: &SharedBufferTable,
    deferred_writes: &[DeferredHostWrite],
) -> Result<()> {
    let _tz = crate::tracy_zone!("ngpu.dx12.pending_submit.apply_host_sidecar_before_gpu");
    for wait in other_waits {
        let _tz = crate::tracy_zone!("dx12.host_wait");
        wait.wait()?;
    }
    apply_deferred_host_writes(buffers, deferred_writes)
}

pub(super) struct Dx12ComputePendingSubmit {
    logical_device: SharedLogicalDevice,
    sc: SharedSubmissionContext,
    queue: ID3D12CommandQueue,
    queue_lock: Arc<std::sync::Mutex<()>>,
    ctx_fence: ID3D12Fence,
    slot_idx: usize,
    command_lists: Vec<Option<ID3D12CommandList>>,
    queue_waits: Vec<(ID3D12Fence, u64)>,
    host_waits: Vec<HostWait>,
    deferred_host_writes: Vec<DeferredHostWrite>,
    buffers: SharedBufferTable,
    fence_value: TimelineValue,
}

impl Dx12ComputePendingSubmit {
    /// A failed job must not poison the context: the allocator slot is
    /// released and the allocated fence value is signalled on the queue
    /// (ordered after any work that did execute), so deletion, staging,
    /// and timeline waits gated on it retire instead of hanging.
    fn recover_failed_submit(&self) {
        {
            let mut sc = self.sc.lock_unpoisoned();
            if let Some(slot) = sc.compute_allocator_pool.get_mut(self.slot_idx) {
                slot.in_recording = false;
            }
        }
        let completed = unsafe { self.ctx_fence.GetCompletedValue() };
        if completed == u64::MAX || completed >= self.fence_value {
            return;
        }
        let queue_lock = Arc::clone(&self.queue_lock);
        let _guard = queue_lock.lock_unpoisoned();
        if let Err(e) = unsafe { self.queue.Signal(&self.ctx_fence, self.fence_value) } {
            tracing::error!(
                "failed submit recovery queue signal {} failed: {e}; signalling from CPU",
                self.fence_value
            );
            if let Err(e) = unsafe { self.ctx_fence.Signal(self.fence_value) } {
                tracing::error!(
                    "failed submit recovery CPU signal {} failed: {e}",
                    self.fence_value
                );
            }
        }
    }
}

impl PendingSubmit for Dx12ComputePendingSubmit {
    fn execute(self: Box<Self>) -> Result<()> {
        let result = self.execute_inner();
        if result.is_err() {
            self.recover_failed_submit();
        }
        result
    }
}

impl Dx12ComputePendingSubmit {
    fn execute_inner(&self) -> Result<()> {
        let _tz = crate::tracy_zone!("ngpu.submit_worker.dx12.compute");
        apply_host_sidecar_before_gpu(&self.host_waits, &self.buffers, &self.deferred_host_writes)?;
        {
            let _tz = crate::tracy_zone!("dx12.submit_worker.pre_reset_slots.before");
            let mut sc = self.sc.lock_unpoisoned();
            super::compute::pre_reset_retired_compute_slots(
                &self.logical_device,
                &mut sc,
                &self.ctx_fence,
            )?;
        }
        super::utils::execute_preallocated_context_submit(
            &self.logical_device,
            &self.queue,
            &self.queue_lock,
            &self.ctx_fence,
            &self.command_lists,
            &self.queue_waits,
            self.fence_value,
        )?;
        {
            let _tz = crate::tracy_zone!("dx12.submit_worker.pre_reset_slots.after");
            let mut sc = self.sc.lock_unpoisoned();
            super::compute::finish_compute_slot_submit(
                &self.logical_device,
                &mut sc,
                &self.ctx_fence,
                self.slot_idx,
            )?;
        }
        Ok(())
    }
}

#[expect(clippy::too_many_arguments)]
pub(super) fn enqueue_compute_submit(
    logical_device: &SharedLogicalDevice,
    context_fences: &Arc<RwLock<HashMap<ContextHandle, ContextFenceEntry>>>,
    buffers: &SharedBufferTable,
    sc: SharedSubmissionContext,
    queue: ID3D12CommandQueue,
    queue_lock: Arc<std::sync::Mutex<()>>,
    ctx_fence: ID3D12Fence,
    slot_idx: usize,
    command_lists: Vec<Option<ID3D12CommandList>>,
    sync: Option<&SubmitSync>,
    fence_value: TimelineValue,
    route_switch_wait: Option<(ID3D12Fence, u64)>,
) -> Result<()> {
    logical_device.submission_worker.check_error()?;
    let mut queue_waits = resolve_queue_waits(logical_device, context_fences, sync)?;
    queue_waits.extend(route_switch_wait);
    let host_waits = resolve_host_observed_waits(context_fences, sync)?;
    let deferred_host_writes = sync.map_or_default(|s| s.deferred_host_writes.clone());
    logical_device.submission_worker.enqueue(
        fence_value,
        Box::new(Dx12ComputePendingSubmit {
            logical_device: Arc::clone(logical_device),
            sc,
            queue,
            queue_lock,
            ctx_fence,
            slot_idx,
            command_lists,
            queue_waits,
            host_waits,
            deferred_host_writes,
            buffers: Arc::clone(buffers),
            fence_value,
        }),
    )
}
