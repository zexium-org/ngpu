use super::mtl;
use super::staging::{DEFAULT_STAGING_CHUNK_SIZE, StagingBelt, TextureStagingPool};
use super::types::{MetalState, MetalSubmissionContext, TimelineWaiter, WAIT_SLICE};
use super::{ContextHandle, DeviceHandle};
use crate::backend::ContextDestroyHandle;
use crate::sync::MutexExt;
use anyhow::{Context as _, Result};
use mtl::MTLCommandBufferStatus;
use mtl::{MTLDevice as _, MTLSharedEvent as _};
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

/// Non-blocking retirement horizon; `signaled_value` can lag completion handlers,
/// and task-graph re-record safety uses this value.
pub(super) fn context_gpu_progress(sc: &MetalSubmissionContext) -> u64 {
    let mut progress = sc.timeline_event.signaledValue();
    progress = progress.max(sc.timeline_waiter.completed_value());
    for (tv, cb) in &sc.in_flight_command_buffers {
        // An errored command buffer will never complete; it is retired
        // (its completion handler latched the error and signaled the
        // waiter), so progress must not stall behind it forever.
        if matches!(
            cb.status(),
            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
        ) {
            progress = progress.max(*tv);
        } else {
            break;
        }
    }
    progress
}

/// Max retired seq over live contexts. Sound only because all contexts commit to
/// one FIFO `LogicalDevice::command_queue`; per-context queues would break it.
pub(super) fn device_retired(state: &MetalState, device: DeviceHandle) -> u64 {
    let floor = state
        .devices
        .logical
        .get(&device)
        .map_or(0, |d| d.retired_floor.load(Ordering::Relaxed));
    let max_ctx = state
        .contexts
        .map
        .values()
        .filter_map(|sc_arc| {
            let sc = sc_arc.lock_unpoisoned();
            if sc.device == device {
                Some(context_gpu_progress(&sc))
            } else {
                None
            }
        })
        .max()
        .unwrap_or(0);
    floor.max(max_ctx)
}

/// Context whose reclamation scope is installed on this thread, if any; routes
/// deletions to that context's queue. See issue #190.
pub(super) fn context_handle_for_thread(
    state: &MetalState,
    device: DeviceHandle,
) -> Option<super::ContextHandle> {
    let thread = std::thread::current().id();
    state.contexts.map.iter().find_map(|(h, sc_arc)| {
        let sc = sc_arc.lock_unpoisoned();
        let found = sc.device == device
            && sc
                .reclamation_context
                .is_some_and(|(reclaiming_thread, _)| reclaiming_thread == thread);
        drop(sc);
        found.then_some(*h)
    })
}

pub(super) fn create(state: &mut MetalState, device: DeviceHandle) -> Result<ContextHandle> {
    let ld = state
        .devices
        .logical
        .get(&device)
        .context("Invalid device handle")?;

    let timeline_event = ld
        .device
        .newSharedEvent()
        .ok_or_else(|| anyhow::anyhow!("newSharedEvent returned nil"))?;
    let signal_queue = Arc::new(crate::signal::SignalQueue::new());
    let timeline_waiter = TimelineWaiter::new_with_signals(std::sync::Arc::clone(&signal_queue));
    let residency = super::residency::ContextResidencySlot::connect(&ld.residency);

    let id = state.contexts.next_id;
    state.contexts.next_id = state.contexts.next_id.saturating_add(1);
    ld.context_waiters
        .lock_unpoisoned()
        .insert(id, timeline_waiter.clone());
    state.contexts.map.insert(
        id,
        Arc::new(Mutex::new(MetalSubmissionContext {
            device,
            timeline_event,
            timeline_waiter,
            gpu_timing: Arc::default(),
            host_wait_estimate_ns: Arc::default(),
            signal_queue,
            last_submitted_seq: 0,
            in_flight_command_buffers: VecDeque::new(),
            reclamation_context: None,
            pending_swapchain_returns: Arc::new(Mutex::new(Vec::new())),
            last_committed_timeline: None,
            staging_belt: StagingBelt::new(DEFAULT_STAGING_CHUNK_SIZE),
            texture_staging_pool: TextureStagingPool::new(),
            deletion_queue: super::types::DeletionQueue::new(),
            residency,
        })),
    );
    Ok(id)
}

pub(super) fn destroy(state: &mut MetalState, ctx: ContextHandle) {
    if let Some(work) = detach_for_destroy(state, ctx) {
        crate::backend::run_context_destroy(Box::new(work));
    }
}

pub(super) struct MetalContextDestroyWork {
    sc: super::types::MetalSubmissionContext,
    ld: super::types::SharedLogicalDevice,
}

impl ContextDestroyHandle for MetalContextDestroyWork {
    fn wait(&self) -> Result<()> {
        for (_, cb) in &self.sc.in_flight_command_buffers {
            cb.wait_until_completed();
        }
        // Surface a latched command-buffer error instead of reporting a
        // clean teardown; the device stays marked lost either way.
        if let Some(error) = self.ld.take_cb_error() {
            return Err(error);
        }
        Ok(())
    }

    fn finish(self: Box<Self>) -> Result<()> {
        finish_destroy(self);
        Ok(())
    }
}

pub(super) fn detach_for_destroy(
    state: &mut MetalState,
    ctx: ContextHandle,
) -> Option<MetalContextDestroyWork> {
    let sc_arc = state.contexts.map.remove(&ctx)?;
    // Match the state snapshot: from here the context counts as retired
    // for slot reclamation, so the exhaustion-hook snapshot must too.
    let device = sc_arc.lock_unpoisoned().device;
    if let Some(ld) = state.devices.logical.get(&device) {
        ld.context_waiters.lock_unpoisoned().remove(&ctx);
    }
    let sc_mutex = match std::sync::Arc::try_unwrap(sc_arc) {
        Ok(sc_mutex) => sc_mutex,
        Err(sc_arc) => {
            // Extra owners keep the context alive past destroy; without a
            // wait here its in-flight submissions could still reference
            // slots that destroy-time reclamation recycles, and the
            // retired floor would never advance past its last seq.
            tracing::error!("context {ctx} Arc still has extra owners at destroy; waiting inline");
            let (device, last_seq, cbs) = {
                let sc = sc_arc.lock_unpoisoned();
                (
                    sc.device,
                    sc.last_submitted_seq,
                    sc.in_flight_command_buffers
                        .iter()
                        .map(|(_, cb)| cb.clone())
                        .collect::<Vec<_>>(),
                )
            };
            for cb in &cbs {
                cb.wait_until_completed();
            }
            if let Some(ld) = state.devices.logical.get(&device) {
                ld.retired_floor.fetch_max(last_seq, Ordering::Relaxed);
            }
            sc_arc.lock_unpoisoned().deletion_queue.flush_all();
            return None;
        }
    };
    let sc = sc_mutex
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = sc.device;
    let Some(ld) = state.devices.logical.get(&device).cloned() else {
        // Device already gone: still wait out in-flight work and flush
        // deletions instead of dropping them unwaited.
        for (_, cb) in &sc.in_flight_command_buffers {
            cb.wait_until_completed();
        }
        let mut sc = sc;
        sc.deletion_queue.flush_all();
        return None;
    };
    Some(MetalContextDestroyWork { sc, ld })
}

fn finish_destroy(work: Box<MetalContextDestroyWork>) {
    let MetalContextDestroyWork { mut sc, ld } = *work;
    let device = sc.device;

    sc.staging_belt.destroy_all();
    sc.texture_staging_pool.destroy_all();
    let last_seq = sc.last_submitted_seq;
    super::drain_completed_cbs(&mut sc);
    sc.in_flight_command_buffers.clear();
    let signaled_after = sc.timeline_event.signaledValue();
    let retired_horizon = signaled_after.max(last_seq);
    ld.retired_floor
        .fetch_max(retired_horizon, Ordering::Relaxed);
    sc.deletion_queue.flush_all();
    let _ = device;
}

pub(super) fn context_device(state: &MetalState, ctx: ContextHandle) -> Result<DeviceHandle> {
    Ok(state
        .contexts
        .map
        .get(&ctx)
        .context("invalid context handle")?
        .lock_unpoisoned()
        .device)
}

/// Block until `seq` retires, with no total timeout: a legitimate
/// long kernel is not a lost device. Waiter slices (`WAIT_SLICE`,
/// a re-check interval, not a cap) only re-check the device-lost
/// latch so work that will never retire surfaces as an error.
///
/// # Errors
/// The device is gone or lost, or `seq` is unreached with nothing
/// left to wait on (no in-flight command buffer and no context
/// waiter below `seq`): that state is a bug or a burned value, and
/// returning success would let callers reuse live resources.
pub(super) fn wait_until_device_seq_at_least(
    state: &MetalState,
    device: DeviceHandle,
    seq: u64,
) -> Result<()> {
    if seq == 0 {
        return Ok(());
    }
    let ld = state
        .devices
        .logical
        .get(&device)
        .context("Invalid device handle")?;
    while device_retired(state, device) < seq {
        if let Some(error) = ld.take_cb_error() {
            return Err(error);
        }
        anyhow::ensure!(
            !ld.is_device_lost(),
            "Metal device is lost (earlier command buffer error)"
        );
        if let Some(cb) = oldest_in_flight_cb(state, device) {
            cb.wait_until_completed();
            for sc_arc in state.contexts.map.values() {
                let mut sc = sc_arc.lock_unpoisoned();
                if sc.device == device {
                    super::drain_completed_cbs(&mut sc);
                }
            }
            continue;
        }
        let found_waiter = state.contexts.map.values().find_map(|sc_arc| {
            let sc = sc_arc.lock_unpoisoned();
            if sc.device == device && sc.timeline_event.signaledValue() < seq {
                Some(sc.timeline_waiter.clone())
            } else {
                None
            }
        });
        if let Some(waiter) = found_waiter {
            let _ = waiter.wait_until(seq, WAIT_SLICE);
            continue;
        }
        anyhow::bail!(
            "device_retired ({}) lagged seq ({seq}) on device {device} \
             with nothing left to wait on",
            device_retired(state, device)
        );
    }
    Ok(())
}

pub(super) fn oldest_in_flight_cb(
    state: &MetalState,
    device: DeviceHandle,
) -> Option<mtl::CommandBufferWait> {
    state
        .contexts
        .map
        .values()
        .filter_map(|sc_arc| {
            let sc = sc_arc.lock_unpoisoned();
            if sc.device != device {
                return None;
            }
            sc.in_flight_command_buffers
                .front()
                .map(|(tv, cb)| (*tv, cb.clone()))
        })
        .min_by_key(|(tv, _)| *tv)
        .map(|(_, cb)| cb)
}

/// Snapshot before locking descriptors, so reclaim need not hold both locks.
pub(super) fn snapshot_context_completed_values(
    state: &MetalState,
    device: DeviceHandle,
) -> std::collections::HashMap<ContextHandle, u64> {
    state
        .contexts
        .map
        .iter()
        .filter_map(|(&id, sc_arc)| {
            let sc = sc_arc.lock_unpoisoned();
            if sc.device != device {
                return None;
            }
            let progress = context_gpu_progress(&sc);
            drop(sc);
            Some((id, progress))
        })
        .collect()
}

/// Last submitted seq per context on `device`: the fallback requirement set
/// for slot reclamation when usage recording may have missed a reference.
/// Snapshot before locking descriptors, so reclaim need not hold both locks.
pub(super) fn snapshot_context_submitted_values(
    state: &MetalState,
    device: DeviceHandle,
) -> Vec<(ContextHandle, u64)> {
    // Single-context fast path (destroy fallback, common epoch).
    if state.contexts.map.len() == 1 {
        return state
            .contexts
            .map
            .iter()
            .filter_map(|(&id, sc_arc)| {
                let sc = sc_arc.lock_unpoisoned();
                (sc.device == device && sc.last_submitted_seq > 0)
                    .then_some((id, sc.last_submitted_seq))
            })
            .collect();
    }
    state
        .contexts
        .map
        .iter()
        .filter_map(|(&id, sc_arc)| {
            let sc = sc_arc.lock_unpoisoned();
            if sc.device != device || sc.last_submitted_seq == 0 {
                return None;
            }
            Some((id, sc.last_submitted_seq))
        })
        .collect()
}

pub(super) fn reclamation_barrier(state: &MetalState, device: DeviceHandle, gpu_idle: bool) -> u64 {
    if gpu_idle {
        return 0;
    }
    let thread = std::thread::current().id();
    for sc_arc in state.contexts.map.values() {
        let sc = sc_arc.lock_unpoisoned();
        if sc.device == device
            && let Some((t, epoch)) = sc.reclamation_context
            && t == thread
        {
            return epoch;
        }
    }
    state
        .devices
        .logical
        .get(&device)
        .map_or(0, |d| d.timeline_scheduled_max.load(Ordering::Relaxed))
}
