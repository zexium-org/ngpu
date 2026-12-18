//! Per-context submission stream lifecycle (Metal).

use super::mtl;
use super::staging::{DEFAULT_STAGING_CHUNK_SIZE, StagingBelt, TextureStagingPool};
use super::types::{MetalState, MetalSubmissionContext, TimelineWaiter};
use super::{ContextHandle, DeviceHandle};
use crate::backend::ContextDestroyHandle;
use crate::sync::MutexExt;
use anyhow::{Context as _, Result};
use mtl::MTLCommandBufferStatus;
use mtl::{MTLCommandBuffer as _, MTLDevice as _, MTLSharedEvent as _};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

/// Best-effort retirement horizon for one context without blocking.
///
/// `MTLSharedEvent::signaled_value` can lag completion handlers and individual
/// command-buffer completion; task-graph re-record safety uses this value.
pub(super) fn context_gpu_progress(sc: &MetalSubmissionContext) -> u64 {
    let mut progress = sc.timeline_event.signaledValue();
    progress = progress.max(sc.timeline_waiter.completed_value());
    for (tv, cb) in &sc.in_flight_command_buffers {
        if cb.status() == MTLCommandBufferStatus::Completed {
            progress = progress.max(*tv);
        } else {
            break;
        }
    }
    progress
}

/// Latest device-global seq retired on `device` (max over live context shared events, floored).
///
/// Sound only because all contexts commit to a single `LogicalDevice::command_queue`
/// (FIFO order guaranteed by Metal).  If contexts ever get their own queues, the
/// `max`-over-contexts approach breaks: a slot freed once context A retires could
/// still be live in context B.  See `LogicalDevice::command_queue` for details.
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

/// Returns the `ContextHandle` whose reclamation context is installed on the current thread
/// for a context on `device`, if any.
///
/// Used to route resource deletions into the owning context's deletion queue (rather than
/// the device-wide queue) so they reclaim on the context's own clock.  See issue #190.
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
            cb.waitUntilCompleted();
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
    let sc_mutex = std::sync::Arc::try_unwrap(sc_arc)
        .map_err(|_| tracing::error!("context {ctx} Arc still has extra owners at destroy"))
        .ok()?;
    let sc = sc_mutex
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = sc.device;
    let ld = state.devices.logical.get(&device)?.clone();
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

/// Block until the device-global submission sequence `seq` has retired.
///
/// Returns `false` if `timeout` elapses before retirement completes.
pub(super) fn wait_until_device_seq_at_least(
    state: &MetalState,
    device: DeviceHandle,
    seq: u64,
    timeout: std::time::Duration,
) -> bool {
    if seq == 0 {
        return true;
    }
    let start = std::time::Instant::now();
    while device_retired(state, device) < seq {
        if start.elapsed() >= timeout {
            return false;
        }
        let remaining = timeout.saturating_sub(start.elapsed());
        if let Some(cb) = oldest_in_flight_cb(state, device) {
            cb.waitUntilCompleted();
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
            let _ = waiter.wait_until(seq, remaining);
            continue;
        }
        debug_assert!(
            device_retired(state, device) >= seq,
            "device_retired ({}) lagged seq ({}) with nothing left to wait on",
            device_retired(state, device),
            seq
        );
        return false;
    }
    true
}

/// Oldest in-flight command buffer across all contexts on `device` (by timeline value).
pub(super) fn oldest_in_flight_cb(
    state: &MetalState,
    device: DeviceHandle,
) -> Option<Retained<ProtocolObject<dyn mtl::MTLCommandBuffer>>> {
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
                .map(|(tv, cb)| (*tv, Retained::clone(cb)))
        })
        .min_by_key(|(tv, _)| *tv)
        .map(|(_, cb)| cb)
}

/// Snapshot completed timeline values for every context on `device`.
///
/// Call before locking descriptors so slot reclaim can evaluate last-use epochs
/// without holding both locks.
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

/// Reclamation epoch installed on the current thread for any context on `device`.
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
