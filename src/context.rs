//! Submission/timeline context bound to a [`Runtime`].
//!
//! A [`Context`] holds an `Arc` clone of the device substrate so the device
//! outlives every context. Submit, wait, signal, and reclamation APIs live here.

use crate::backend::{BarrierResource, ContextHandle};
use crate::barrier::UsageTracker;
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::sync::MutexExt;
use crate::timeline::TimelineValue;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Post-derivation submit test hook; see `Context::set_submit_hook`.
#[cfg(test)]
pub(crate) type SubmitHook = Arc<dyn Fn(&[BarrierResource]) + Send + Sync>;

/// Cumulative GPU execution timing observed for completed submissions on a [`crate::api::Queue`].
///
/// Backends with native command-buffer hardware timestamps (such as Metal)
/// populate `busy_ns` as the interval union of `[gpu_start, gpu_end]` across
/// completed command buffers on this context, avoiding double-counting when
/// submissions overlap. Backends without lightweight per-submission timestamps
/// leave both fields at `0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContextGpuTiming {
    /// Cumulative non-overlapping GPU execution nanoseconds observed so far.
    pub busy_ns: u64,
    /// Number of completed command buffers folded into this snapshot.
    pub completed_command_buffers: u64,
}

/// Maximum disjoint intervals retained for out-of-order completion callbacks before
/// retiring the oldest interval into `settled_busy_ns`.
#[cfg(all(target_os = "macos", feature = "metal"))]
const GPU_TIMING_REORDER_WINDOW: usize = 64;

#[cfg(all(target_os = "macos", feature = "metal"))]
#[derive(Default)]
struct GpuTimingState {
    base_time_s: Option<f64>,
    settled_busy_ns: u64,
    /// Sorted, disjoint `[start_ns, end_ns)` intervals (`start < end`).
    window: Vec<(u64, u64)>,
    completed_cbs: u64,
}

#[derive(Default)]
pub struct GpuTimingAccumulator {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    state: Mutex<GpuTimingState>,
}

impl GpuTimingAccumulator {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub(crate) fn record_interval_secs(&self, start_s: f64, end_s: f64) {
        let mut st = self.state.lock_unpoisoned();
        st.completed_cbs = st.completed_cbs.saturating_add(1);
        if !(start_s.is_finite() && end_s.is_finite() && start_s > 0.0 && end_s > start_s) {
            return;
        }
        let base_s = *st
            .base_time_s
            .get_or_insert_with(|| (start_s - 3600.0).max(0.0));
        let rel_start_ns =
            crate::checked::sat_u64_from_f64(((start_s - base_s).max(0.0) * 1e9).round());
        let rel_end_ns =
            crate::checked::sat_u64_from_f64(((end_s - base_s).max(0.0) * 1e9).round());
        if rel_end_ns <= rel_start_ns {
            return;
        }

        let mut merged_start = rel_start_ns;
        let mut merged_end = rel_end_ns;
        let first = st.window.partition_point(|&(_, end)| end < merged_start);
        let mut last = first;
        while let Some(&(start, end)) = st.window.get(last) {
            if start > merged_end {
                break;
            }
            merged_start = merged_start.min(start);
            merged_end = merged_end.max(end);
            last += 1;
        }
        st.window
            .splice(first..last, std::iter::once((merged_start, merged_end)));
        while st.window.len() > GPU_TIMING_REORDER_WINDOW {
            let (old_start, old_end) = st.window.remove(0);
            st.settled_busy_ns = st.settled_busy_ns.saturating_add(old_end - old_start);
        }
        drop(st);
    }

    pub(crate) fn snapshot(&self) -> ContextGpuTiming {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let st = self.state.lock_unpoisoned();
            let window_ns: u64 = st.window.iter().map(|&(s, e)| e - s).sum();
            ContextGpuTiming {
                busy_ns: st.settled_busy_ns.saturating_add(window_ns),
                completed_command_buffers: st.completed_cbs,
            }
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        {
            let _ = self;
            ContextGpuTiming::default()
        }
    }
}

/// GPU submission/timeline context for a single device.
///
/// Clone is cheap (`Arc` bump). Multiple contexts may be created per device; each
/// owns its own submission timeline (semaphore/fence/event, signal queue, and on
/// Vulkan/DX12 a fence poller). [`Runtime`] substrate (deletion queue, VRAM ring,
/// placement heap) stays device-scoped.
pub struct Context {
    pub(crate) inner: Arc<ContextInner>,
}

pub struct ContextInner {
    id: u64,
    device: Runtime,
    handle: ContextHandle,
    deletion_flush: Option<Arc<dyn crate::backend::ContextDeferredDeletionFlush>>,
    gpu_progress: Option<Arc<dyn crate::backend::ContextGpuProgress>>,
    gpu_timing: Arc<GpuTimingAccumulator>,
    reclamation_scope: Option<Arc<dyn crate::backend::ContextReclamationScope>>,
    submit_session: Option<Arc<dyn crate::backend::ContextSubmitSession>>,
    high_water_timeline: AtomicU64,
    /// Per-context resource usage state for barrier derivation at submit.
    /// Shared with the runtime's tracker registry (weakly) so resource
    /// destruction can forget the handle in every context, not just the
    /// queue that last used it.
    usage_tracker: Arc<Mutex<UsageTracker<BarrierResource>>>,
    /// Test hook run by `Queue::submit` after barrier derivation commits
    /// and before the backend submit, with the submission's resources.
    /// Lets tests force a derivation/backend ordering interleaving.
    #[cfg(test)]
    submit_hook: Mutex<Option<SubmitHook>>,
}

impl Clone for Context {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context").finish_non_exhaustive()
    }
}

impl Drop for ContextInner {
    fn drop(&mut self) {
        self.deletion_flush.take();
        self.gpu_progress.take();
        self.reclamation_scope.take();
        self.submit_session.take();
        self.device.inner.backend.destroy_context(self.handle);
    }
}

impl Context {
    pub(crate) fn new(device: Runtime) -> Result<Self, NgpuError> {
        let handle = {
            let backend = &device.inner.backend;
            backend
                .create_context(device.inner.handle)
                .map_err(NgpuError::from_backend)?
        };
        let (deletion_flush, reclamation_scope) = {
            let backend = &device.inner.backend;
            let deletion_flush = backend
                .clone_context_deletion_flush(handle)
                .ok_or_else(|| {
                    NgpuError::from_backend(anyhow::anyhow!("missing context deletion flush"))
                })?;
            let reclamation_scope = backend.clone_context_reclamation_scope(handle);
            (deletion_flush, reclamation_scope)
        };
        let (submit_session, gpu_progress, gpu_timing) = {
            let backend = &device.inner.backend;
            (
                backend
                    .clone_context_submit_session(handle)
                    .map_err(NgpuError::from_backend)?,
                backend.clone_context_gpu_progress(handle),
                backend.clone_context_gpu_timing(handle),
            )
        };
        let usage_tracker = Arc::new(Mutex::new(UsageTracker::new()));
        device.register_usage_tracker(&usage_tracker);
        Ok(Self {
            inner: Arc::new(ContextInner {
                id: NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed),
                device,
                handle,
                deletion_flush: Some(deletion_flush),
                gpu_progress,
                gpu_timing,
                reclamation_scope: Some(reclamation_scope),
                submit_session: Some(submit_session),
                high_water_timeline: AtomicU64::new(0),
                usage_tracker,
                #[cfg(test)]
                submit_hook: Mutex::new(None),
            }),
        })
    }

    /// The runtime this context is bound to.
    #[must_use]
    pub fn runtime(&self) -> &Runtime {
        &self.inner.device
    }

    /// Snapshot cumulative non-overlapping GPU execution timing on this context.
    ///
    /// Subtract two snapshots taken around a steady-state loop (after draining or
    /// settling in-flight work) to compute GPU busy time and GPU idle fraction
    /// relative to wall-clock elapsed time.
    #[must_use]
    pub fn gpu_timing(&self) -> ContextGpuTiming {
        self.inner.gpu_timing.snapshot()
    }

    pub(crate) fn id(&self) -> u64 {
        self.inner.id
    }

    pub(crate) fn backend_handle(&self) -> ContextHandle {
        self.inner.handle
    }

    /// Lock the per-context usage tracker (barrier derivation state).
    pub(crate) fn lock_usage_tracker(&self) -> MutexGuard<'_, UsageTracker<BarrierResource>> {
        self.inner.usage_tracker.lock_unpoisoned()
    }

    /// Install (or clear) the post-derivation submit test hook.
    #[cfg(test)]
    pub(crate) fn set_submit_hook(&self, hook: Option<SubmitHook>) {
        *self.inner.submit_hook.lock_unpoisoned() = hook;
    }

    /// Run the post-derivation submit test hook, if installed. The hook
    /// runs with no context locks held (it may block the submit).
    #[cfg(test)]
    pub(crate) fn run_submit_hook(&self, resources: &[BarrierResource]) {
        let hook = self.inner.submit_hook.lock_unpoisoned().clone();
        if let Some(hook) = hook {
            hook(resources);
        }
    }

    pub(crate) fn submit_session(
        &self,
    ) -> Result<&dyn crate::backend::ContextSubmitSession, NgpuError> {
        self.inner.submit_session.as_deref().ok_or_else(|| {
            NgpuError::from_backend(anyhow::anyhow!("context submit session already released"))
        })
    }

    pub(crate) fn classify(&self, e: anyhow::Error) -> NgpuError {
        if self.runtime().is_device_lost() {
            return NgpuError::DeviceLost(crate::error::BackendErrorSource::from_anyhow(e));
        }
        NgpuError::from_backend(e)
    }

    /// Latest GPU completion counter on this context's timeline.
    pub(crate) fn gpu_progress(&self) -> TimelineValue {
        let _tz = crate::tracy_zone!("context.gpu_progress");
        let _query = crate::tracy_zone!("context.gpu_progress.query");
        if let Some(progress) = &self.inner.gpu_progress {
            return progress.gpu_progress();
        }
        self.inner
            .device
            .inner
            .backend
            .gpu_progress(self.inner.handle)
    }

    /// Block until the timeline reaches at least `value`.
    pub(crate) fn wait_until(&self, value: TimelineValue) -> Result<(), NgpuError> {
        self.wait_until_context(self.inner.handle, value)
    }

    pub(crate) fn wait_until_timeout(
        &self,
        value: TimelineValue,
        timeout: Duration,
    ) -> Result<(), NgpuError> {
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return self.wait_until(value);
        };
        if self.gpu_progress() < value {
            let backend = &self.inner.device.inner.backend;
            let submission_wait = backend
                .take_timeline_submission_epoch_wait(self.inner.handle, value)
                .map_err(|e| self.classify(e))?;
            if let Some(wait) = submission_wait
                && !wait.wait_timeout(deadline).map_err(|e| self.classify(e))?
            {
                return Err(NgpuError::SubmitTimeout { timeout });
            }
        }
        loop {
            if self.gpu_progress() >= value {
                return self.wait_until(value);
            }
            if self.runtime().is_device_lost() {
                return Err(NgpuError::DeviceLost(
                    crate::error::BackendErrorSource::from_anyhow(anyhow::anyhow!(
                        "device lost while waiting for timeline value {value}"
                    )),
                ));
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(NgpuError::SubmitTimeout { timeout });
            }
            std::thread::sleep((deadline - now).min(Duration::from_micros(250)));
        }
    }

    fn wait_until_context(
        &self,
        ctx: ContextHandle,
        value: TimelineValue,
    ) -> Result<(), NgpuError> {
        let _tz = crate::tracy_zone!("context.wait_until");
        let progress = self.gpu_progress();
        let already_complete = if ctx == self.inner.handle {
            progress >= value
        } else {
            self.inner.device.context_gpu_progress(ctx) >= value
        };
        let backend = &self.inner.device.inner.backend;
        if !already_complete {
            let submission_wait = backend.take_timeline_submission_epoch_wait(ctx, value);
            let submission_wait = submission_wait.map_err(|e| self.classify(e))?;
            if let Some(wait) = submission_wait {
                let _sw = crate::tracy_zone!("context.wait_until.submission_worker");
                wait.wait().map_err(|e| self.classify(e))?;
            }
            let blocking = backend.take_timeline_blocking_wait(ctx, value);
            let blocking = blocking.map_err(|e| self.classify(e))?;
            if let Some(wait) = blocking {
                let _block = crate::tracy_zone!("context.wait_until.block");
                wait.block().map_err(|e| self.classify(e))?;
            }
        }
        {
            let _finish = crate::tracy_zone!("context.wait_until.finish");
            backend
                .finish_timeline_wait(ctx, value)
                .map_err(|e| self.classify(e))?;
        }
        Ok(())
    }

    /// Block until every submission scheduled on this context has retired.
    ///
    /// Use before destroying surfaces or other resources that may still be
    /// referenced by in-flight work. Prefer [`crate::api::Queue::poll`]
    /// when waiting for a specific receipt.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn wait_until_idle(&self) -> Result<(), NgpuError> {
        let hw = self.high_water_timeline();
        if hw == 0 {
            return Ok(());
        }
        self.wait_until(hw)
    }

    /// Block until every submission scheduled on this context has retired,
    /// or return [`NgpuError::SubmitTimeout`] after `timeout`.
    ///
    /// # Errors
    /// Returns [`NgpuError::SubmitTimeout`] on expiry, or another error if
    /// waiting fails (for example, device loss).
    pub fn wait_until_idle_timeout(&self, timeout: Duration) -> Result<(), NgpuError> {
        let hw = self.high_water_timeline();
        if hw == 0 {
            return Ok(());
        }
        self.wait_until_timeout(hw, timeout)
    }

    /// The largest [`TimelineValue`] ever returned by a submit on this context.
    pub(crate) fn high_water_timeline(&self) -> TimelineValue {
        self.inner.high_water_timeline.load(Ordering::Relaxed)
    }

    pub(crate) fn advance_high_water_timeline(&self, tv: TimelineValue) {
        self.inner
            .high_water_timeline
            .fetch_max(tv, Ordering::Relaxed);
    }

    /// Drain pending backend signals (GPU completion, swapchain, oversubscribed).
    ///
    /// Boundary-crossed events are included for internal servicing only; prefer
    /// [`Self::poll_signals_and_service`] which reclaims and returns client-visible signals.
    pub(crate) fn poll_signals_queued(&self) -> Vec<crate::signal::QueuedSignal> {
        let progress = self.gpu_progress();
        let backend = &self.inner.device.inner.backend;
        backend.poll_signals(self.inner.handle, progress)
    }

    /// Drain pending signals, service boundary-crossed reclamation, return client-visible signals.
    #[must_use]
    pub fn poll_signals_and_service(&self) -> Vec<crate::signal::Signal> {
        let _tz = crate::tracy_zone!("context.poll_signals_and_service");
        let queued = self.poll_signals_queued();
        let latest_boundary = queued.iter().fold(None, |latest, signal| match signal {
            crate::signal::QueuedSignal::BoundaryCrossed { epoch } => {
                Some(latest.unwrap_or(0).max(*epoch))
            }
            crate::signal::QueuedSignal::Client(_) => latest,
        });
        if let Some(epoch) = latest_boundary {
            self.boundary_crossed(epoch);
        }
        queued
            .into_iter()
            .filter_map(|s| match s {
                crate::signal::QueuedSignal::Client(c) => Some(c),
                crate::signal::QueuedSignal::BoundaryCrossed { .. } => None,
            })
            .collect()
    }

    /// Reclaim backend deferred deletions retired at or before `epoch`.
    pub(crate) fn boundary_crossed(&self, epoch: TimelineValue) {
        let _tz = crate::tracy_zone!("context.boundary_crossed");
        if let Some(flush) = &self.inner.deletion_flush {
            flush.flush();
        }
        if let Some(scope) = &self.inner.reclamation_scope {
            scope.set_epoch(Some(epoch));
            scope.set_epoch(None);
        }
        if let Some(flush) = &self.inner.deletion_flush {
            flush.flush();
        }
    }

    /// Pull-side reclamation using this context's current GPU progress.
    pub fn flush_deferred_deletions(&self) {
        self.boundary_crossed(self.gpu_progress());
    }

    #[doc(hidden)]
    #[must_use]
    pub fn deferred_deletion_pending_count(&self) -> usize {
        let backend = &self.inner.device.inner.backend;
        backend.deferred_deletion_pending_count(self.inner.handle)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn in_flight_command_buffer_count(&self) -> usize {
        let backend = &self.inner.device.inner.backend;
        backend.in_flight_command_buffer_count(self.inner.handle)
    }
}
