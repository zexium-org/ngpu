//! Submission/timeline context bound to a [`Runtime`]; holds an `Arc`
//! clone so the device outlives every context.

use crate::backend::{BarrierResource, ContextHandle};
use crate::barrier::UsageTracker;
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::sync::MutexExt;
use crate::timeline::{SubmissionIndex, TimelineValue};
use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Post-derivation submit test hook; see `Context::set_submit_hook`.
#[cfg(test)]
pub type SubmitHook = Arc<dyn Fn(&[BarrierResource]) + Send + Sync>;

/// Cumulative GPU timing for completed submissions; backends without
/// per-submission timestamps leave both fields 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContextGpuTiming {
    /// Cumulative non-overlapping GPU execution nanoseconds observed so far.
    pub busy_ns: u64,
    /// Number of completed command buffers folded into this snapshot.
    pub completed_command_buffers: u64,
}

/// Disjoint intervals retained before retiring the oldest.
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

/// Opt-in cap on submissions in flight on one queue.
///
/// Set via `Queue::set_in_flight_budget`. The default (no budget) is
/// unlimited, matching historical behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InFlightBudget {
    /// Maximum submissions not yet retired on the GPU (including
    /// submissions currently being recorded by concurrent callers).
    pub max_submissions: NonZeroU32,
    /// Maximum total host payload bytes in flight: the sum of the
    /// `Arc<[u8]>` payloads carried by in-flight submissions (buffer /
    /// texture writes, dispatch-batch arguments, frame-table staging).
    /// This counts host payload only, not GPU-side allocations.
    /// `None` leaves payload bytes uncapped. A single submission whose
    /// payload alone exceeds the cap is still admitted when nothing
    /// else is in flight, so `submit` can never deadlock on it.
    pub max_bytes: Option<u64>,
}

/// Opt-in cap on retained (deferred-deletion) pressure.
///
/// Set via `Queue::set_retained_budget`. The default (no budget) never waits
/// for reclamation. When set, a blocking `submit` that finds pressure
/// over budget flushes retired deletions, then waits for the oldest
/// pending epoch and flushes again before deriving barriers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetainedBudget {
    /// Maximum estimated retained bytes; `None` leaves bytes uncapped.
    pub max_bytes: Option<u64>,
    /// Maximum pending deferred-deletion entries (context + device);
    /// `None` leaves the count uncapped.
    pub max_count: Option<usize>,
}

/// Snapshot of deferred deletions awaiting GPU retirement, from
/// `Queue::retained_pressure`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetainedPressure<'d> {
    /// Pending entries on this context's deletion queue plus the
    /// device deletion queue.
    pub pending_count: usize,
    /// Estimated bytes those entries retain. Estimated from resource
    /// sizes recorded at destroy time (buffers, textures, acceleration
    /// structures); entries queued without a size (pipelines, samplers,
    /// slot reclamations, staging) count as 0, and texture estimates
    /// ignore tiling/alignment padding.
    pub pending_bytes: u64,
    /// Oldest pending epoch on this context's deletion queue, as a
    /// submission index on this queue; waiting for it and flushing
    /// retires at least that entry. `None` when the context queue is
    /// empty (device-queue entries may still be pending).
    pub oldest: Option<SubmissionIndex<'d>>,
}

/// One tracked in-flight submission; `tv` is `None` while the
/// submission is reserved but not yet issued to the backend.
struct InFlightEntry {
    id: u64,
    tv: Option<TimelineValue>,
    payload_bytes: u64,
}

#[derive(Default)]
struct BudgetState {
    in_flight: Option<InFlightBudget>,
    retained: Option<RetainedBudget>,
    /// FIFO by reservation order. Only tracked while an in-flight
    /// budget is set; submissions issued before it was set are not
    /// counted.
    entries: VecDeque<InFlightEntry>,
    next_entry_id: u64,
}

impl BudgetState {
    /// Drop the retired prefix (`tv <= progress`).
    fn pop_retired(&mut self, progress: TimelineValue) {
        while self
            .entries
            .front()
            .is_some_and(|entry| entry.tv.is_some_and(|tv| tv <= progress))
        {
            self.entries.pop_front();
        }
    }

    fn pending_bytes(&self) -> u64 {
        self.entries.iter().fold(0u64, |total, entry| {
            total.saturating_add(entry.payload_bytes)
        })
    }
}

/// Submission/timeline context; clones share. Each context owns its
/// timeline; [`Runtime`] substrate stays device-scoped.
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
    budgets: Mutex<BudgetState>,
    /// Barrier-derivation state, weakly registered so destruction forgets
    /// the handle in every context.
    usage_tracker: Arc<Mutex<UsageTracker<BarrierResource>>>,
    /// Test hook after derivation commits, before backend submit.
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
        // Before destroy: the backend handle may be reused by a later
        // context, which registers its own frontend id.
        self.device.unregister_frontend_context(self.handle);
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
        let id = NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed);
        device.register_frontend_context(handle, id);
        Ok(Self {
            inner: Arc::new(ContextInner {
                id,
                device,
                handle,
                deletion_flush: Some(deletion_flush),
                gpu_progress,
                gpu_timing,
                reclamation_scope: Some(reclamation_scope),
                submit_session: Some(submit_session),
                high_water_timeline: AtomicU64::new(0),
                budgets: Mutex::new(BudgetState::default()),
                usage_tracker,
                #[cfg(test)]
                submit_hook: Mutex::new(None),
            }),
        })
    }

    #[must_use]
    pub fn runtime(&self) -> &Runtime {
        &self.inner.device
    }

    /// Cumulative non-overlapping GPU timing snapshot.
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

    /// Run the submit hook with no context locks held (it may block).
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

    /// Block until all submissions retire.
    ///
    /// # Errors
    /// Waiting fails or the device is lost before submissions retire.
    pub fn wait_until_idle(&self) -> Result<(), NgpuError> {
        let hw = self.high_water_timeline();
        if hw == 0 {
            return Ok(());
        }
        self.wait_until(hw)
    }

    /// Block until idle or `timeout` ([`NgpuError::SubmitTimeout`]).
    ///
    /// # Errors
    /// Timeout, or waiting fails (e.g. device loss).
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

    /// Drain signals including boundary-crossed (internal servicing).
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

    pub(crate) fn set_in_flight_budget(&self, budget: Option<InFlightBudget>) {
        self.inner.budgets.lock_unpoisoned().in_flight = budget;
    }

    pub(crate) fn set_retained_budget(&self, budget: Option<RetainedBudget>) {
        self.inner.budgets.lock_unpoisoned().retained = budget;
    }

    /// Reserve one in-flight slot for a submission carrying
    /// `payload_bytes` host payload. `Ok(None)` means no budget is set
    /// (untracked); `Ok(Some(id))` must be confirmed with the issued
    /// timeline value or released on failure. `Err(retry_after)` means
    /// the budget is exhausted: waiting for `retry_after` and retrying
    /// may succeed (a concurrent reservation that has not issued yet
    /// can still block the retry, in which case `retry_after` is the
    /// latest issued submission).
    pub(crate) fn reserve_in_flight(
        &self,
        payload_bytes: u64,
    ) -> Result<Option<u64>, SubmissionIndex<'static>> {
        let progress = self.gpu_progress();
        let mut state = self.inner.budgets.lock_unpoisoned();
        let Some(budget) = state.in_flight else {
            return Ok(None);
        };
        state.pop_retired(progress);
        let count_ok = state.entries.len() < budget.max_submissions.get() as usize;
        let bytes_ok = budget.max_bytes.is_none_or(|max| {
            state.entries.is_empty() || state.pending_bytes().saturating_add(payload_bytes) <= max
        });
        if count_ok && bytes_ok {
            let id = state.next_entry_id;
            state.next_entry_id = state.next_entry_id.wrapping_add(1);
            state.entries.push_back(InFlightEntry {
                id,
                tv: None,
                payload_bytes,
            });
            return Ok(Some(id));
        }
        let retry_after = state
            .entries
            .front()
            .and_then(|entry| entry.tv)
            .unwrap_or_else(|| self.high_water_timeline());
        drop(state);
        Err(SubmissionIndex::new(self.inner.id, retry_after))
    }

    pub(crate) fn confirm_in_flight(&self, id: u64, tv: TimelineValue) {
        let mut state = self.inner.budgets.lock_unpoisoned();
        if let Some(entry) = state.entries.iter_mut().find(|entry| entry.id == id) {
            entry.tv = Some(tv);
        }
    }

    pub(crate) fn release_in_flight(&self, id: u64) {
        let mut state = self.inner.budgets.lock_unpoisoned();
        state.entries.retain(|entry| entry.id != id);
    }

    /// Retained-pressure snapshot for this context plus its device.
    #[must_use]
    pub fn retained_pressure<'d>(&self) -> RetainedPressure<'d> {
        let raw = self
            .inner
            .device
            .inner
            .backend
            .retained_pressure(self.inner.handle, self.inner.device.inner.handle);
        RetainedPressure {
            pending_count: raw.pending_count,
            pending_bytes: raw.pending_bytes,
            oldest: raw
                .oldest_epoch
                .map(|epoch| SubmissionIndex::new(self.inner.id, epoch)),
        }
    }

    fn retained_over_budget(&self, pressure: &RetainedPressure<'_>) -> bool {
        let state = self.inner.budgets.lock_unpoisoned();
        state.retained.is_some_and(|budget| {
            budget
                .max_bytes
                .is_some_and(|max| pressure.pending_bytes > max)
                || budget
                    .max_count
                    .is_some_and(|max| pressure.pending_count > max)
        })
    }

    /// Non-blocking retained-budget relief: flush retired deletions
    /// when over budget. Safe under caller locks that must not wait
    /// (surface present); never blocks.
    pub(crate) fn flush_retained_if_over_budget(&self) {
        if self.retained_over_budget(&self.retained_pressure()) {
            self.flush_deferred_deletions();
        }
    }

    /// Blocking retained-budget enforcement for `submit`: when over
    /// budget, flush, then wait for the oldest pending epoch and
    /// flush again. No-op without a retained budget or under it.
    /// Device-queue-only pressure (no context epoch to wait on) is
    /// flushed but not waited on.
    pub(crate) fn enforce_retained_budget(&self) -> Result<(), NgpuError> {
        if !self.retained_over_budget(&self.retained_pressure()) {
            return Ok(());
        }
        self.flush_deferred_deletions();
        let pressure = self.retained_pressure();
        if self.retained_over_budget(&pressure)
            && let Some(oldest) = pressure.oldest
            && oldest.value() > self.gpu_progress()
        {
            self.wait_until(oldest.value())?;
            self.flush_deferred_deletions();
        }
        Ok(())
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
