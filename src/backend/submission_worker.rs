//! Per-device FIFO submission worker.

use crate::sync::MutexExt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{Context as _, Result};

pub trait PendingSubmit: Send {
    fn execute(self: Box<Self>) -> Result<()>;
}

enum WorkerMessage {
    /// Used by present-at-submit (graphics) and by real GPU backends (Vulkan/DX12/Metal).
    #[cfg_attr(
        not(any(
            feature = "graphics",
            feature = "vulkan",
            feature = "dx12",
            feature = "metal",
        )),
        allow(dead_code)
    )]
    Submit {
        tv: u64,
        work: Box<dyn PendingSubmit>,
    },
    Flush {
        done: std::sync::mpsc::Sender<Result<()>>,
    },
    Shutdown,
}

pub const SUBMISSION_QUEUE_CAPACITY: usize = 128;

/// Wait for a pre-scheduled submission epoch without holding the backend mutex.
pub struct SubmissionEpochWait {
    worker: std::sync::Arc<SubmissionWorker>,
    tv: u64,
    horizon: u64,
}

impl SubmissionEpochWait {
    pub const fn new(worker: std::sync::Arc<SubmissionWorker>, tv: u64, horizon: u64) -> Self {
        Self {
            worker,
            tv,
            horizon,
        }
    }

    pub fn wait(self) -> Result<()> {
        self.worker
            .wait_submitted_if_scheduled(self.tv, self.horizon)?;
        self.worker.check_error()
    }

    /// Like [`Self::wait`], but returns `Ok(false)` when `deadline` passes
    /// before the epoch is submitted. A latched submission failure is still
    /// returned as an error rather than reported as a timeout.
    pub fn wait_timeout(self, deadline: Instant) -> Result<bool> {
        if !self
            .worker
            .wait_submitted_if_scheduled_timeout(self.tv, self.horizon, deadline)?
        {
            return Ok(false);
        }
        self.worker.check_error()?;
        Ok(true)
    }
}

/// First worker error, consumed by exactly one caller through [`Self::take`].
///
/// A separate failure record is retained for epoch waiters: consuming the
/// latched error must not leave other waiters on the failing timeline value
/// believing that the submission succeeded. The error-free hot path
/// ([`Self::is_set`], [`Self::take`]) is one atomic load; locks are taken only
/// when an error is stored, consumed, or observed by a waiter.
///
/// Lock order: both locks are leaves. No other lock is taken while either is held.
#[derive(Default)]
struct ErrorLatch {
    set: AtomicBool,
    slot: Mutex<Option<anyhow::Error>>,
    failure: Mutex<Option<Failure>>,
}

struct Failure {
    tv: u64,
    message: Arc<str>,
}

impl ErrorLatch {
    fn is_set(&self) -> bool {
        self.set.load(Ordering::Acquire)
    }

    /// Store `error`, replacing any earlier one only when `replace`.
    ///
    /// The flag is written while `slot` is locked, before the slot changes.
    fn store(&self, tv: u64, error: anyhow::Error, replace: bool) {
        let message: Arc<str> = format!("{error:#}").into();
        let mut slot = self.slot.lock_unpoisoned();
        if slot.is_some() && !replace {
            return;
        }
        {
            let mut failure = self.failure.lock_unpoisoned();
            if failure.is_none() || replace {
                *failure = Some(Failure { tv, message });
            }
        }
        self.set.store(true, Ordering::Release);
        *slot = Some(error);
    }

    /// Error observed by a waiter for `tv`, without consuming the latch.
    fn failure_for(&self, tv: u64) -> Option<anyhow::Error> {
        let failure = self.failure.lock_unpoisoned();
        failure
            .as_ref()
            .filter(|failure| failure.tv <= tv)
            .map(|failure| anyhow::anyhow!("{}", failure.message))
    }

    /// Consume the stored error. The flag is cleared while `slot` is locked, so a
    /// concurrent `store` is never left with a cleared flag.
    fn take(&self) -> Option<anyhow::Error> {
        if !self.is_set() {
            return None;
        }
        let mut slot = self.slot.lock_unpoisoned();
        self.set.store(false, Ordering::Release);
        slot.take()
    }
}

/// Per-device FIFO worker.
///
/// Synchronization: submit counters and the error flag are atomics. The only blocking
/// primitive is `wait_notify` (a leaf `Condvar` pair), entered after the epoch check
/// fails, and never held while user code runs. `ErrorLatch::slot` is locked only on
/// the error path.
pub struct SubmissionWorker {
    submitted_epoch: Arc<AtomicU64>,
    /// Submits enqueued and not yet executed.
    pending: Arc<AtomicU64>,
    latched_error: Arc<ErrorLatch>,
    wait_notify: Arc<(Mutex<()>, Condvar)>,
    execution_gate: Arc<Mutex<()>>,
    sender: std::sync::mpsc::SyncSender<WorkerMessage>,
    thread: Option<JoinHandle<()>>,
}

impl SubmissionWorker {
    /// # Errors
    /// Fails when the OS refuses to spawn the worker thread.
    pub fn new(capacity: usize) -> Result<Self> {
        let (sender, receiver) = std::sync::mpsc::sync_channel(capacity.max(1));
        let submitted_epoch = Arc::new(AtomicU64::new(0));
        let pending = Arc::new(AtomicU64::new(0));
        let latched_error = Arc::new(ErrorLatch::default());
        let wait_notify = Arc::new((Mutex::new(()), Condvar::new()));
        let epoch_worker = Arc::clone(&submitted_epoch);
        let pending_worker = Arc::clone(&pending);
        let err_worker = Arc::clone(&latched_error);
        let notify_worker = Arc::clone(&wait_notify);
        let execution_gate = Arc::new(Mutex::new(()));
        let gate_worker = Arc::clone(&execution_gate);
        let thread = thread::Builder::new()
            .name("ngpu-submit".into())
            .spawn(move || {
                worker_loop(
                    &receiver,
                    &epoch_worker,
                    &pending_worker,
                    &err_worker,
                    &notify_worker,
                    &gate_worker,
                );
            })
            .context("spawn ngpu submission worker")?;
        Ok(Self {
            submitted_epoch,
            pending,
            latched_error,
            wait_notify,
            execution_gate,
            sender,
            thread: Some(thread),
        })
    }

    /// Whether every submit enqueued so far has executed. A submit run on the calling
    /// thread while this holds keeps FIFO order with everything enqueued before it.
    pub fn is_idle(&self) -> bool {
        self.pending.load(Ordering::Acquire) == 0
    }

    #[expect(dead_code)]
    pub const fn submitted_epoch(&self) -> &Arc<AtomicU64> {
        &self.submitted_epoch
    }

    pub fn check_error(&self) -> Result<()> {
        self.latched_error.take().map_or(Ok(()), Err)
    }

    /// Enqueue work on the FIFO worker thread.
    ///
    /// Dead only in mock-only builds (`--no-default-features`); real backends and
    /// graphics present-at-submit always use this path.
    #[cfg_attr(
        not(any(
            feature = "graphics",
            feature = "vulkan",
            feature = "dx12",
            feature = "metal",
        )),
        allow(dead_code)
    )]
    pub fn enqueue(&self, tv: u64, work: Box<dyn PendingSubmit>) -> Result<()> {
        self.check_error()?;
        self.pending.fetch_add(1, Ordering::Relaxed);
        self.sender
            .send(WorkerMessage::Submit { tv, work })
            .map_err(|e| {
                self.pending.fetch_sub(1, Ordering::Relaxed);
                anyhow::anyhow!("submission worker channel closed: {e}")
            })
    }

    /// Run one submit job on the calling thread and advance the submitted epoch.
    ///
    /// Used by the mock backend for compute/transfer submits so unit tests do not spawn
    /// blocking worker waits (and backend mutex holds) under parallel `cargo test`.
    /// FIFO present-at-submit still uses [`Self::enqueue`] so ordering matches real backends.
    pub fn execute_immediately(&self, tv: u64, work: Box<dyn PendingSubmit>) -> Result<()> {
        self.check_error()?;
        // Claim the idle state atomically. If another submit is already
        // pending, enqueue behind it instead of racing it; the execution gate
        // also prevents work enqueued after this claim from overtaking us.
        if self
            .pending
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.enqueue(tv, work)?;
            return self.wait_submitted(tv);
        }
        let _pending = PendingGuard(&self.pending);
        let _gate = self.execution_gate.lock_unpoisoned();
        match execute_catching_panic(work) {
            Ok(()) => {
                advance_submitted_epoch(&self.submitted_epoch, &self.wait_notify, tv);
                Ok(())
            }
            Err(e) => {
                // Latch before advancing: a waiter released by the epoch must
                // already be able to observe this error.
                self.latched_error.store(tv, e, true);
                advance_submitted_epoch(&self.submitted_epoch, &self.wait_notify, tv);
                self.check_error()
            }
        }
    }

    /// Advance the worker epoch for GPU work executed synchronously on the caller thread
    /// (e.g. DX12 device DIRECT-queue render submits) so [`Self::wait_submitted`] matches
    /// [`submission_horizon`](submission_horizon).
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    pub fn record_synchronous_submit(&self, tv: u64) -> Result<()> {
        self.check_error()?;
        if tv == 0 {
            return Ok(());
        }
        advance_submitted_epoch(&self.submitted_epoch, &self.wait_notify, tv);
        Ok(())
    }

    pub fn wait_submitted(&self, tv: u64) -> Result<()> {
        if tv == 0 {
            return self.check_error();
        }
        wait_for_submitted_epoch(
            &self.submitted_epoch,
            &self.wait_notify,
            &self.latched_error,
            tv,
            None,
        )?;
        Ok(())
    }

    /// Like [`wait_submitted`](Self::wait_submitted), but no-ops when `tv` was never scheduled.
    pub fn wait_submitted_if_scheduled(&self, tv: u64, scheduled_horizon: u64) -> Result<()> {
        if tv == 0 || tv > scheduled_horizon {
            return Ok(());
        }
        self.wait_submitted(tv)
    }

    /// Like [`wait_submitted_if_scheduled`](Self::wait_submitted_if_scheduled),
    /// but returns `Ok(false)` when `deadline` passes first.
    pub fn wait_submitted_if_scheduled_timeout(
        &self,
        tv: u64,
        scheduled_horizon: u64,
        deadline: Instant,
    ) -> Result<bool> {
        if tv == 0 || tv > scheduled_horizon {
            return Ok(true);
        }
        wait_for_submitted_epoch(
            &self.submitted_epoch,
            &self.wait_notify,
            &self.latched_error,
            tv,
            Some(deadline),
        )
    }

    pub fn flush(&self) -> Result<()> {
        if self.is_idle() {
            return self.check_error();
        }
        let (tx, rx) = std::sync::mpsc::channel();
        self.sender
            .send(WorkerMessage::Flush { done: tx })
            .map_err(|e| anyhow::anyhow!("submission worker channel closed: {e}"))?;
        rx.recv()
            .map_err(|e| anyhow::anyhow!("submission worker flush response lost: {e}"))??;
        self.check_error()
    }

    fn shutdown(&mut self) {
        let _ = self.flush();
        if self.sender.try_send(WorkerMessage::Shutdown).is_err() {
            let _ = self.sender.send(WorkerMessage::Shutdown);
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for SubmissionWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct PendingGuard<'a>(&'a AtomicU64);

impl Drop for PendingGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

fn execute_catching_panic(work: Box<dyn PendingSubmit>) -> Result<()> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work.execute())) {
        Ok(result) => result,
        Err(payload) => {
            let message = if let Some(message) = payload.downcast_ref::<&str>() {
                (*message).to_owned()
            } else if let Some(message) = payload.downcast_ref::<String>() {
                message.clone()
            } else {
                "unknown panic payload".to_owned()
            };
            Err(anyhow::anyhow!("submission job panicked: {message}"))
        }
    }
}

fn advance_submitted_epoch(
    submitted_epoch: &AtomicU64,
    wait_notify: &Arc<(Mutex<()>, Condvar)>,
    tv: u64,
) {
    submitted_epoch.fetch_max(tv, Ordering::Release);
    notify_waiters(wait_notify);
}

fn notify_waiters(wait_notify: &Arc<(Mutex<()>, Condvar)>) {
    let guard = wait_notify.0.lock_unpoisoned();
    wait_notify.1.notify_all();
    drop(guard);
}

fn wait_for_submitted_epoch(
    submitted_epoch: &AtomicU64,
    wait_notify: &Arc<(Mutex<()>, Condvar)>,
    latched_error: &ErrorLatch,
    tv: u64,
    deadline: Option<Instant>,
) -> Result<bool> {
    'wait: while submitted_epoch.load(Ordering::Acquire) < tv {
        if let Some(err) = latched_error.failure_for(tv) {
            return Err(err);
        }
        if let Some(d) = deadline
            && Instant::now() >= d
        {
            return Ok(false);
        }
        let mut guard = wait_notify.0.lock_unpoisoned();
        while submitted_epoch.load(Ordering::Acquire) < tv {
            if latched_error.is_set() {
                drop(guard);
                if let Some(err) = latched_error.failure_for(tv) {
                    return Err(err);
                }
                continue 'wait;
            }
            if let Some(d) = deadline
                && Instant::now() >= d
            {
                drop(guard);
                return Ok(false);
            }
            match deadline {
                None => {
                    guard = wait_notify
                        .1
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                Some(d) => {
                    let remaining = d.saturating_duration_since(Instant::now());
                    let (g, timeout) = wait_notify
                        .1
                        .wait_timeout(guard, remaining)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard = g;
                    if timeout.timed_out()
                        && submitted_epoch.load(Ordering::Acquire) < tv
                        && Instant::now() >= d
                    {
                        drop(guard);
                        return Ok(false);
                    }
                }
            }
        }
        drop(guard);
    }
    // The epoch is reached, but a job at or before tv may have failed. The
    // retained failure record lets every waiter observe that failure even if
    // another caller already consumed the latched error.
    if let Some(err) = latched_error.failure_for(tv) {
        return Err(err);
    }
    Ok(true)
}

fn worker_loop(
    receiver: &std::sync::mpsc::Receiver<WorkerMessage>,
    submitted_epoch: &Arc<AtomicU64>,
    pending: &Arc<AtomicU64>,
    latched_error: &ErrorLatch,
    wait_notify: &Arc<(Mutex<()>, Condvar)>,
    execution_gate: &Mutex<()>,
) {
    #[cfg(feature = "tracy")]
    crate::_tracy_client::set_thread_name!("ngpu-submit");

    loop {
        let msg = {
            let _wait = crate::tracy_zone!("ngpu.submit_worker.wait");
            match receiver.recv() {
                Ok(msg) => msg,
                Err(_) => break,
            }
        };
        match msg {
            WorkerMessage::Submit { tv, work } => {
                let _exec = crate::tracy_zone!("ngpu.submit_worker.execute");
                let _pending = PendingGuard(pending);
                let _gate = execution_gate.lock_unpoisoned();
                match execute_catching_panic(work) {
                    Ok(()) => {
                        advance_submitted_epoch(submitted_epoch, wait_notify, tv);
                    }
                    Err(e) => {
                        // Latch before advancing (see execute_immediately):
                        // otherwise a waiter on exactly this tv can observe the
                        // epoch, miss the not-yet-stored error, and return Ok.
                        let error = e;
                        if tracing::enabled!(target: "ngpu::submit", tracing::Level::WARN)
                            && !latched_error.is_set()
                        {
                            tracing::warn!(
                                target: "ngpu::submit",
                                timeline = tv,
                                error = %format_args!("{:#}", error),
                                "submit worker job failed"
                            );
                        }
                        latched_error.store(tv, error, false);
                        advance_submitted_epoch(submitted_epoch, wait_notify, tv);
                    }
                }
            }
            WorkerMessage::Flush { done } => {
                let _flush = crate::tracy_zone!("ngpu.submit_worker.flush");
                // Wait for an immediate submit claimed before this flush.
                let _gate = execution_gate.lock_unpoisoned();
                let res = latched_error.take().map_or(Ok(()), Err);
                let _ = done.send(res);
            }
            WorkerMessage::Shutdown => break,
        }
    }
}

pub fn allocate_timeline_value(timeline_next: &AtomicU64) -> u64 {
    timeline_next.fetch_add(1, Ordering::AcqRel)
}

/// Highest timeline value pre-allocated on this device (may still be in the worker queue).
#[cfg(any(feature = "vulkan", feature = "dx12"))]
pub fn submission_horizon(timeline_next: &AtomicU64) -> u64 {
    timeline_next.load(Ordering::Acquire).saturating_sub(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    const THREADS: usize = 8;
    const JOBS_PER_THREAD: usize = 200;

    struct Job(Box<dyn FnOnce() -> Result<()> + Send>);

    impl PendingSubmit for Job {
        fn execute(self: Box<Self>) -> Result<()> {
            (self.0)()
        }
    }

    fn job(f: impl FnOnce() -> Result<()> + Send + 'static) -> Box<dyn PendingSubmit> {
        Box::new(Job(Box::new(f)))
    }

    fn worker() -> Arc<SubmissionWorker> {
        Arc::new(SubmissionWorker::new(8).expect("spawn worker"))
    }

    #[test]
    fn concurrent_enqueue_runs_every_job_and_reaches_the_highest_epoch() {
        let worker = worker();
        let timeline = Arc::new(AtomicU64::new(1));
        let executed = Arc::new(AtomicUsize::new(0));
        thread::scope(|scope| {
            for _ in 0..THREADS {
                scope.spawn(|| {
                    for _ in 0..JOBS_PER_THREAD {
                        let tv = allocate_timeline_value(&timeline);
                        let executed = Arc::clone(&executed);
                        worker
                            .enqueue(
                                tv,
                                job(move || {
                                    executed.fetch_add(1, Ordering::Relaxed);
                                    Ok(())
                                }),
                            )
                            .expect("enqueue");
                    }
                });
            }
        });
        worker.flush().expect("flush");
        assert_eq!(executed.load(Ordering::Relaxed), THREADS * JOBS_PER_THREAD);
        assert!(worker.is_idle());
        let highest = timeline.load(Ordering::Acquire) - 1;
        worker.wait_submitted(highest).expect("highest epoch");
    }

    #[test]
    fn jobs_execute_in_enqueue_order_from_one_producer() {
        let worker = worker();
        let seen = Arc::new(Mutex::new(Vec::new()));
        for tv in 1..=JOBS_PER_THREAD as u64 {
            let seen = Arc::clone(&seen);
            worker
                .enqueue(
                    tv,
                    job(move || {
                        seen.lock_unpoisoned().push(tv);
                        Ok(())
                    }),
                )
                .expect("enqueue");
        }
        worker.flush().expect("flush");
        let seen = seen.lock_unpoisoned();
        assert!(seen.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(seen.len(), JOBS_PER_THREAD);
    }

    #[test]
    fn waiters_on_many_threads_wake_when_the_epoch_is_reached() {
        let worker = worker();
        let woken = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new(AtomicBool::new(false));
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let worker = Arc::clone(&worker);
                let woken = Arc::clone(&woken);
                thread::spawn(move || {
                    worker.wait_submitted(1).expect("wait");
                    woken.fetch_add(1, Ordering::SeqCst);
                })
            })
            .collect();
        thread::sleep(Duration::from_millis(20));
        assert_eq!(woken.load(Ordering::SeqCst), 0);
        let release = Arc::clone(&gate);
        worker
            .enqueue(
                1,
                job(move || {
                    release.store(true, Ordering::SeqCst);
                    Ok(())
                }),
            )
            .expect("enqueue");
        for handle in handles {
            handle.join().expect("waiter panicked");
        }
        assert!(gate.load(Ordering::SeqCst));
        assert_eq!(woken.load(Ordering::SeqCst), THREADS);
    }

    #[test]
    fn a_latched_error_is_delivered_to_exactly_one_caller() {
        let worker = worker();
        worker
            .enqueue(1, job(|| Err(anyhow::anyhow!("boom"))))
            .expect("enqueue");
        while !worker.latched_error.is_set() {
            thread::yield_now();
        }
        let delivered = AtomicUsize::new(0);
        thread::scope(|scope| {
            for _ in 0..THREADS {
                scope.spawn(|| {
                    if worker.check_error().is_err() {
                        delivered.fetch_add(1, Ordering::SeqCst);
                    }
                });
            }
        });
        assert_eq!(delivered.load(Ordering::SeqCst), 1);
        worker.check_error().expect("error already consumed");
    }

    #[test]
    fn only_the_first_error_is_latched() {
        let worker = worker();
        let gate = Arc::new(AtomicBool::new(false));
        let hold = Arc::clone(&gate);
        worker
            .enqueue(
                1,
                job(move || {
                    while !hold.load(Ordering::Acquire) {
                        thread::yield_now();
                    }
                    Err(anyhow::anyhow!("first"))
                }),
            )
            .expect("enqueue");
        worker
            .enqueue(2, job(|| Err(anyhow::anyhow!("second"))))
            .expect("enqueue");
        gate.store(true, Ordering::Release);
        while !worker.is_idle() {
            thread::yield_now();
        }
        let error = worker.check_error().expect_err("latched error");
        assert_eq!(error.to_string(), "first");
        worker.check_error().expect("second error was dropped");
    }

    #[test]
    fn a_failing_job_wakes_a_waiter_with_the_error() {
        let worker = worker();
        let waiter = {
            let worker = Arc::clone(&worker);
            thread::spawn(move || worker.wait_submitted(u64::MAX))
        };
        thread::sleep(Duration::from_millis(20));
        worker
            .enqueue(1, job(|| Err(anyhow::anyhow!("device lost"))))
            .expect("enqueue");
        let error = waiter
            .join()
            .expect("waiter panicked")
            .expect_err("waiter receives the latched error");
        assert_eq!(error.to_string(), "device lost");
    }

    #[test]
    fn a_waiter_on_the_failing_epoch_itself_receives_the_error() {
        // Regression: the error used to be latched after the epoch advanced,
        // so a waiter on exactly the failing tv could return Ok.
        for _ in 0..50 {
            let worker = worker();
            let waiter = {
                let worker = Arc::clone(&worker);
                thread::spawn(move || worker.wait_submitted(1))
            };
            thread::sleep(Duration::from_millis(2));
            worker
                .enqueue(1, job(|| Err(anyhow::anyhow!("boom"))))
                .expect("enqueue");
            let error = waiter
                .join()
                .expect("waiter panicked")
                .expect_err("waiter on the failing epoch receives the error");
            assert_eq!(error.to_string(), "boom");
        }
    }

    #[test]
    fn a_panicking_job_is_latched_and_wakes_waiters() {
        let worker = worker();
        let waiter = {
            let worker = Arc::clone(&worker);
            thread::spawn(move || worker.wait_submitted(1))
        };
        worker
            .enqueue(1, job(|| panic!("kaboom")))
            .expect("enqueue");
        let error = waiter
            .join()
            .expect("waiter panicked")
            .expect_err("panic becomes a submission error");
        assert!(error.to_string().contains("kaboom"), "{error}");
        assert!(worker.is_idle());
    }

    #[test]
    fn every_waiter_observes_the_failure_even_after_the_latch_is_consumed() {
        let worker = worker();
        worker
            .enqueue(1, job(|| Err(anyhow::anyhow!("boom"))))
            .expect("enqueue");
        while !worker.is_idle() {
            thread::yield_now();
        }
        worker.check_error().expect_err("consume latched error");
        for _ in 0..THREADS {
            let error = worker
                .wait_submitted(1)
                .expect_err("waiter still observes failure");
            assert_eq!(error.to_string(), "boom");
        }
    }

    #[test]
    fn flush_drains_jobs_after_an_error() {
        let worker = worker();
        let executed = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(AtomicBool::new(false));
        let hold = Arc::clone(&release);
        worker
            .enqueue(
                1,
                job(move || {
                    while !hold.load(Ordering::Acquire) {
                        thread::yield_now();
                    }
                    Err(anyhow::anyhow!("boom"))
                }),
            )
            .expect("enqueue");
        for tv in 2..=7 {
            let executed = Arc::clone(&executed);
            worker
                .enqueue(
                    tv,
                    job(move || {
                        executed.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    }),
                )
                .expect("enqueue");
        }
        release.store(true, Ordering::Release);
        let error = worker.flush().expect_err("flush reports latched error");
        assert_eq!(error.to_string(), "boom");
        assert_eq!(executed.load(Ordering::SeqCst), 6);
        assert!(worker.is_idle());
    }

    #[test]
    fn immediate_submit_is_pending_and_cannot_be_overtaken() {
        let worker = worker();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let started = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let immediate = {
            let worker = Arc::clone(&worker);
            let seen = Arc::clone(&seen);
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            thread::spawn(move || {
                worker.execute_immediately(
                    1,
                    job(move || {
                        started.store(true, Ordering::Release);
                        while !release.load(Ordering::Acquire) {
                            thread::yield_now();
                        }
                        seen.lock_unpoisoned().push(1);
                        Ok(())
                    }),
                )
            })
        };
        while !started.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(!worker.is_idle());
        let seen2 = Arc::clone(&seen);
        worker
            .enqueue(
                2,
                job(move || {
                    seen2.lock_unpoisoned().push(2);
                    Ok(())
                }),
            )
            .expect("enqueue");
        thread::sleep(Duration::from_millis(20));
        assert!(seen.lock_unpoisoned().is_empty());
        release.store(true, Ordering::Release);
        immediate
            .join()
            .expect("immediate panicked")
            .expect("immediate submit");
        worker.flush().expect("flush");
        assert_eq!(*seen.lock_unpoisoned(), vec![1, 2]);
    }

    #[test]
    fn dropping_the_worker_drains_queued_jobs() {
        let executed = Arc::new(AtomicUsize::new(0));
        {
            let worker = worker();
            for tv in 1..=JOBS_PER_THREAD as u64 {
                let executed = Arc::clone(&executed);
                worker
                    .enqueue(
                        tv,
                        job(move || {
                            executed.fetch_add(1, Ordering::Relaxed);
                            Ok(())
                        }),
                    )
                    .expect("enqueue");
            }
        }
        assert_eq!(executed.load(Ordering::Relaxed), JOBS_PER_THREAD);
    }
}
