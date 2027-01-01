use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{Context as _, Result};

use crate::sync::MutexExt;

#[cfg(all(feature = "dx12", target_os = "windows"))]
use super::runtime::advance_submitted_epoch;
use super::runtime::{
    PendingGuard, execute_catching_panic, finish_submitted_epoch, wait_for_submitted_epoch,
    worker_loop,
};
use super::types::{ErrorLatch, PendingSubmit, WorkerMessage};

pub enum ImmediateSubmit {
    Executed(Result<()>),
    Rejected(anyhow::Error),
}

/// Synchronization: counters and the error flag are atomics; the only blocking primitive is
/// the leaf `wait_notify` condvar, entered after the epoch check fails, never held while
/// user code runs. `ErrorLatch::slot` locks only on the error path.
pub struct SubmissionWorker {
    pub(super) submitted_epoch: Arc<AtomicU64>,
    pub(super) pending: Arc<AtomicU64>,
    pub(super) latched_error: Arc<ErrorLatch>,
    pub(super) wait_notify: Arc<(Mutex<()>, Condvar)>,
    pub(super) execution_gate: Arc<Mutex<()>>,
    pub(super) sender: std::sync::mpsc::Sender<WorkerMessage>,
    pub(super) thread: Option<JoinHandle<()>>,
}

impl SubmissionWorker {
    pub fn new() -> Result<Self> {
        // Unbounded: enqueue must never block the producer on a full
        // queue (a blocked producer holding submit-order locks can
        // deadlock against the worker). Backpressure, if any, belongs
        // to timeline waits at the call site, not to this channel.
        let (sender, receiver) = std::sync::mpsc::channel();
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

    /// A submit run on the calling thread while idle keeps FIFO order with all enqueued before it.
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

    /// Enqueue without consuming a latched error. Retire jobs that signal a
    /// burned timeline value must still run, in FIFO order, after an earlier
    /// failure; the original error stays latched for its caller.
    #[cfg(feature = "vulkan")]
    pub fn enqueue_retire(&self, tv: u64, work: Box<dyn PendingSubmit>) -> Result<()> {
        self.pending.fetch_add(1, Ordering::Relaxed);
        self.sender
            .send(WorkerMessage::Submit { tv, work })
            .map_err(|e| {
                self.pending.fetch_sub(1, Ordering::Relaxed);
                anyhow::anyhow!("submission worker channel closed: {e}")
            })
    }

    #[cfg_attr(
        not(any(
            test,
            feature = "mock",
            feature = "vulkan",
            all(feature = "dx12", target_os = "windows"),
            all(feature = "metal", any(target_os = "macos", target_os = "ios"))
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

    /// Run one submit on the calling thread. The mock uses this for compute/transfer so tests
    /// spawn no blocking worker waits; present-at-submit still enqueues for real-backend ordering.
    #[cfg_attr(not(any(test, feature = "mock")), allow(dead_code))]
    pub fn execute_immediately(&self, tv: u64, work: Box<dyn PendingSubmit>) -> Result<()> {
        match self.execute_immediately_checked(tv, work) {
            ImmediateSubmit::Executed(result) => result,
            ImmediateSubmit::Rejected(error) => Err(error),
        }
    }

    /// Like [`Self::execute_immediately`], but distinguishes a job that ran
    /// (and whose failure the job itself retired) from one rejected before
    /// running, whose timeline value the caller must retire.
    pub fn execute_immediately_checked(
        &self,
        tv: u64,
        work: Box<dyn PendingSubmit>,
    ) -> ImmediateSubmit {
        if let Err(error) = self.check_error() {
            return ImmediateSubmit::Rejected(error);
        }
        if self
            .pending
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return match self.enqueue(tv, work) {
                Ok(()) => ImmediateSubmit::Executed(self.wait_submitted(tv)),
                Err(error) => ImmediateSubmit::Rejected(error),
            };
        }
        let pending = PendingGuard(&self.pending);
        let _gate = self.execution_gate.lock_unpoisoned();
        match execute_catching_panic(work) {
            Ok(()) => {
                finish_submitted_epoch(&self.submitted_epoch, &self.wait_notify, pending, tv);
                ImmediateSubmit::Executed(Ok(()))
            }
            Err(e) => {
                self.latched_error.store(tv, e, true);
                finish_submitted_epoch(&self.submitted_epoch, &self.wait_notify, pending, tv);
                ImmediateSubmit::Executed(self.check_error())
            }
        }
    }

    /// Advance the epoch for synchronous caller-thread GPU work so waits match [`crate::backend::submission_worker::submission_horizon`].
    /// Every allocated timeline value must reach the epoch (worker job or
    /// this), or a later flush waiting on the horizon hangs on the gap.
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    pub fn advance_synchronous_epoch(&self, tv: u64) {
        if tv != 0 {
            advance_submitted_epoch(&self.submitted_epoch, &self.wait_notify, tv);
        }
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

    pub fn wait_submitted_if_scheduled(&self, tv: u64, scheduled_horizon: u64) -> Result<()> {
        if tv == 0 || tv > scheduled_horizon {
            return Ok(());
        }
        self.wait_submitted(tv)
    }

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
        let _ = self.sender.send(WorkerMessage::Shutdown);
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
