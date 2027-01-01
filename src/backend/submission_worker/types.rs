use crate::sync::MutexExt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::Result;

use super::worker::SubmissionWorker;

pub trait PendingSubmit: Send {
    fn execute(self: Box<Self>) -> Result<()>;
}

pub(super) enum WorkerMessage {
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
    Submit {
        tv: u64,
        work: Box<dyn PendingSubmit>,
    },
    Flush {
        done: std::sync::mpsc::Sender<Result<()>>,
    },
    Shutdown,
}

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

    /// Like [`Self::wait`], but `Ok(false)` at `deadline`; a latched failure is still an error, not a timeout.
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

/// First worker error, consumed by exactly one caller via [`Self::take`]. A separate record
/// is kept for epoch waiters so consuming the latch cannot make them see success. The
/// error-free path is one atomic load; locks only on store/consume/observe. Both locks are
/// leaves: no other lock is taken while either is held.
#[derive(Default)]
pub(super) struct ErrorLatch {
    set: AtomicBool,
    slot: Mutex<Option<anyhow::Error>>,
    failure: Mutex<Option<Failure>>,
}

pub(super) struct Failure {
    tv: u64,
    message: Arc<str>,
}

impl ErrorLatch {
    pub(super) fn is_set(&self) -> bool {
        self.set.load(Ordering::Acquire)
    }

    /// The flag is written while `slot` is locked, before the slot changes.
    pub(super) fn store(&self, tv: u64, error: anyhow::Error, replace: bool) {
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

    pub(super) fn failure_for(&self, tv: u64) -> Option<anyhow::Error> {
        let failure = self.failure.lock_unpoisoned();
        failure
            .as_ref()
            .filter(|failure| failure.tv <= tv)
            .map(|failure| anyhow::anyhow!("{}", failure.message))
    }

    /// Flag cleared while `slot` is locked, so a concurrent `store` is never left flagless.
    pub(super) fn take(&self) -> Option<anyhow::Error> {
        if !self.is_set() {
            return None;
        }
        let mut slot = self.slot.lock_unpoisoned();
        self.set.store(false, Ordering::Release);
        slot.take()
    }
}
