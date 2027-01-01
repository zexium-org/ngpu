use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use anyhow::Result;

use crate::sync::MutexExt;

use super::types::{ErrorLatch, PendingSubmit, WorkerMessage};

pub(super) struct PendingGuard<'a>(pub(super) &'a AtomicU64);

impl Drop for PendingGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

pub(super) fn execute_catching_panic(work: Box<dyn PendingSubmit>) -> Result<()> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work.execute())) {
        Ok(result) => result,
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|message| (*message).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic payload".to_owned());
            Err(anyhow::anyhow!("submission job panicked: {message}"))
        }
    }
}

#[cfg_attr(
    not(all(feature = "dx12", target_os = "windows")),
    expect(
        dead_code,
        reason = "only synchronous DX12 submits advance without a pending guard"
    )
)]
pub(super) fn advance_submitted_epoch(
    submitted_epoch: &AtomicU64,
    wait_notify: &Arc<(Mutex<()>, Condvar)>,
    tv: u64,
) {
    submitted_epoch.fetch_max(tv, Ordering::Release);
    notify_waiters(wait_notify);
}

/// Advance epoch and drop the pending guard before waking, so woken waiters observe `is_idle()`.
pub(super) fn finish_submitted_epoch(
    submitted_epoch: &AtomicU64,
    wait_notify: &Arc<(Mutex<()>, Condvar)>,
    pending: PendingGuard<'_>,
    tv: u64,
) {
    submitted_epoch.fetch_max(tv, Ordering::Release);
    drop(pending);
    notify_waiters(wait_notify);
}

pub(super) fn notify_waiters(wait_notify: &Arc<(Mutex<()>, Condvar)>) {
    let guard = wait_notify.0.lock_unpoisoned();
    wait_notify.1.notify_all();
    drop(guard);
}

pub(super) fn wait_for_submitted_epoch(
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
    if let Some(err) = latched_error.failure_for(tv) {
        return Err(err);
    }
    Ok(true)
}

pub(super) fn worker_loop(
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
                let pending = PendingGuard(pending);
                let _gate = execution_gate.lock_unpoisoned();
                match execute_catching_panic(work) {
                    Ok(()) => {
                        finish_submitted_epoch(submitted_epoch, wait_notify, pending, tv);
                    }
                    Err(e) => {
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
                        finish_submitted_epoch(submitted_epoch, wait_notify, pending, tv);
                    }
                }
            }
            WorkerMessage::Flush { done } => {
                let _flush = crate::tracy_zone!("ngpu.submit_worker.flush");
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

#[cfg(any(feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
pub fn submission_horizon(timeline_next: &AtomicU64) -> u64 {
    timeline_next.load(Ordering::Acquire).saturating_sub(1)
}
