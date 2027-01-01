use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use anyhow::Result;

use crate::sync::MutexExt;

use super::runtime::allocate_timeline_value;
use super::types::PendingSubmit;
use super::worker::SubmissionWorker;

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
    Arc::new(SubmissionWorker::new().expect("spawn worker"))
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

#[test]
fn enqueue_never_blocks_on_a_full_queue() {
    // The channel is unbounded: with the worker parked inside the
    // first job, far more than the old 128-slot capacity must still
    // enqueue without the producer blocking.
    let worker = worker();
    let release = Arc::new(AtomicBool::new(false));
    let hold = Arc::clone(&release);
    worker
        .enqueue(
            1,
            job(move || {
                while !hold.load(Ordering::Acquire) {
                    thread::yield_now();
                }
                Ok(())
            }),
        )
        .expect("enqueue blocking job");
    let executed = Arc::new(AtomicUsize::new(0));
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let producer = {
        let worker = Arc::clone(&worker);
        let executed = Arc::clone(&executed);
        thread::spawn(move || {
            for tv in 2..=1025 {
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
            let _ = done_tx.send(());
        })
    };
    let enqueued = done_rx.recv_timeout(Duration::from_secs(10));
    release.store(true, Ordering::Release);
    enqueued.expect("producer blocked on a full submission queue");
    producer.join().expect("producer panicked");
    worker.flush().expect("flush");
    assert_eq!(executed.load(Ordering::Relaxed), 1024);
}
