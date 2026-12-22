//! Lock acquisition that recovers from poisoning, plus the `Arc<RwLock<T>>`
//! shared-state handle backends clone into per-context submit sessions.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// [`Mutex`] locking that discards the poison flag.
pub trait MutexExt<T: ?Sized> {
    /// Locks the mutex; a poisoned lock yields its guard unchanged.
    fn lock_unpoisoned(&self) -> MutexGuard<'_, T>;
}

impl<T: ?Sized> MutexExt<T> for Mutex<T> {
    fn lock_unpoisoned(&self) -> MutexGuard<'_, T> {
        self.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// [`RwLock`] locking that discards the poison flag.
pub trait RwLockExt<T: ?Sized> {
    /// Acquires shared access; a poisoned lock yields its guard unchanged.
    fn read_unpoisoned(&self) -> RwLockReadGuard<'_, T>;
    /// Acquires exclusive access; a poisoned lock yields its guard unchanged.
    #[cfg_attr(
        not(feature = "graphics"),
        expect(
            dead_code,
            reason = "only surface lease invalidation takes the write lock"
        )
    )]
    fn write_unpoisoned(&self) -> RwLockWriteGuard<'_, T>;
}

impl<T: ?Sized> RwLockExt<T> for RwLock<T> {
    fn read_unpoisoned(&self) -> RwLockReadGuard<'_, T> {
        self.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write_unpoisoned(&self) -> RwLockWriteGuard<'_, T> {
        self.write().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Backend tables shared between a backend and its submit sessions.
///
/// Cloning is an `Arc` bump. Recording/submit paths take [`Self::read`] and
/// may hold the guard across a whole recording: any number of readers encode
/// in parallel, while a [`Self::write`] (resource create/destroy and other
/// table mutation) waits for every in-flight recording to finish, exactly
/// the exclusion the global backend mutex used to provide between recording
/// and mutation. Readers must therefore never call back into a path that
/// takes the write guard (the lock is not re-entrant), and writers must not
/// take a read guard while holding the write guard.
///
/// Poisoning is recovered from, matching [`MutexExt`]/[`RwLockExt`]: a panic
/// in one recording must not wedge every later submit.
#[cfg_attr(
    not(any(
        test,
        feature = "mock",
        all(feature = "metal", any(target_os = "macos", target_os = "ios"))
    )),
    expect(dead_code, reason = "used by the Metal backend and mock tests")
)]
pub struct SharedState<T> {
    inner: Arc<RwLock<T>>,
}

#[cfg_attr(
    not(any(
        test,
        feature = "mock",
        all(feature = "metal", any(target_os = "macos", target_os = "ios"))
    )),
    expect(dead_code, reason = "used by the Metal backend and mock tests")
)]
impl<T> SharedState<T> {
    pub fn new(state: T) -> Self {
        Self {
            inner: Arc::new(RwLock::new(state)),
        }
    }

    /// Shared access; concurrent readers proceed in parallel.
    pub fn read(&self) -> RwLockReadGuard<'_, T> {
        self.inner.read_unpoisoned()
    }

    /// Exclusive access; waits for all readers and other writers.
    pub fn write(&self) -> RwLockWriteGuard<'_, T> {
        self.inner.write().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<T> Clone for SharedState<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::time::Duration;

    /// Two readers cloned from one handle must overlap inside the read
    /// guard; under a `Mutex` (the old global-backend-lock design) the
    /// second reader could never reach the rendezvous.
    #[test]
    fn shared_state_readers_overlap() {
        let shared = SharedState::new(vec![1_u32, 2, 3]);
        let rendezvous = Arc::new(Barrier::new(2));
        let (tx, rx) = std::sync::mpsc::channel();
        for _ in 0..2 {
            let shared = shared.clone();
            let rendezvous = Arc::clone(&rendezvous);
            let tx = tx.clone();
            std::thread::spawn(move || {
                let guard = shared.read();
                rendezvous.wait();
                let _ = tx.send(guard.iter().sum::<u32>());
            });
        }
        drop(tx);
        for _ in 0..2 {
            assert_eq!(
                rx.recv_timeout(Duration::from_secs(10))
                    .expect("both readers must reach the rendezvous"),
                6
            );
        }
    }

    /// A writer waits for in-flight readers, and its mutation is visible to
    /// readers cloned before the write (the submit-session view of tables
    /// mutated through the backend).
    #[test]
    fn shared_state_writer_excludes_readers_and_is_visible() {
        let shared = SharedState::new(0_u32);
        let session_view = shared.clone();
        let reader = shared.read();
        let (tx, rx) = std::sync::mpsc::channel();
        let writer_shared = shared.clone();
        let writer = std::thread::spawn(move || {
            let mut guard = writer_shared.write();
            *guard = 7;
            drop(guard);
            let _ = tx.send(());
        });
        assert!(
            rx.recv_timeout(Duration::from_millis(100)).is_err(),
            "writer must wait while a reader holds the guard"
        );
        drop(reader);
        rx.recv_timeout(Duration::from_secs(10))
            .expect("writer proceeds once readers drain");
        writer.join().expect("writer thread");
        assert_eq!(*session_view.read(), 7);
    }
}
