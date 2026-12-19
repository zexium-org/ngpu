//! Lock acquisition that recovers from poisoning.

use std::sync::{Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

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
