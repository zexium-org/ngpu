use super::device::DeviceInner;
use crate::backend::BarrierResource;
use crate::sync::MutexExt;
use std::sync::{Arc, Condvar, Mutex};

pub(super) struct SubmitLockEntry {
    pub(super) lock: Arc<ResourceSubmitLock>,
    pub(super) refs: usize,
}

/// Owned-guard exclusive lock, held across derivation and submit.
pub(super) struct ResourceSubmitLock {
    locked: Mutex<bool>,
    released: Condvar,
}

impl ResourceSubmitLock {
    pub(super) const fn new() -> Self {
        Self {
            locked: Mutex::new(false),
            released: Condvar::new(),
        }
    }

    pub(super) fn lock(&self) {
        let mut locked = self.locked.lock_unpoisoned();
        while *locked {
            locked = self
                .released
                .wait(locked)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *locked = true;
    }

    pub(super) fn unlock(&self) {
        *self.locked.lock_unpoisoned() = false;
        self.released.notify_one();
    }
}

/// Held per-resource submit locks; dropping unlocks and unregisters them.
pub struct SubmitResourceGuards {
    pub(super) inner: Arc<DeviceInner>,
    pub(super) held: Vec<(BarrierResource, Arc<ResourceSubmitLock>)>,
}

impl Drop for SubmitResourceGuards {
    fn drop(&mut self) {
        for (_, lock) in self.held.iter().rev() {
            lock.unlock();
        }
        if self.held.is_empty() {
            return;
        }
        let mut registry = self.inner.submit_locks.lock_unpoisoned();
        for (resource, _) in &self.held {
            if let Some(entry) = registry.get_mut(resource) {
                entry.refs -= 1;
                if entry.refs == 0 {
                    registry.remove(resource);
                }
            }
        }
    }
}
