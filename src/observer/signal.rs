use crate::sync::MutexExt;
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// RAII observer slot; drop disconnects via one atomic store, never contending with
/// [`Signal::emit`].
///
/// Use [`Subscription::detach`] for `connect_weak` slots governed by the [`Weak`]
/// target.
#[must_use = "dropping a Subscription immediately disconnects the slot; call .detach() to keep a weak slot alive"]
pub struct Subscription {
    alive: Option<Arc<AtomicBool>>,
}

impl Subscription {
    pub(super) const fn new(alive: Arc<AtomicBool>) -> Self {
        Self { alive: Some(alive) }
    }

    /// Leave the slot connected; for self-pruning `connect_weak` slots.
    #[cfg(test)]
    pub(crate) fn detach(mut self) {
        self.alive = None;
    }
}

impl Drop for Subscription {
    fn drop(&mut self) {
        if let Some(alive) = self.alive.take() {
            alive.store(false, Ordering::Release);
        }
    }
}

struct SlotEntry<E: ?Sized> {
    alive: Arc<AtomicBool>,
    /// Returns `true` to stay registered, `false` to prune (e.g. dead `Weak`).
    callback: Box<dyn FnMut(&E) -> bool + Send>,
}

fn retain_and_emit<E: ?Sized>(slots: &mut Vec<SlotEntry<E>>, event: &E) {
    slots.retain_mut(|entry| {
        if !entry.alive.load(Ordering::Acquire) {
            return false;
        }
        let keep = (entry.callback)(event);
        keep && entry.alive.load(Ordering::Acquire)
    });
}

/// Synchronous broadcast hub that fans events `E` out to connected slots.
pub struct Signal<E: ?Sized> {
    slots: Mutex<Vec<SlotEntry<E>>>,
}

impl<E: ?Sized> Default for Signal<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E: ?Sized> Signal<E> {
    pub(crate) const fn new() -> Self {
        Self {
            slots: Mutex::new(Vec::new()),
        }
    }

    /// Connect a stateful closure slot. Disconnected when the returned [`Subscription`] drops.
    #[cfg(test)]
    pub(crate) fn connect(&self, mut slot: impl FnMut(&E) + Send + 'static) -> Subscription {
        let alive = Arc::new(AtomicBool::new(true));
        let entry = SlotEntry {
            alive: Arc::clone(&alive),
            callback: Box::new(move |event| {
                slot(event);
                true
            }),
        };
        self.slots.lock_unpoisoned().push(entry);
        Subscription::new(alive)
    }

    /// Connect via [`Weak`]; prunes after `target` drops, or on subscription drop.
    pub(crate) fn connect_weak<T, F>(&self, target: &Arc<T>, mut slot: F) -> Subscription
    where
        T: Send + Sync + 'static,
        F: FnMut(&T, &E) + Send + 'static,
    {
        let weak: Weak<T> = Arc::downgrade(target);
        let alive = Arc::new(AtomicBool::new(true));
        let entry = SlotEntry {
            alive: Arc::clone(&alive),
            callback: Box::new(move |event| {
                let Some(strong) = weak.upgrade() else {
                    return false;
                };
                slot(&strong, event);
                true
            }),
        };
        self.slots.lock_unpoisoned().push(entry);
        Subscription::new(alive)
    }

    /// Deliver `event` to every live slot, pruning disconnected or expired entries in-place.
    pub(crate) fn emit(&self, event: &E) {
        let mut slots = self.slots.lock_unpoisoned();
        retain_and_emit(&mut slots, event);
    }

    #[cfg(test)]
    pub(crate) fn slot_count(&self) -> usize {
        let mut slots = self.slots.lock_unpoisoned();
        slots.retain(|entry| entry.alive.load(Ordering::Acquire));
        slots.len()
    }
}

/// Observer hub partitioned by scope; emit touches only that scope.
#[expect(dead_code)]
pub struct ScopedSignal<S, E: ?Sized> {
    buckets: Mutex<HashMap<S, Vec<SlotEntry<E>>>>,
}

impl<S: Eq + Hash, E: ?Sized> Default for ScopedSignal<S, E> {
    fn default() -> Self {
        Self::new()
    }
}

#[expect(dead_code)]
impl<S: Eq + Hash, E: ?Sized> ScopedSignal<S, E> {
    pub(crate) fn new() -> Self {
        Self {
            buckets: Mutex::new(HashMap::new()),
        }
    }

    /// Connect a slot that receives only events emitted for `scope`.
    pub(crate) fn connect(
        &self,
        scope: S,
        mut slot: impl FnMut(&E) + Send + 'static,
    ) -> Subscription {
        let alive = Arc::new(AtomicBool::new(true));
        let entry = SlotEntry {
            alive: Arc::clone(&alive),
            callback: Box::new(move |event| {
                slot(event);
                true
            }),
        };
        self.buckets
            .lock_unpoisoned()
            .entry(scope)
            .or_default()
            .push(entry);
        Subscription::new(alive)
    }

    /// Connect a [`Weak`]-targeted slot that receives only events emitted for `scope`.
    pub(crate) fn connect_weak<T, F>(&self, scope: S, target: &Arc<T>, mut slot: F) -> Subscription
    where
        T: Send + Sync + 'static,
        F: FnMut(&T, &E) + Send + 'static,
    {
        let weak: Weak<T> = Arc::downgrade(target);
        let alive = Arc::new(AtomicBool::new(true));
        let entry = SlotEntry {
            alive: Arc::clone(&alive),
            callback: Box::new(move |event| {
                let Some(strong) = weak.upgrade() else {
                    return false;
                };
                slot(&strong, event);
                true
            }),
        };
        self.buckets
            .lock_unpoisoned()
            .entry(scope)
            .or_default()
            .push(entry);
        Subscription::new(alive)
    }

    /// Deliver `event` only to slots subscribed to `scope`.
    pub(crate) fn emit(&self, scope: &S, event: &E) {
        let mut buckets = self.buckets.lock_unpoisoned();
        let empty = buckets.get_mut(scope).is_some_and(|slots| {
            retain_and_emit(slots, event);
            slots.is_empty()
        });
        if empty {
            buckets.remove(scope);
        }
    }

    /// Drop all slot registrations under `scope`.
    pub(crate) fn remove_scope(&self, scope: &S) {
        self.buckets.lock_unpoisoned().remove(scope);
    }
}
