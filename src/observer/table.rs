use super::signal::Subscription;
use crate::sync::MutexExt;
use std::collections::HashMap;
use std::hash::Hash;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// Mutation payload emitted by [`ObservableTable`].
#[derive(Debug)]
pub enum TableEvent<'a, K, V> {
    Inserted {
        #[expect(dead_code)]
        key: &'a K,
        value: &'a V,
    },
    Replaced {
        #[expect(dead_code)]
        key: &'a K,
        old: &'a V,
        new: &'a V,
    },
    Removed {
        #[expect(dead_code)]
        key: &'a K,
        value: &'a V,
    },
}

trait TableObserver<K, V>: Send {
    fn on_event(&mut self, event: TableEvent<'_, K, V>) -> bool;
}

struct TableSlotEntry<K, V> {
    alive: Arc<AtomicBool>,
    observer: Box<dyn TableObserver<K, V>>,
}

struct ClosureTableObserver<F>(F);

impl<K, V, F> TableObserver<K, V> for ClosureTableObserver<F>
where
    F: for<'a> FnMut(TableEvent<'a, K, V>) + Send,
{
    fn on_event(&mut self, event: TableEvent<'_, K, V>) -> bool {
        (self.0)(event);
        true
    }
}

struct WeakTableObserver<T, F> {
    weak: Weak<T>,
    callback: F,
}

impl<K, V, T, F> TableObserver<K, V> for WeakTableObserver<T, F>
where
    T: Send + Sync + 'static,
    F: for<'a> FnMut(&T, TableEvent<'a, K, V>) + Send,
{
    fn on_event(&mut self, event: TableEvent<'_, K, V>) -> bool {
        let Some(strong) = self.weak.upgrade() else {
            return false;
        };
        (self.callback)(&strong, event);
        true
    }
}

fn retain_and_emit_table<K, V>(slots: &mut Vec<TableSlotEntry<K, V>>, event: &FnEmit<'_, K, V>) {
    slots.retain_mut(|entry| {
        if !entry.alive.load(Ordering::Acquire) {
            return false;
        }
        let keep = entry.observer.on_event(event.reborrow());
        keep && entry.alive.load(Ordering::Acquire)
    });
}

enum FnEmit<'a, K, V> {
    Inserted(&'a K, &'a V),
    Replaced(&'a K, &'a V, &'a V),
    Removed(&'a K, &'a V),
}

impl<'a, K, V> FnEmit<'a, K, V> {
    const fn reborrow(&self) -> TableEvent<'a, K, V> {
        match *self {
            Self::Inserted(key, value) => TableEvent::Inserted { key, value },
            Self::Replaced(key, old, new) => TableEvent::Replaced { key, old, new },
            Self::Removed(key, value) => TableEvent::Removed { key, value },
        }
    }
}

/// Table routing mutations through observers. No `DerefMut`/`get_mut`:
/// in-place mutation cannot bypass [`TableEvent`].
pub struct ObservableTable<K, V, S = ()> {
    inner: HashMap<K, V>,
    scope_of: fn(&V) -> S,
    unscoped_slots: Mutex<Vec<TableSlotEntry<K, V>>>,
    scoped_slots: Mutex<HashMap<S, Vec<TableSlotEntry<K, V>>>>,
}

impl<K, V, S> Deref for ObservableTable<K, V, S> {
    type Target = HashMap<K, V>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<K: Eq + Hash + Clone, V> ObservableTable<K, V, ()> {
    #[expect(dead_code)]
    pub(crate) fn new() -> Self {
        Self::with_scope(|_| ())
    }
}

impl<K: Eq + Hash + Clone, V, S: Eq + Hash> ObservableTable<K, V, S> {
    pub(crate) fn with_scope(scope_of: fn(&V) -> S) -> Self {
        Self {
            inner: HashMap::new(),
            scope_of,
            unscoped_slots: Mutex::new(Vec::new()),
            scoped_slots: Mutex::new(HashMap::new()),
        }
    }

    /// Subscribe to mutations across all scopes in this table.
    #[expect(dead_code)]
    pub(crate) fn connect<F>(&self, slot: F) -> Subscription
    where
        F: for<'a> FnMut(TableEvent<'a, K, V>) + Send + 'static,
    {
        let alive = Arc::new(AtomicBool::new(true));
        self.unscoped_slots.lock_unpoisoned().push(TableSlotEntry {
            alive: Arc::clone(&alive),
            observer: Box::new(ClosureTableObserver(slot)),
        });
        Subscription::new(alive)
    }

    /// Subscribe to mutations for a single scope `S` (e.g. a `DeviceHandle`).
    #[cfg(test)]
    pub(crate) fn connect_scoped<F>(&self, scope: S, slot: F) -> Subscription
    where
        F: for<'a> FnMut(TableEvent<'a, K, V>) + Send + 'static,
    {
        let alive = Arc::new(AtomicBool::new(true));
        self.scoped_slots
            .lock_unpoisoned()
            .entry(scope)
            .or_default()
            .push(TableSlotEntry {
                alive: Arc::clone(&alive),
                observer: Box::new(ClosureTableObserver(slot)),
            });
        Subscription::new(alive)
    }

    /// Subscribe a [`Weak`]-targeted slot to mutations for a single scope `S`.
    pub(crate) fn connect_scoped_weak<T, F>(
        &self,
        scope: S,
        target: &Arc<T>,
        slot: F,
    ) -> Subscription
    where
        T: Send + Sync + 'static,
        F: for<'a> FnMut(&T, TableEvent<'a, K, V>) + Send + 'static,
    {
        let alive = Arc::new(AtomicBool::new(true));
        self.scoped_slots
            .lock_unpoisoned()
            .entry(scope)
            .or_default()
            .push(TableSlotEntry {
                alive: Arc::clone(&alive),
                observer: Box::new(WeakTableObserver {
                    weak: Arc::downgrade(target),
                    callback: slot,
                }),
            });
        Subscription::new(alive)
    }

    /// Remove all scoped slot registrations for `scope`.
    pub(crate) fn remove_scope(&self, scope: &S) {
        self.scoped_slots.lock_unpoisoned().remove(scope);
    }

    fn emit_for_scope(&self, scope: &S, event: &FnEmit<'_, K, V>) {
        {
            let mut unscoped = self.unscoped_slots.lock_unpoisoned();
            if !unscoped.is_empty() {
                retain_and_emit_table(&mut unscoped, event);
            }
        }
        let mut scoped = self.scoped_slots.lock_unpoisoned();
        let empty = scoped.get_mut(scope).is_some_and(|slots| {
            retain_and_emit_table(slots, event);
            slots.is_empty()
        });
        if empty {
            scoped.remove(scope);
        }
    }

    /// Insert `value` under `key`, emitting [`TableEvent::Inserted`] or [`TableEvent::Replaced`].
    pub(crate) fn insert(&mut self, key: &K, value: V) -> Option<V> {
        let old = self.inner.insert(key.clone(), value);
        let Some(new_ref) = self.inner.get(key) else {
            return old;
        };
        let new_scope = (self.scope_of)(new_ref);
        match &old {
            Some(old_val) => {
                let old_scope = (self.scope_of)(old_val);
                if old_scope == new_scope {
                    self.emit_for_scope(&new_scope, &FnEmit::Replaced(key, old_val, new_ref));
                } else {
                    self.emit_for_scope(&old_scope, &FnEmit::Removed(key, old_val));
                    self.emit_for_scope(&new_scope, &FnEmit::Inserted(key, new_ref));
                }
            }
            None => {
                self.emit_for_scope(&new_scope, &FnEmit::Inserted(key, new_ref));
            }
        }
        old
    }

    /// Transform an existing entry by value and emit [`TableEvent::Replaced`].
    pub(crate) fn replace_with(&mut self, key: &K, f: impl FnOnce(&V) -> V) -> bool {
        let Some(current) = self.inner.get(key) else {
            return false;
        };
        let next = f(current);
        let _ = self.insert(key, next);
        true
    }

    /// Remove `key` if present, emitting [`TableEvent::Removed`] before returning the value.
    pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
        let removed = self.inner.remove(key)?;
        let scope = (self.scope_of)(&removed);
        self.emit_for_scope(&scope, &FnEmit::Removed(key, &removed));
        Some(removed)
    }

    /// Retain only entries satisfying `keep`, emitting [`TableEvent::Removed`] for each dropped entry.
    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&K, &V) -> bool) {
        let doomed: Vec<K> = self
            .inner
            .iter()
            .filter(|(k, v)| !keep(k, v))
            .map(|(k, _)| k.clone())
            .collect();
        for key in doomed {
            let _ = self.remove(&key);
        }
    }
}
