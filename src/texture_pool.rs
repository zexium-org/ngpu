//! Exact-key texture pool core under one byte budget.
//!
//! Released items reissue only when [`UseState::Idle`]; `reserve` evicts
//! idle entries before possibly-in-use ones, FIFO within each class, and
//! returns evicted items for
//! dropping outside locks.

use crate::timeline::TimelineValue;
use crate::types::{TextureFlags, TextureFormat, TextureKind};
use crate::use_stamp::{UseStamp, UseState};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;

/// Identity of an interchangeable texture. Every creation parameter takes part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PoolKey {
    width: u32,
    height: u32,
    mip_levels: u32,
    format: TextureFormat,
    kind: TextureKind,
    flags: TextureFlags,
}

impl PoolKey {
    /// `mip_levels` is the resolved level count (never the automatic 0).
    pub(crate) const fn new(
        (width, height, mip_levels): (u32, u32, u32),
        format: TextureFormat,
        kind: TextureKind,
        flags: TextureFlags,
    ) -> Self {
        Self {
            width,
            height,
            mip_levels,
            format,
            kind,
            flags,
        }
    }

    /// Bytes of the full mip chain at the format's pixel size (driver padding excluded).
    pub(crate) fn estimated_bytes(&self) -> u64 {
        let bytes_per_pixel = u64::from(self.format.bytes_per_pixel());
        // Cap levels at the full chain so an invalid key cannot loop billions
        // of times; callers validate first.
        let levels = self
            .mip_levels
            .min(crate::texture::full_mip_chain_len(self.width, self.height));
        (0..levels)
            .map(|level| {
                let extent = |size: u32| u64::from(size.checked_shr(level).unwrap_or(0).max(1));
                extent(self.width)
                    .saturating_mul(extent(self.height))
                    .saturating_mul(bytes_per_pixel)
            })
            .fold(0_u64, u64::saturating_add)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolError {
    /// Checked-out bytes plus the request exceed the budget.
    Exhausted { requested: u64, budget: u64 },
}

/// Released item with its reuse guard.
pub struct PooledEntry<T> {
    pub(crate) item: T,
    pub(crate) bytes: u64,
    pub(crate) stamp: Arc<UseStamp>,
}

/// Lifecycle of a pooled entry. Transitions are one-way:
/// `Retired -> Idle -> (taken | evicted)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryState {
    Idle,
    Retired,
}

struct Stored<T> {
    key: PoolKey,
    entry: PooledEntry<T>,
    state: EntryState,
    /// Stamp version at the last settle check; unchanged version plus
    /// `completed < next_ready` proves the entry is still retired, so
    /// settle skips the atomic state read.
    checked_version: u64,
    /// Timeline value at which an in-flight entry may become idle.
    next_ready: TimelineValue,
}

/// Exact-key pool core. All operations are amortized O(1) in the pooled
/// count: idle entries sit on per-key stacks, eviction pops global FIFO
/// queues (idle before retired, oldest-settled/released first; stale ids
/// are skipped once), and in-flight entries wait in ready-epoch buckets
/// keyed by their timeline value instead of being rescanned. The only
/// scan left is the touched key's pending entries on `take`, bounded by
/// live recordings referencing that key; pending entries of other keys
/// settle on their own key's next `take`, so eviction may pass over a
/// just-idled pending entry (destruction is deletion-queue gated).
pub struct TexturePoolCore<T> {
    entries: HashMap<u64, Stored<T>>,
    idle_by_key: HashMap<PoolKey, Vec<u64>>,
    retired_by_key: HashMap<PoolKey, Vec<u64>>,
    idle_queue: VecDeque<u64>,
    retired_queue: VecDeque<u64>,
    ready_buckets: BTreeMap<TimelineValue, Vec<u64>>,
    /// Smallest ready-bucket epoch, `MAX` when none: settle peeks O(1).
    next_ready_epoch: TimelineValue,
    budget: u64,
    live: u64,
    pooled: u64,
    clock: u64,
    last_completed: TimelineValue,
}

impl<T> TexturePoolCore<T> {
    pub(crate) fn new(budget: u64) -> Self {
        Self {
            entries: HashMap::new(),
            idle_by_key: HashMap::new(),
            retired_by_key: HashMap::new(),
            idle_queue: VecDeque::new(),
            retired_queue: VecDeque::new(),
            ready_buckets: BTreeMap::new(),
            next_ready_epoch: TimelineValue::MAX,
            budget,
            live: 0,
            pooled: 0,
            clock: 0,
            last_completed: 0,
        }
    }

    pub(crate) const fn live_bytes(&self) -> u64 {
        self.live
    }

    pub(crate) const fn pooled_bytes(&self) -> u64 {
        self.pooled
    }

    fn mark_idle(&mut self, id: u64) {
        let Some(stored) = self.entries.get_mut(&id) else {
            return;
        };
        if stored.state == EntryState::Idle {
            return;
        }
        stored.state = EntryState::Idle;
        let key = stored.key;
        self.idle_by_key.entry(key).or_default().push(id);
        self.idle_queue.push_back(id);
    }

    /// Re-examine one retired entry; returns true when it became idle.
    /// Skips the state read when neither the stamp version nor the
    /// completed timeline can have changed the answer.
    fn settle_entry(&mut self, id: u64, completed: TimelineValue) -> bool {
        let Some(stored) = self.entries.get_mut(&id) else {
            return false;
        };
        if stored.state == EntryState::Idle {
            return true;
        }
        let version = stored.entry.stamp.version();
        if version == stored.checked_version && completed < stored.next_ready {
            return false;
        }
        stored.checked_version = version;
        match stored.entry.stamp.state(completed) {
            UseState::Idle => {
                self.mark_idle(id);
                true
            }
            UseState::InFlight(ready) => {
                if stored.next_ready != ready {
                    stored.next_ready = ready;
                    self.next_ready_epoch = self.next_ready_epoch.min(ready);
                    self.ready_buckets.entry(ready).or_default().push(id);
                }
                false
            }
            UseState::Pending => {
                stored.next_ready = TimelineValue::MAX;
                false
            }
        }
    }

    /// Move every in-flight entry whose ready epoch passed to idle.
    /// Each entry leaves its bucket once, so this is amortized O(1)
    /// per entry over the pool's life.
    fn settle_ready(&mut self, completed: TimelineValue) {
        while self.next_ready_epoch <= completed {
            let Some((_, ids)) = self.ready_buckets.pop_first() else {
                self.next_ready_epoch = TimelineValue::MAX;
                break;
            };
            self.next_ready_epoch = self
                .ready_buckets
                .first_key_value()
                .map_or(TimelineValue::MAX, |(&ready, _)| ready);
            for id in ids {
                self.settle_entry(id, completed);
            }
        }
    }

    /// Settle the touched key's retired entries (pending recordings
    /// have no ready epoch, so they are re-examined here, gated by
    /// stamp version).
    fn settle_key(&mut self, key: &PoolKey, completed: TimelineValue) {
        let Some(ids) = self.retired_by_key.remove(key) else {
            return;
        };
        let mut remaining = Vec::new();
        for id in ids {
            if !self.settle_entry(id, completed)
                && self
                    .entries
                    .get(&id)
                    .is_some_and(|stored| stored.state == EntryState::Retired)
            {
                remaining.push(id);
            }
        }
        if !remaining.is_empty() {
            self.retired_by_key.insert(*key, remaining);
        }
    }

    /// Checks out an idle item of `key`, if any. `completed` is the GPU progress.
    pub(crate) fn take(
        &mut self,
        key: &PoolKey,
        completed: TimelineValue,
    ) -> Option<PooledEntry<T>> {
        self.last_completed = self.last_completed.max(completed);
        self.settle_ready(completed);
        self.settle_key(key, completed);
        loop {
            let id = self.idle_by_key.get_mut(key)?.pop()?;
            let Some(stored) = self.entries.get(&id) else {
                continue;
            };
            if stored.state != EntryState::Idle {
                continue;
            }
            let stored = self.entries.remove(&id)?;
            self.pooled = self.pooled.saturating_sub(stored.entry.bytes);
            self.live = self.live.saturating_add(stored.entry.bytes);
            return Some(stored.entry);
        }
    }

    /// Accounts `bytes` for a new item, evicting released items to fit the budget.
    ///
    /// # Errors
    /// [`PoolError::Exhausted`] when checked-out bytes alone leave no room.
    pub(crate) fn reserve(
        &mut self,
        bytes: u64,
        completed: TimelineValue,
    ) -> Result<Vec<T>, PoolError> {
        if self.live.saturating_add(bytes) > self.budget {
            return Err(PoolError::Exhausted {
                requested: bytes,
                budget: self.budget,
            });
        }
        self.last_completed = self.last_completed.max(completed);
        self.settle_ready(completed);
        let mut evicted = Vec::new();
        while self.live.saturating_add(self.pooled).saturating_add(bytes) > self.budget {
            let Some(item) = self.evict_oldest() else {
                break;
            };
            evicted.push(item);
        }
        self.live = self.live.saturating_add(bytes);
        Ok(evicted)
    }

    /// Reverts a [`Self::reserve`] whose item was not created.
    pub(crate) const fn cancel(&mut self, bytes: u64) {
        self.live = self.live.saturating_sub(bytes);
    }

    /// Returns a checked-out item. It becomes reusable once `stamp` is idle.
    pub(crate) fn release(&mut self, key: PoolKey, item: T, bytes: u64, stamp: Arc<UseStamp>) {
        self.live = self.live.saturating_sub(bytes);
        self.pooled = self.pooled.saturating_add(bytes);
        self.clock = self.clock.saturating_add(1);
        let id = self.clock;
        let state = stamp.state(self.last_completed);
        let (entry_state, next_ready) = match state {
            UseState::Idle => (EntryState::Idle, 0),
            UseState::InFlight(ready) => (EntryState::Retired, ready),
            UseState::Pending => (EntryState::Retired, TimelineValue::MAX),
        };
        let checked_version = stamp.version();
        self.entries.insert(
            id,
            Stored {
                key,
                entry: PooledEntry { item, bytes, stamp },
                state: entry_state,
                checked_version,
                next_ready,
            },
        );
        match entry_state {
            EntryState::Idle => {
                self.idle_by_key.entry(key).or_default().push(id);
                self.idle_queue.push_back(id);
            }
            EntryState::Retired => {
                self.retired_by_key.entry(key).or_default().push(id);
                self.retired_queue.push_back(id);
                if next_ready != TimelineValue::MAX {
                    self.next_ready_epoch = self.next_ready_epoch.min(next_ready);
                    self.ready_buckets.entry(next_ready).or_default().push(id);
                }
            }
        }
    }

    fn evict_oldest(&mut self) -> Option<T> {
        // Idle first, then retired; each queue is FIFO and stale ids
        // (taken, evicted, or settled into the other queue) are
        // discarded on sight, once each.
        while let Some(id) = self.idle_queue.pop_front() {
            if self
                .entries
                .get(&id)
                .is_some_and(|stored| stored.state == EntryState::Idle)
            {
                return self.remove_entry(id);
            }
        }
        while let Some(id) = self.retired_queue.pop_front() {
            if self
                .entries
                .get(&id)
                .is_some_and(|stored| stored.state == EntryState::Retired)
            {
                return self.remove_entry(id);
            }
        }
        None
    }

    fn remove_entry(&mut self, id: u64) -> Option<T> {
        let stored = self.entries.remove(&id)?;
        self.pooled = self.pooled.saturating_sub(stored.entry.bytes);
        Some(stored.entry.item)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(width: u32) -> PoolKey {
        PoolKey::new(
            (width, 4, 1),
            TextureFormat::R8Unorm,
            TextureKind::default(),
            TextureFlags::empty(),
        )
    }

    fn idle_stamp() -> Arc<UseStamp> {
        UseStamp::new()
    }

    #[test]
    fn estimated_bytes_sums_mip_chain() {
        let full = PoolKey::new(
            (4, 4, 3),
            TextureFormat::R8Unorm,
            TextureKind::default(),
            TextureFlags::empty(),
        );
        assert_eq!(full.estimated_bytes(), 16 + 4 + 1);
    }

    #[test]
    fn estimated_bytes_is_bounded_by_full_mip_chain() {
        // An invalid key must not make the estimate loop over `u32::MAX` levels.
        let oversized = PoolKey::new(
            (4, 4, u32::MAX),
            TextureFormat::R8Unorm,
            TextureKind::default(),
            TextureFlags::empty(),
        );
        assert_eq!(oversized.estimated_bytes(), 16 + 4 + 1);
    }

    #[test]
    fn keys_differ_by_every_parameter() {
        let base = key(8);
        assert_ne!(base, key(9));
        let mips = PoolKey::new(
            (8, 4, 2),
            TextureFormat::R8Unorm,
            TextureKind::default(),
            TextureFlags::empty(),
        );
        assert_ne!(base, mips);
    }

    #[test]
    fn released_item_returns_only_when_idle() {
        let mut pool = TexturePoolCore::new(1_000);
        pool.reserve(10, 0).unwrap();
        let stamp = idle_stamp();
        let guard = stamp.acquire();
        guard.mark(5);
        pool.release(key(8), "tex", 10, Arc::clone(&stamp));
        assert!(pool.take(&key(8), 100).is_none(), "recording still pending");
        drop(guard);
        assert!(pool.take(&key(8), 4).is_none(), "GPU has not reached 5");
        assert_eq!(pool.take(&key(8), 5).map(|entry| entry.item), Some("tex"));
        assert_eq!((pool.live_bytes(), pool.pooled_bytes()), (10, 0));
    }

    #[test]
    fn other_key_never_hits() {
        let mut pool = TexturePoolCore::new(1_000);
        pool.reserve(10, 0).unwrap();
        pool.release(key(8), "tex", 10, idle_stamp());
        assert!(pool.take(&key(16), 0).is_none());
    }

    #[test]
    fn reserve_evicts_oldest_release_first() {
        let mut pool = TexturePoolCore::new(300);
        for _ in 0..3 {
            pool.reserve(100, 0).unwrap();
        }
        pool.release(key(8), "first", 100, idle_stamp());
        pool.release(key(16), "second", 100, idle_stamp());
        pool.release(key(8), "third", 100, idle_stamp());
        assert_eq!(pool.reserve(100, 0).unwrap(), vec!["first"]);
        assert_eq!((pool.live_bytes(), pool.pooled_bytes()), (100, 200));
    }

    #[test]
    fn idle_items_are_evicted_before_busy_ones() {
        let mut pool = TexturePoolCore::new(200);
        for _ in 0..2 {
            pool.reserve(100, 0).unwrap();
        }
        let busy = idle_stamp();
        busy.acquire().mark(9);
        pool.release(key(8), "busy_older", 100, busy);
        pool.release(key(16), "idle_newer", 100, idle_stamp());
        assert_eq!(pool.reserve(100, 0).unwrap(), vec!["idle_newer"]);
    }

    #[test]
    fn checked_out_bytes_alone_can_exhaust_budget() {
        let mut pool = TexturePoolCore::<u8>::new(100);
        pool.reserve(80, 0).unwrap();
        assert_eq!(
            pool.reserve(30, 0),
            Err(PoolError::Exhausted {
                requested: 30,
                budget: 100
            })
        );
    }

    #[test]
    fn in_flight_entry_settles_via_ready_bucket_and_evicts_idle_first() {
        let mut pool = TexturePoolCore::new(200);
        pool.reserve(100, 0).unwrap();
        pool.reserve(100, 0).unwrap();
        let stamp = idle_stamp();
        let guard = stamp.acquire();
        guard.mark(5);
        drop(guard);
        pool.release(key(8), "in_flight", 100, stamp);
        pool.release(key(16), "idle", 100, idle_stamp());
        // Before the ready epoch, the idle entry goes first.
        assert_eq!(pool.reserve(100, 4).unwrap(), vec!["idle"]);
        // Past it, the settled entry is reusable.
        assert_eq!(
            pool.take(&key(8), 5).map(|entry| entry.item),
            Some("in_flight")
        );
    }

    #[test]
    fn eviction_is_fifo_across_many_keys() {
        let mut pool = TexturePoolCore::new(1_000);
        for width in 0..10_u32 {
            pool.reserve(100, 0).unwrap();
            pool.release(key(width + 1), width, 100, idle_stamp());
        }
        assert_eq!(pool.reserve(100, 0).unwrap(), vec![0]);
        assert_eq!(pool.reserve(100, 0).unwrap(), vec![1]);
    }

    #[test]
    fn cancel_restores_budget() {
        let mut pool = TexturePoolCore::<u8>::new(100);
        pool.reserve(80, 0).unwrap();
        pool.cancel(80);
        assert!(pool.reserve(100, 0).is_ok());
    }
}
