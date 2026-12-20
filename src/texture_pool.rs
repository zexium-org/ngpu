//! Texture pool core: exact-key buckets under one byte budget.
//!
//! No GPU or API dependency; the pooled item is a type parameter. Each item carries the
//! [`UseStamp`] that guards its reuse, so a released item is handed out again only when it is
//! [`UseState::Idle`].
//!
//! Accounting: `live` counts checked-out bytes, `pooled` counts released bytes. `reserve` keeps
//! `live + pooled` within the budget by evicting released items, oldest release first; idle items
//! go before items the GPU may still read. An evicted item is returned to the caller, which drops
//! it outside any lock; the backend defers destruction past GPU use.

use crate::timeline::TimelineValue;
use crate::types::{TextureFlags, TextureFormat, TextureKind};
use crate::use_stamp::{UseStamp, UseState};
use std::collections::HashMap;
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
        // Bound the loop by the full chain even if an invalid key slips through:
        // levels past 1x1 do not exist, and an unchecked count (e.g. `u32::MAX`)
        // would otherwise iterate billions of times. Callers validate first, so
        // this only caps already-invalid keys.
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
    released_at: u64,
}

struct Bucket<T> {
    /// Released and not referenced by any recording or GPU work.
    idle: Vec<PooledEntry<T>>,
    /// Released; reuse not yet proven safe.
    retired: Vec<PooledEntry<T>>,
}

impl<T> Bucket<T> {
    const fn new() -> Self {
        Self {
            idle: Vec::new(),
            retired: Vec::new(),
        }
    }

    const fn is_empty(&self) -> bool {
        self.idle.is_empty() && self.retired.is_empty()
    }

    /// Moves every retired entry that became idle into `idle`.
    fn settle(&mut self, completed: TimelineValue) {
        for entry in std::mem::take(&mut self.retired) {
            if entry.stamp.state(completed) == UseState::Idle {
                self.idle.push(entry);
            } else {
                self.retired.push(entry);
            }
        }
    }
}

fn oldest<T>(entries: &[PooledEntry<T>]) -> Option<(usize, u64)> {
    entries
        .iter()
        .enumerate()
        .map(|(position, entry)| (position, entry.released_at))
        .min_by_key(|&(_, released_at)| released_at)
}

fn take_at<T>(entries: &mut Vec<PooledEntry<T>>, position: usize) -> Option<PooledEntry<T>> {
    (position < entries.len()).then(|| entries.swap_remove(position))
}

pub struct TexturePoolCore<T> {
    buckets: HashMap<PoolKey, Bucket<T>>,
    budget: u64,
    live: u64,
    pooled: u64,
    clock: u64,
}

impl<T> TexturePoolCore<T> {
    pub(crate) fn new(budget: u64) -> Self {
        Self {
            buckets: HashMap::new(),
            budget,
            live: 0,
            pooled: 0,
            clock: 0,
        }
    }

    pub(crate) const fn live_bytes(&self) -> u64 {
        self.live
    }

    pub(crate) const fn pooled_bytes(&self) -> u64 {
        self.pooled
    }

    /// Checks out an idle item of `key`, if any. `completed` is the GPU progress.
    pub(crate) fn take(
        &mut self,
        key: &PoolKey,
        completed: TimelineValue,
    ) -> Option<PooledEntry<T>> {
        let bucket = self.buckets.get_mut(key)?;
        bucket.settle(completed);
        let entry = bucket.idle.pop()?;
        self.pooled = self.pooled.saturating_sub(entry.bytes);
        self.live = self.live.saturating_add(entry.bytes);
        Some(entry)
    }

    /// Accounts `bytes` for a new item, evicting released items to fit the budget.
    ///
    /// Returns the evicted items. Call [`Self::cancel`] if the item cannot be created.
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
        let mut evicted = Vec::new();
        while self.live.saturating_add(self.pooled).saturating_add(bytes) > self.budget {
            let Some(item) = self.evict_oldest(completed) else {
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
        let released_at = self.clock;
        self.buckets
            .entry(key)
            .or_insert_with(Bucket::new)
            .retired
            .push(PooledEntry {
                item,
                bytes,
                stamp,
                released_at,
            });
    }

    fn evict_oldest(&mut self, completed: TimelineValue) -> Option<T> {
        for bucket in self.buckets.values_mut() {
            bucket.settle(completed);
        }
        let idle_target = self
            .buckets
            .iter()
            .filter_map(|(key, bucket)| oldest(&bucket.idle).map(|(pos, at)| (at, *key, pos)))
            .min_by_key(|&(at, ..)| at);
        let entry = if let Some((_, key, position)) = idle_target {
            take_at(&mut self.buckets.get_mut(&key)?.idle, position)
        } else {
            let (_, key, position) = self
                .buckets
                .iter()
                .filter_map(|(key, bucket)| {
                    oldest(&bucket.retired).map(|(pos, at)| (at, *key, pos))
                })
                .min_by_key(|&(at, ..)| at)?;
            take_at(&mut self.buckets.get_mut(&key)?.retired, position)
        }?;
        self.pooled = self.pooled.saturating_sub(entry.bytes);
        self.buckets.retain(|_, bucket| !bucket.is_empty());
        Some(entry.item)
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
    fn cancel_restores_budget() {
        let mut pool = TexturePoolCore::<u8>::new(100);
        pool.reserve(80, 0).unwrap();
        pool.cancel(80);
        assert!(pool.reserve(100, 0).is_ok());
    }
}
