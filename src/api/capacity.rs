//! Capacity-managed buffers: one reusable allocation whose logical
//! length changes without recreating the GPU buffer, and a pool that
//! reissues released buffers by size class.
//!
//! Both absorb size-only changes that would otherwise recreate a
//! buffer (and its bindless slot) every time the size moves:
//! [`CapacityBuffer`] keeps spare capacity across resizes, and
//! [`BufferPool`] hands back the smallest retained buffer that fits.

use super::device::SlotPolicy;
use super::device::{Device, Queue, RetainedBudget};
use super::error::Result;
use super::resource::BufferSlice;
use super::resource::{AnyBufferKind, BufferKindMarker};
use super::resource::{Buffer, BufferDesc};
use crate::error::NgpuError;
use crate::sync::MutexExt;
use crate::types::{BufferKindDesc, BufferUsage};
use crate::use_stamp::{UseStamp, UseState};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

/// How a [`CapacityBuffer`] sizes a reallocation. Neither policy caps
/// growth: the only limit is the requested length itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GrowthPolicy {
    /// Allocate exactly the requested length. Every growth past the
    /// current capacity reallocates; no spare capacity is kept.
    Exact,
    /// At least double the current capacity on each reallocation, so
    /// repeated growth reallocates logarithmically often. Spare
    /// capacity stays allocated until the buffer is dropped.
    #[default]
    Geometric,
}

impl GrowthPolicy {
    /// Capacity to allocate for `required` bytes given `current`
    /// capacity. Callers reallocate only when `required > current`;
    /// the result is then at least `required`.
    #[must_use]
    pub const fn capacity_for(self, current: u64, required: u64) -> u64 {
        match self {
            Self::Exact => required,
            Self::Geometric => match current.checked_mul(2) {
                Some(doubled) if doubled > required => doubled,
                _ => required,
            },
        }
    }
}

/// Creation parameters for a [`CapacityBuffer`], typed by kind
/// marker `K` like [`BufferDesc`].
pub struct CapacityBufferDesc<'a, K: BufferKindMarker> {
    /// Optional label.
    pub label: Option<&'a str>,
    /// Initial logical length in bytes; 0 allocates nothing yet.
    pub len: u64,
    /// Kind fields for `K`; fixed for the buffer's life, across
    /// reallocations.
    pub kind: K,
    /// Usage flags, fixed across reallocations.
    pub usage: BufferUsage,
    /// How capacity grows past the current allocation.
    pub growth: GrowthPolicy,
}

/// One GPU buffer with spare capacity.
///
/// `len` is the logical size in use, `capacity` the allocated
/// size. Resizing within capacity keeps the same buffer (and
/// bindless slot); only growth past capacity reallocates, sized
/// by the [`GrowthPolicy`]. Shrinking never reallocates or frees
/// capacity.
pub struct CapacityBuffer<'d, K: BufferKindMarker> {
    device: Device<'d>,
    label: Option<String>,
    kind: K,
    usage: BufferUsage,
    growth: GrowthPolicy,
    buffer: Option<Buffer<'d, K>>,
    len: u64,
}

impl<'d, K: BufferKindMarker> CapacityBuffer<'d, K> {
    /// Create with `desc.len` logical bytes.
    ///
    /// # Errors
    /// Backend creation fails.
    pub fn new(
        device: &Device<'d>,
        policy: SlotPolicy,
        desc: &CapacityBufferDesc<'_, K>,
    ) -> Result<Self> {
        let mut this = Self {
            device: device.clone(),
            label: desc.label.map(str::to_owned),
            kind: desc.kind,
            usage: desc.usage,
            growth: desc.growth,
            buffer: None,
            len: 0,
        };
        this.resize(policy, desc.len)?;
        Ok(this)
    }

    /// Logical length in bytes.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.len
    }

    /// Whether the logical length is 0.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Allocated capacity in bytes; 0 before the first allocation.
    #[must_use]
    pub fn capacity(&self) -> u64 {
        self.buffer.as_ref().map_or(0, Buffer::size)
    }

    /// The underlying buffer; `None` only before the first nonzero
    /// resize. Its size is the capacity, not the length: use only
    /// the first [`Self::len`] bytes.
    #[must_use]
    pub const fn buffer(&self) -> Option<&Buffer<'d, K>> {
        self.buffer.as_ref()
    }

    /// Set the logical length to `len` bytes.
    ///
    /// Within capacity this only moves the length. Past capacity it
    /// reallocates, and the contents are **not preserved**: after a
    /// reallocating resize the whole buffer is undefined, including
    /// the previously written prefix. Use
    /// [`Self::resize_preserving`] to carry contents over.
    ///
    /// # Errors
    /// Backend creation of the larger buffer fails; the old buffer
    /// and length are kept.
    pub fn resize(&mut self, policy: SlotPolicy, len: u64) -> Result<()> {
        if len > self.capacity() {
            self.buffer = Some(self.allocate(policy, len)?);
        }
        self.len = len;
        Ok(())
    }

    /// Set the logical length to `len` bytes, preserving the first
    /// `min(old len, len)` bytes across a reallocation by recording
    /// a copy on `queue` and submitting it. The copy is ordered
    /// before later submissions on the same queue; work already
    /// recorded against the old buffer keeps reading the old
    /// allocation.
    ///
    /// Within capacity this is [`Self::resize`] and submits nothing.
    /// A reallocating resize needs `COPY_SRC | COPY_DST` in the
    /// creation usage.
    ///
    /// # Errors
    /// Usage lacks the copy flags, or creation/submission fails; the
    /// old buffer and length are kept.
    pub fn resize_preserving(
        &mut self,
        policy: SlotPolicy,
        queue: &Queue<'d>,
        len: u64,
    ) -> Result<()> {
        if len <= self.capacity() {
            self.len = len;
            return Ok(());
        }
        let copy_bytes = self.len.min(len);
        let old = self.buffer.take();
        let preserved = match &old {
            Some(existing) if copy_bytes > 0 => {
                if !self
                    .usage
                    .contains(BufferUsage::COPY_SRC | BufferUsage::COPY_DST)
                {
                    self.buffer = old;
                    return Err(NgpuError::Validation(
                        "resize_preserving needs COPY_SRC | COPY_DST usage".to_owned(),
                    ));
                }
                Some(existing.clone())
            }
            _ => None,
        };
        let new = match self.allocate(policy, len) {
            Ok(new) => new,
            Err(error) => {
                self.buffer = old;
                return Err(error);
            }
        };
        if let Some(old) = preserved {
            let mut encoder =
                self.device
                    .create_command_encoder(&super::encoder::CommandEncoderDesc {
                        label: self.label.as_deref(),
                    });
            let src = BufferSlice::new(&old, 0, copy_bytes)?;
            let dst = BufferSlice::new(&new, 0, copy_bytes)?;
            encoder.copy_buffer(&src, &dst);
            let submitted = encoder
                .finish()
                .and_then(|commands| queue.submit([commands]));
            if let Err(error) = submitted {
                self.buffer = Some(old);
                return Err(error);
            }
        }
        self.buffer = Some(new);
        self.len = len;
        Ok(())
    }

    fn allocate(&self, policy: SlotPolicy, required: u64) -> Result<Buffer<'d, K>> {
        let capacity = self.growth.capacity_for(self.capacity(), required);
        let size = std::num::NonZeroU64::new(capacity).ok_or_else(|| {
            NgpuError::Validation("capacity buffer allocation of 0 bytes".to_owned())
        })?;
        self.device.create_buffer(
            policy,
            &BufferDesc {
                label: self.label.as_deref(),
                size,
                kind: self.kind,
                usage: self.usage,
            },
        )
    }
}

/// Snapshot of a [`BufferPool`]. Byte counts are capacities, not
/// requested lengths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferPoolStats {
    /// Capacity bytes currently checked out.
    pub live_bytes: u64,
    /// Capacity bytes retained for reuse.
    pub retained_bytes: u64,
    /// Buffers retained for reuse.
    pub retained_count: usize,
    /// Acquisitions served from a retained buffer.
    pub hits: u64,
    /// Acquisitions that created a new buffer.
    pub misses: u64,
    /// Retained buffers destroyed to fit the retained budget.
    pub evictions: u64,
}

struct Retained<'d> {
    buffer: Buffer<'d, AnyBufferKind>,
    stamp: Arc<UseStamp>,
    /// Release order; smaller is less recently used.
    released_at: u64,
}

struct PoolCore<'d> {
    /// Retained buffers bucketed by (kind, usage) then capacity, so
    /// `take` touches only the matching class instead of scanning
    /// every retained buffer per acquisition.
    retained: HashMap<(BufferKindDesc, BufferUsage), BTreeMap<u64, Vec<Retained<'d>>>>,
    retained_count: usize,
    budget: RetainedBudget,
    live_bytes: u64,
    retained_bytes: u64,
    clock: u64,
    last_completed: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl<'d> PoolCore<'d> {
    /// Remove and return the smallest retained buffer that fits
    /// `size` with matching kind and usage and no recording or GPU
    /// work still referencing it; ties go to the least recently
    /// released. `None` when nothing retained is reusable.
    fn take(
        &mut self,
        size: u64,
        kind: BufferKindDesc,
        usage: BufferUsage,
        completed: u64,
    ) -> Option<Retained<'d>> {
        self.last_completed = self.last_completed.max(completed);
        let buckets = self.retained.get_mut(&(kind, usage))?;
        let mut chosen: Option<(u64, usize)> = None;
        for (&capacity, entries) in buckets.range(size..) {
            let idle = entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| entry.stamp.state(completed) == UseState::Idle)
                .min_by_key(|(_, entry)| entry.released_at)
                .map(|(index, _)| index);
            if let Some(index) = idle {
                chosen = Some((capacity, index));
                break;
            }
        }
        let (capacity, index) = chosen?;
        let entries = buckets.get_mut(&capacity)?;
        let entry = entries.swap_remove(index);
        if entries.is_empty() {
            buckets.remove(&capacity);
        }
        self.retained_count = self.retained_count.saturating_sub(1);
        self.retained_bytes = self.retained_bytes.saturating_sub(entry.buffer.size());
        self.live_bytes = self.live_bytes.saturating_add(entry.buffer.size());
        self.hits = self.hits.saturating_add(1);
        Some(entry)
    }

    /// Retain a returned buffer, evicting least recently released
    /// entries (idle ones first) until the retained budget holds.
    /// Returns evicted buffers for dropping outside the lock.
    fn release(
        &mut self,
        buffer: Buffer<'d, AnyBufferKind>,
        stamp: Arc<UseStamp>,
    ) -> Vec<Buffer<'d, AnyBufferKind>> {
        self.live_bytes = self.live_bytes.saturating_sub(buffer.size());
        self.retained_bytes = self.retained_bytes.saturating_add(buffer.size());
        self.retained_count = self.retained_count.saturating_add(1);
        self.clock = self.clock.saturating_add(1);
        let key = (buffer.kind_desc(), buffer.usage());
        let capacity = buffer.size();
        self.retained
            .entry(key)
            .or_default()
            .entry(capacity)
            .or_default()
            .push(Retained {
                buffer,
                stamp,
                released_at: self.clock,
            });
        let mut evicted = Vec::new();
        while self.over_budget() {
            let Some(entry) = self.evict_lru() else {
                break;
            };
            self.retained_count = self.retained_count.saturating_sub(1);
            self.retained_bytes = self.retained_bytes.saturating_sub(entry.buffer.size());
            self.evictions = self.evictions.saturating_add(1);
            evicted.push(entry.buffer);
        }
        evicted
    }

    fn over_budget(&self) -> bool {
        self.budget
            .max_bytes
            .is_some_and(|max| self.retained_bytes > max)
            || self
                .budget
                .max_count
                .is_some_and(|max| self.retained_count > max)
    }

    /// Remove the least recently released entry, preferring idle
    /// ones: a busy entry's destruction still waits on GPU
    /// retirement, so it frees its budget last. Scans retained
    /// entries, but only while over budget.
    fn evict_lru(&mut self) -> Option<Retained<'d>> {
        type Victim = ((BufferKindDesc, BufferUsage), u64, usize, bool, u64);
        let mut victim: Option<Victim> = None;
        for (key, buckets) in &self.retained {
            for (&capacity, entries) in buckets {
                for (index, entry) in entries.iter().enumerate() {
                    let idle = entry.stamp.state(self.last_completed) == UseState::Idle;
                    let rank = (!idle, entry.released_at);
                    if victim.is_none_or(|(_, _, _, v_idle, v_at)| rank < (!v_idle, v_at)) {
                        victim = Some((*key, capacity, index, idle, entry.released_at));
                    }
                }
            }
        }
        let (key, capacity, index, _, _) = victim?;
        let buckets = self.retained.get_mut(&key)?;
        let entries = buckets.get_mut(&capacity)?;
        let entry = entries.swap_remove(index);
        if entries.is_empty() {
            buckets.remove(&capacity);
        }
        Some(entry)
    }
}

type SharedCore<'d> = Arc<Mutex<PoolCore<'d>>>;

/// Size-class buffer pool; pair with exactly one [`Queue`]
/// (completion depends on its order).
///
/// [`Self::acquire`] reuses the smallest retained buffer whose
/// capacity fits the request and whose kind (stride and placement
/// included) and usage match exactly, but only once every recording
/// referencing it is submitted or dropped and the GPU finished that
/// submission. Otherwise it creates a buffer of exactly the
/// requested size. Retained buffers are capped by the
/// [`RetainedBudget`] given at creation (`None` fields leave that
/// dimension uncapped); checked-out buffers are the caller's and
/// do not count against it. Over-budget retention evicts least
/// recently released buffers, idle ones first.
pub struct BufferPool<'d> {
    device: Device<'d>,
    queue: Queue<'d>,
    core: SharedCore<'d>,
}

impl<'d> BufferPool<'d> {
    /// Create a pool retaining at most `retained` between uses.
    #[must_use]
    pub fn new(device: &Device<'d>, queue: &Queue<'d>, retained: RetainedBudget) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            core: Arc::new(Mutex::new(PoolCore {
                retained: HashMap::new(),
                retained_count: 0,
                budget: retained,
                live_bytes: 0,
                retained_bytes: 0,
                clock: 0,
                last_completed: 0,
                hits: 0,
                misses: 0,
                evictions: 0,
            })),
        }
    }

    /// Check out a buffer of at least `desc.size` bytes: the
    /// smallest reusable retained buffer that fits, or a new one of
    /// exactly `desc.size`.
    ///
    /// Reused contents are undefined and `label` stays as created.
    /// Tracker state survives checkout so barriers derive from the
    /// previous use; it is forgotten only when eviction actually
    /// destroys the buffer.
    ///
    /// # Errors
    /// Backend creation fails.
    pub fn acquire<K: BufferKindMarker>(
        &self,
        policy: SlotPolicy,
        desc: &BufferDesc<'_, K>,
    ) -> Result<PooledBuffer<'d, K>> {
        let completed = self.queue.context().gpu_progress();
        let erased = desc.erase_kind();
        let hit =
            self.core
                .lock_unpoisoned()
                .take(desc.size.get(), erased.kind.0, desc.usage, completed);
        if let Some(entry) = hit {
            return Ok(PooledBuffer {
                // The pool key includes the erased kind, and the
                // descriptor that produced it was typed `K`.
                buffer: entry.buffer.cast_kind(),
                len: desc.size.get(),
                stamp: entry.stamp,
                core: Arc::clone(&self.core),
            });
        }
        let stamp = UseStamp::new();
        let buffer = Buffer::create_stamped(
            self.device.runtime(),
            desc,
            policy.runtime(),
            Arc::clone(&stamp),
        )?;
        let mut core = self.core.lock_unpoisoned();
        core.live_bytes = core.live_bytes.saturating_add(buffer.size());
        core.misses = core.misses.saturating_add(1);
        drop(core);
        Ok(PooledBuffer {
            buffer,
            len: desc.size.get(),
            stamp,
            core: Arc::clone(&self.core),
        })
    }

    #[must_use]
    /// Pool statistics snapshot.
    pub fn stats(&self) -> BufferPoolStats {
        let core = self.core.lock_unpoisoned();
        BufferPoolStats {
            live_bytes: core.live_bytes,
            retained_bytes: core.retained_bytes,
            retained_count: core.retained_count,
            hits: core.hits,
            misses: core.misses,
            evictions: core.evictions,
        }
    }
}

/// Checked-out buffer; returns to the pool on drop.
///
/// Reuse waits for submissions using it to complete. Do not clone
/// out [`Self::buffer`] references: after reuse the contents serve
/// another purpose.
#[must_use = "bind the buffer to a variable; dropping it returns it to the pool"]
pub struct PooledBuffer<'d, K: BufferKindMarker> {
    buffer: Buffer<'d, K>,
    len: u64,
    stamp: Arc<UseStamp>,
    core: SharedCore<'d>,
}

impl<'d, K: BufferKindMarker> PooledBuffer<'d, K> {
    /// Requested length in bytes.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.len
    }

    /// Whether the requested length is 0. Acquisition requires a
    /// nonzero size, so this is always false; it exists so `len`
    /// has its conventional companion.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Allocated capacity in bytes, at least [`Self::len`]. Use
    /// only the first `len` bytes.
    #[must_use]
    pub fn capacity(&self) -> u64 {
        self.buffer.size()
    }

    #[must_use]
    /// The underlying buffer.
    pub const fn buffer(&self) -> &Buffer<'d, K> {
        &self.buffer
    }
}

impl<K: BufferKindMarker> Drop for PooledBuffer<'_, K> {
    fn drop(&mut self) {
        let evicted = self
            .core
            .lock_unpoisoned()
            .release(self.buffer.clone().erase_kind(), Arc::clone(&self.stamp));
        drop(evicted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::encoder::CommandEncoderDesc;
    use crate::api::resource::{BroadcastKind, ScatteredKind};
    use crate::types::{BroadcastPlacement, MemoryPlacement};

    fn fixture<R>(f: impl for<'d> FnOnce(Device<'d>, Queue<'d>) -> R) -> R {
        crate::test_support::with_mock_device(f)
    }

    fn desc(len: u64, growth: GrowthPolicy) -> CapacityBufferDesc<'static, ScatteredKind> {
        CapacityBufferDesc {
            label: Some("capacity"),
            len,
            kind: ScatteredKind {
                element_stride: None,
                placement: MemoryPlacement::DeviceLocal,
            },
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            growth,
        }
    }

    fn pool_desc(size: u64) -> BufferDesc<'static, ScatteredKind> {
        BufferDesc {
            label: Some("pooled"),
            size: std::num::NonZeroU64::new(size).unwrap_or(std::num::NonZeroU64::MIN),
            kind: ScatteredKind {
                element_stride: None,
                placement: MemoryPlacement::DeviceLocal,
            },
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        }
    }

    fn unbounded() -> RetainedBudget {
        RetainedBudget {
            max_bytes: None,
            max_count: None,
        }
    }

    #[test]
    fn growth_policies_size_reallocations() {
        assert_eq!(GrowthPolicy::Exact.capacity_for(100, 101), 101);
        assert_eq!(GrowthPolicy::Geometric.capacity_for(0, 100), 100);
        assert_eq!(GrowthPolicy::Geometric.capacity_for(100, 101), 200);
        assert_eq!(GrowthPolicy::Geometric.capacity_for(100, 250), 250);
        assert_eq!(
            GrowthPolicy::Geometric.capacity_for(u64::MAX / 2 + 1, u64::MAX),
            u64::MAX
        );
    }

    /// Size-only changes inside capacity keep the same allocation.
    #[test]
    fn resize_within_capacity_keeps_allocation() {
        fixture(|device, _queue| {
            let mut buffer = CapacityBuffer::new(
                &device,
                SlotPolicy::Wait,
                &desc(1024, GrowthPolicy::Geometric),
            )
            .unwrap();
            let raw = buffer.buffer().unwrap().raw();
            buffer.resize(SlotPolicy::Wait, 512).unwrap();
            assert_eq!((buffer.len(), buffer.capacity()), (512, 1024));
            buffer.resize(SlotPolicy::Wait, 1024).unwrap();
            assert_eq!(buffer.buffer().unwrap().raw(), raw);
            // Growth past capacity doubles; the doubled capacity then
            // absorbs the next size-only change.
            buffer.resize(SlotPolicy::Wait, 1025).unwrap();
            assert_eq!((buffer.len(), buffer.capacity()), (1025, 2048));
            let grown_raw = buffer.buffer().unwrap().raw();
            assert_ne!(grown_raw, raw);
            buffer.resize(SlotPolicy::Wait, 2048).unwrap();
            assert_eq!(buffer.buffer().unwrap().raw(), grown_raw);
        });
    }

    #[test]
    fn exact_growth_keeps_no_spare_capacity() {
        fixture(|device, _queue| {
            let mut buffer =
                CapacityBuffer::new(&device, SlotPolicy::Wait, &desc(0, GrowthPolicy::Exact))
                    .unwrap();
            assert!(buffer.buffer().is_none());
            assert_eq!((buffer.len(), buffer.capacity()), (0, 0));
            buffer.resize(SlotPolicy::Wait, 100).unwrap();
            assert_eq!((buffer.len(), buffer.capacity()), (100, 100));
            buffer.resize(SlotPolicy::Wait, 50).unwrap();
            assert_eq!((buffer.len(), buffer.capacity()), (50, 100));
        });
    }

    #[test]
    fn resize_preserving_copies_across_reallocation() {
        fixture(|device, queue| {
            let mut buffer = CapacityBuffer::new(
                &device,
                SlotPolicy::Wait,
                &desc(1024, GrowthPolicy::Geometric),
            )
            .unwrap();
            let raw = buffer.buffer().unwrap().raw();
            buffer
                .resize_preserving(SlotPolicy::Wait, &queue, 4096)
                .unwrap();
            assert_eq!((buffer.len(), buffer.capacity()), (4096, 4096));
            assert_ne!(buffer.buffer().unwrap().raw(), raw);
            // Within capacity: no reallocation.
            let raw = buffer.buffer().unwrap().raw();
            buffer
                .resize_preserving(SlotPolicy::Wait, &queue, 2048)
                .unwrap();
            assert_eq!(buffer.buffer().unwrap().raw(), raw);
        });
    }

    #[test]
    fn resize_preserving_without_copy_usage_is_rejected() {
        fixture(|device, queue| {
            let mut no_copy = desc(1024, GrowthPolicy::Geometric);
            no_copy.usage = BufferUsage::empty();
            let mut buffer = CapacityBuffer::new(&device, SlotPolicy::Wait, &no_copy).unwrap();
            let raw = buffer.buffer().unwrap().raw();
            assert!(
                buffer
                    .resize_preserving(SlotPolicy::Wait, &queue, 4096)
                    .is_err()
            );
            assert_eq!((buffer.len(), buffer.capacity()), (1024, 1024));
            assert_eq!(buffer.buffer().unwrap().raw(), raw);
        });
    }

    /// A smaller request reuses the retained larger buffer instead
    /// of recreating at the new size.
    #[test]
    fn pool_absorbs_size_only_change() {
        fixture(|device, queue| {
            let pool = BufferPool::new(&device, &queue, unbounded());
            let first = pool.acquire(SlotPolicy::Wait, &pool_desc(1024)).unwrap();
            let raw = first.buffer().raw();
            assert_eq!((first.len(), first.capacity()), (1024, 1024));
            drop(first);
            let second = pool.acquire(SlotPolicy::Wait, &pool_desc(512)).unwrap();
            assert_eq!(second.buffer().raw(), raw);
            assert_eq!((second.len(), second.capacity()), (512, 1024));
            let stats = pool.stats();
            assert_eq!((stats.hits, stats.misses), (1, 1));
            assert_eq!(stats.live_bytes, 1024);
        });
    }

    #[test]
    fn pool_picks_smallest_sufficient_capacity() {
        fixture(|device, queue| {
            let pool = BufferPool::new(&device, &queue, unbounded());
            let big = pool.acquire(SlotPolicy::Wait, &pool_desc(4096)).unwrap();
            let big_raw = big.buffer().raw();
            let small = pool.acquire(SlotPolicy::Wait, &pool_desc(1024)).unwrap();
            let small_raw = small.buffer().raw();
            drop((big, small));
            let picked = pool.acquire(SlotPolicy::Wait, &pool_desc(512)).unwrap();
            assert_eq!(picked.buffer().raw(), small_raw);
            drop(picked);
            let picked = pool.acquire(SlotPolicy::Wait, &pool_desc(2048)).unwrap();
            assert_eq!(picked.buffer().raw(), big_raw);
        });
    }

    #[test]
    fn pool_requires_kind_and_usage_match() {
        fixture(|device, queue| {
            let pool = BufferPool::new(&device, &queue, unbounded());
            let first = pool.acquire(SlotPolicy::Wait, &pool_desc(1024)).unwrap();
            let raw = first.buffer().raw();
            drop(first);
            let mut other_usage = pool_desc(512);
            other_usage.usage = BufferUsage::COPY_DST;
            let other = pool.acquire(SlotPolicy::Wait, &other_usage).unwrap();
            assert_ne!(other.buffer().raw(), raw);
            drop(other);
            let other = pool
                .acquire::<crate::api::resource::BroadcastKind>(
                    SlotPolicy::Wait,
                    &BufferDesc {
                        label: Some("pooled"),
                        size: std::num::NonZeroU64::new(512).unwrap_or(std::num::NonZeroU64::MIN),
                        kind: BroadcastKind {
                            placement: BroadcastPlacement::DeviceLocal,
                        },
                        usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
                    },
                )
                .unwrap();
            assert_ne!(other.buffer().raw(), raw);
        });
    }

    #[test]
    fn recording_in_progress_blocks_pool_reuse() {
        fixture(|device, queue| {
            let pool = BufferPool::new(&device, &queue, unbounded());
            let pooled = pool.acquire(SlotPolicy::Wait, &pool_desc(1024)).unwrap();
            let raw = pooled.buffer().raw();
            let mut encoder = device.create_command_encoder(&CommandEncoderDesc {
                label: Some("pooled_use"),
            });
            encoder.write_buffer(
                &BufferSlice::new(pooled.buffer(), 0, 4).unwrap(),
                &[0_u8; 4][..],
            );
            drop(pooled);
            let other = pool.acquire(SlotPolicy::Wait, &pool_desc(1024)).unwrap();
            assert_ne!(other.buffer().raw(), raw, "unsubmitted recording holds it");
            // Once the recording is dropped, the buffer is reusable.
            drop((encoder, other));
            let reused = pool.acquire(SlotPolicy::Wait, &pool_desc(1024)).unwrap();
            assert_eq!(reused.buffer().raw(), raw);
        });
    }

    #[test]
    fn retained_budget_evicts_least_recently_released() {
        fixture(|device, queue| {
            let pool = BufferPool::new(
                &device,
                &queue,
                RetainedBudget {
                    max_bytes: Some(2048),
                    max_count: None,
                },
            );
            let first = pool.acquire(SlotPolicy::Wait, &pool_desc(1024)).unwrap();
            let first_raw = first.buffer().raw();
            drop(first);
            let second = pool.acquire(SlotPolicy::Wait, &pool_desc(1024)).unwrap();
            assert_eq!(second.buffer().raw(), first_raw, "reuse before eviction");
            // Hold two distinct buffers, release both: 2048 retained fits.
            let third = pool.acquire(SlotPolicy::Wait, &pool_desc(1024)).unwrap();
            drop(second);
            drop(third);
            assert_eq!(pool.stats().retained_bytes, 2048);
            // A third distinct buffer pushes retention over budget; the
            // least recently released (first_raw) is evicted.
            let a = pool.acquire(SlotPolicy::Wait, &pool_desc(1024)).unwrap();
            let b = pool.acquire(SlotPolicy::Wait, &pool_desc(1024)).unwrap();
            let c = pool.acquire(SlotPolicy::Wait, &pool_desc(1024)).unwrap();
            assert!([a.buffer().raw(), b.buffer().raw()].contains(&first_raw));
            drop(a);
            drop(b);
            drop(c);
            let stats = pool.stats();
            assert_eq!(stats.retained_bytes, 2048);
            assert_eq!(stats.retained_count, 2);
            assert_eq!(stats.evictions, 1);
        });
    }

    #[test]
    fn retained_count_budget_bounds_retention() {
        fixture(|device, queue| {
            let pool = BufferPool::new(
                &device,
                &queue,
                RetainedBudget {
                    max_bytes: None,
                    max_count: Some(1),
                },
            );
            let a = pool.acquire(SlotPolicy::Wait, &pool_desc(256)).unwrap();
            let b = pool.acquire(SlotPolicy::Wait, &pool_desc(256)).unwrap();
            drop(a);
            drop(b);
            let stats = pool.stats();
            assert_eq!(stats.retained_count, 1);
            assert_eq!(stats.evictions, 1);
        });
    }
}
