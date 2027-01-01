use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Equals every backend's per-category bindless heap limit.
const SLOT_CAPACITY: usize = 16_384;

/// Lock-free slot allocator (Treiber stack with ABA tag); recycles freed slots LIFO.
///
/// `head` packs `(tag << 32) | (slot + 1)`, low word 0 = empty; each successful CAS bumps
/// `tag`, so a stale pair fails its CAS. `links[slot]` is written only by the slot's owner,
/// published by the `Release` CAS in [`Self::free`], observed via the `Acquire` load in
/// [`Self::try_alloc`]. Fresh slots are claimed by CAS on `next`, never at or beyond
/// `capacity`: an out-of-range slot would address past the descriptor heap.
pub struct SlotAllocator {
    next: AtomicU32,
    free_len: AtomicU32,
    head: AtomicU64,
    capacity: u32,
    links: Box<[AtomicU32]>,
    /// Runs once when allocation fails, before one retry: drains retired
    /// slot reclamations back into the free stack. Creation paths never
    /// drain speculatively, so create cost is independent of how many
    /// slots are pending retirement; only actual exhaustion pays for a
    /// drain. The hook must only free slots, never allocate.
    reclaim: OnceLock<Arc<dyn Fn() + Send + Sync>>,
}

impl std::fmt::Debug for SlotAllocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotAllocator")
            .field("next", &self.next.load(Ordering::Relaxed))
            .field("free_len", &self.free_len.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl Default for SlotAllocator {
    fn default() -> Self {
        Self::new(0)
    }
}

fn pack_head(tag: u32, link: u32) -> u64 {
    (u64::from(tag) << 32) | u64::from(link)
}

fn unpack_head(head: u64) -> (u32, u32) {
    let tag = u32::try_from(head >> 32).unwrap_or(u32::MAX);
    let link = u32::try_from(head & u64::from(u32::MAX)).unwrap_or(u32::MAX);
    (tag, link)
}

impl SlotAllocator {
    /// First fresh slot is `start` (non-zero on Metal, where categories offset in one flat argument buffer).
    pub fn new(start: u32) -> Self {
        Self::with_capacity(start, u32::try_from(SLOT_CAPACITY).unwrap_or(u32::MAX))
    }

    /// Slots are drawn from `start..capacity` (`capacity` is the heap size,
    /// e.g. the DX12 sampler heap's 2048, not a count above `start`).
    pub fn with_capacity(start: u32, capacity: u32) -> Self {
        assert!(
            start <= capacity,
            "slot allocator start {start} exceeds capacity {capacity}"
        );
        Self {
            next: AtomicU32::new(start),
            free_len: AtomicU32::new(0),
            head: AtomicU64::new(0),
            capacity,
            links: (0..capacity).map(|_| AtomicU32::new(0)).collect(),
            reclaim: OnceLock::new(),
        }
    }

    /// Install the exhaustion reclaim hook; later calls are ignored.
    /// Set once per device, after the owning device is published.
    pub fn set_reclaim_hook(&self, hook: Arc<dyn Fn() + Send + Sync>) {
        let _ = self.reclaim.set(hook);
    }

    /// `None` when every slot in `start..capacity` is live, even after
    /// draining retired reclamations once via the reclaim hook.
    #[inline]
    pub fn try_alloc(&self) -> Option<u32> {
        if let Some(slot) = self.try_alloc_once() {
            return Some(slot);
        }
        if let Some(reclaim) = self.reclaim.get() {
            reclaim();
            return self.try_alloc_once();
        }
        None
    }

    #[inline]
    fn try_alloc_once(&self) -> Option<u32> {
        if let Some(slot) = self.pop_free() {
            return Some(slot);
        }
        let mut next = self.next.load(Ordering::Relaxed);
        loop {
            if next >= self.capacity {
                // A slot may have been freed while claiming; retry the stack once.
                return self.pop_free();
            }
            match self.next.compare_exchange_weak(
                next,
                next + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(next),
                Err(current) => next = current,
            }
        }
    }

    /// Slots at or beyond `capacity` were never recyclable and are dropped.
    #[inline]
    pub fn free(&self, slot: u32) {
        let Some(link) = self.links.get(slot as usize) else {
            debug_assert!(false, "slot {slot} exceeds allocator capacity");
            return;
        };
        let mut head = self.head.load(Ordering::Relaxed);
        loop {
            let (tag, top) = unpack_head(head);
            link.store(top, Ordering::Relaxed);
            let desired = pack_head(tag.wrapping_add(1), slot + 1);
            match self.head.compare_exchange_weak(
                head,
                desired,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(current) => head = current,
            }
        }
        self.free_len.fetch_add(1, Ordering::Relaxed);
    }

    fn pop_free(&self) -> Option<u32> {
        let mut head = self.head.load(Ordering::Acquire);
        loop {
            let (tag, top) = unpack_head(head);
            let slot = top.checked_sub(1)?;
            let below = self.links.get(slot as usize)?.load(Ordering::Relaxed);
            let desired = pack_head(tag.wrapping_add(1), below);
            match self.head.compare_exchange_weak(
                head,
                desired,
                Ordering::Acquire,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.free_len.fetch_sub(1, Ordering::Relaxed);
                    return Some(slot);
                }
                Err(current) => head = current,
            }
        }
    }

    #[inline]
    pub fn live_count(&self) -> u32 {
        self.next
            .load(Ordering::Relaxed)
            .saturating_sub(self.free_len.load(Ordering::Relaxed))
    }

    #[cfg(any(
        test,
        all(feature = "metal", any(target_os = "macos", target_os = "ios"))
    ))]
    #[inline]
    pub fn free_count(&self) -> usize {
        self.free_len.load(Ordering::Relaxed) as usize
    }

    #[cfg(any(
        test,
        all(feature = "metal", any(target_os = "macos", target_os = "ios"))
    ))]
    #[inline]
    pub fn next_fresh(&self) -> u32 {
        self.next.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn ensure_minimum_next(&self, min: u32) {
        assert!(
            min <= self.capacity,
            "reserved slot base {min} exceeds capacity {}",
            self.capacity
        );
        self.next.fetch_max(min, Ordering::Relaxed);
    }
}
