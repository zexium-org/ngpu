use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Equals every backend's per-category bindless heap limit.
const SLOT_CAPACITY: usize = 16_384;

/// Lock-free slot allocator (Treiber stack with ABA tag); recycles freed slots LIFO.
///
/// `head` packs `(tag << 32) | (slot + 1)`, low word 0 = empty; each successful CAS bumps
/// `tag`, so a stale pair fails its CAS. `links[slot]` is written only by the slot's owner,
/// published by the `Release` CAS in [`Self::free`], observed via the `Acquire` load in
/// [`Self::alloc`]. Fresh slots come from `fetch_add`.
pub struct SlotAllocator {
    next: AtomicU32,
    free_len: AtomicU32,
    head: AtomicU64,
    links: Box<[AtomicU32]>,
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
        Self {
            next: AtomicU32::new(start),
            free_len: AtomicU32::new(0),
            head: AtomicU64::new(0),
            links: (0..SLOT_CAPACITY).map(|_| AtomicU32::new(0)).collect(),
        }
    }

    #[inline]
    pub fn alloc(&self) -> u32 {
        self.pop_free()
            .unwrap_or_else(|| self.next.fetch_add(1, Ordering::Relaxed))
    }

    /// Slots outside [`SLOT_CAPACITY`] were never recyclable and are dropped.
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
        self.next.fetch_max(min, Ordering::Relaxed);
    }
}
