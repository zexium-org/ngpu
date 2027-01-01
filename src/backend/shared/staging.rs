use anyhow::Result;
use std::collections::VecDeque;

/// Retained-memory budget shared by every staging/heap pool of one
/// device, resolved from `RuntimeDescriptor::retained_memory_budget`
/// (see `DeviceCreateParams::retained_budget`). Each pool trims
/// against the full budget independently; a single device-wide
/// accounting across pools is not implemented, so the device total
/// can exceed the budget by the number of pools.
pub type RetainedBudget = u64;

pub trait BeltChunk: Sized {
    fn capacity(&self) -> u64;
    fn offset(&self) -> u64;
    fn offset_mut(&mut self) -> &mut u64;
    /// # Safety
    /// Write only within `[mapped_ptr(), mapped_ptr() + capacity())`.
    fn mapped_ptr(&self) -> *mut u8;

    #[inline]
    fn reset(&mut self) {
        *self.offset_mut() = 0;
    }
}

/// Size-class bucket stack for pooled staging entries: bucket `b`
/// holds capacities in `(2^(b-1), 2^b]`. `pop_fit` checks the request's
/// own bucket top (exact-size reuse, the common case) and otherwise
/// the next non-empty larger bucket, whose entries provably fit; a
/// fitting entry buried under a smaller one in the same bucket is
/// missed until it surfaces. Every operation is O(1) (bucket-header
/// scan is bounded by 65 classes) instead of a free-list scan, and
/// retained bytes are tracked incrementally for cap eviction.
pub struct SizeClassPool<T> {
    buckets: Vec<Vec<T>>,
    retained_bytes: u64,
    retained_budget: RetainedBudget,
    len: usize,
}

const fn size_class(capacity: u64) -> usize {
    if capacity <= 1 {
        0
    } else {
        (64 - (capacity - 1).leading_zeros()) as usize
    }
}

impl<T> SizeClassPool<T> {
    pub const fn new(retained_budget: RetainedBudget) -> Self {
        Self {
            buckets: Vec::new(),
            retained_bytes: 0,
            retained_budget,
            len: 0,
        }
    }

    #[cfg(test)]
    pub const fn len(&self) -> usize {
        self.len
    }

    pub fn push(&mut self, entry: T, capacity: u64) {
        let class = size_class(capacity);
        if self.buckets.len() <= class {
            self.buckets.resize_with(class + 1, Vec::new);
        }
        if let Some(bucket) = self.buckets.get_mut(class) {
            bucket.push(entry);
        }
        self.retained_bytes = self.retained_bytes.saturating_add(capacity);
        self.len += 1;
    }

    fn pop_from(&mut self, class: usize, capacity_of: impl Fn(&T) -> u64) -> Option<T> {
        let entry = self.buckets.get_mut(class)?.pop()?;
        self.retained_bytes = self.retained_bytes.saturating_sub(capacity_of(&entry));
        self.len -= 1;
        Some(entry)
    }

    /// Pop an entry with `capacity >= size`, if the bucket tops offer one.
    pub fn pop_fit(&mut self, size: u64, capacity_of: impl Fn(&T) -> u64) -> Option<T> {
        let class = size_class(size);
        if self
            .buckets
            .get(class)
            .and_then(|bucket| bucket.last())
            .is_some_and(|entry| capacity_of(entry) >= size)
        {
            return self.pop_from(class, capacity_of);
        }
        // Every entry in a larger bucket exceeds `2^class >= size`.
        let larger = (class + 1..self.buckets.len())
            .find(|&candidate| self.buckets.get(candidate).is_some_and(|b| !b.is_empty()))?;
        self.pop_from(larger, capacity_of)
    }

    /// Evict smallest-class entries until retained bytes fit the
    /// pool budget; one entry is always kept, so a single oversized
    /// entry still pools.
    pub fn drain_excess(&mut self, capacity_of: impl Fn(&T) -> u64) -> Vec<T> {
        let mut excess = Vec::new();
        while self.retained_bytes > self.retained_budget && self.len > 1 {
            let Some(class) = (0..self.buckets.len())
                .find(|&candidate| self.buckets.get(candidate).is_some_and(|b| !b.is_empty()))
            else {
                break;
            };
            let Some(entry) = self.pop_from(class, &capacity_of) else {
                break;
            };
            excess.push(entry);
        }
        excess
    }

    /// Destroy every entry with capacity over `limit`. Buckets above
    /// the limit's class drain wholesale; only the limit's own bucket
    /// is scanned entry by entry.
    pub fn trim_over(
        &mut self,
        limit: u64,
        capacity_of: impl Fn(&T) -> u64,
        mut destroy: impl FnMut(T),
    ) {
        let class = size_class(limit);
        for candidate in (class + 1)..self.buckets.len() {
            while let Some(entry) = self.pop_from(candidate, &capacity_of) {
                destroy(entry);
            }
        }
        if let Some(bucket) = self.buckets.get_mut(class) {
            let mut kept = Vec::with_capacity(bucket.len());
            for entry in bucket.drain(..) {
                if capacity_of(&entry) > limit {
                    self.retained_bytes = self.retained_bytes.saturating_sub(capacity_of(&entry));
                    self.len -= 1;
                    destroy(entry);
                } else {
                    kept.push(entry);
                }
            }
            *bucket = kept;
        }
    }

    pub fn drain_all(&mut self) -> Vec<T> {
        self.retained_bytes = 0;
        self.len = 0;
        self.buckets
            .drain(..)
            .flat_map(std::iter::IntoIterator::into_iter)
            .collect()
    }
}

pub struct StagingBeltCore<C> {
    pub free: SizeClassPool<C>,
    pub active: Vec<C>,
    /// Epoch FIFO: reclaim examines the head only. Tokens are
    /// submission-ordered, so a not-ready head bounds the delay of
    /// later batches to its own completion.
    pub in_flight: VecDeque<(u64, Vec<C>)>,
    /// Offset alignment for successive writes in one chunk, derived
    /// per backend (queried Vulkan limit; backend constants where no
    /// query exists).
    copy_align: std::num::NonZeroU64,
    /// Size of the next fresh chunk: 0 before the first allocation
    /// (first chunk is exactly the aligned request), doubling after
    /// each fresh allocation up to the retained budget, halved by
    /// [`Self::trim_free`].
    next_chunk_size: u64,
    retained_budget: RetainedBudget,
}

/// Chunks owned by one in-progress submission. Parallel submissions each
/// hold their own session, so finishing one can never tag (and later
/// reclaim) a chunk another submission is still writing or reading.
#[cfg_attr(
    all(
        not(test),
        not(any(
            all(feature = "metal", any(target_os = "macos", target_os = "ios")),
            feature = "vulkan"
        ))
    ),
    expect(dead_code)
)]
pub struct StagingBeltSession<C> {
    pub active: Vec<C>,
}

#[cfg_attr(
    all(
        not(test),
        not(any(
            all(feature = "metal", any(target_os = "macos", target_os = "ios")),
            feature = "vulkan"
        ))
    ),
    expect(dead_code)
)]
impl<C> StagingBeltSession<C> {
    pub const fn new() -> Self {
        Self { active: Vec::new() }
    }
}

impl<C> Default for StagingBeltSession<C> {
    fn default() -> Self {
        Self::new()
    }
}

impl<C: BeltChunk> StagingBeltCore<C> {
    pub const fn new(copy_align: std::num::NonZeroU64, retained_budget: RetainedBudget) -> Self {
        Self {
            free: SizeClassPool::new(retained_budget),
            active: Vec::new(),
            in_flight: VecDeque::new(),
            copy_align,
            next_chunk_size: 0,
            retained_budget,
        }
    }

    /// Write `data`, returning `(active_chunk_index, start_offset)`; the index lets the caller
    /// extract the backend resource handle. Recycles a free chunk or calls `alloc` if full.
    #[cfg_attr(
        all(not(test), not(all(feature = "dx12", target_os = "windows"))),
        expect(dead_code)
    )]
    pub fn write(
        &mut self,
        data: &[u8],
        alloc: impl FnMut(u64) -> Result<C>,
    ) -> Result<(usize, u64)> {
        let mut active = std::mem::take(&mut self.active);
        let result = self.write_into(&mut active, data, alloc);
        self.active = active;
        result
    }

    /// Like [`Self::write`], but bump-allocates inside `session` instead of
    /// the core-wide active set; see [`StagingBeltSession`].
    #[cfg_attr(
        all(
            not(test),
            not(any(
                all(feature = "metal", any(target_os = "macos", target_os = "ios")),
                feature = "vulkan"
            ))
        ),
        expect(dead_code)
    )]
    pub fn write_session(
        &mut self,
        session: &mut StagingBeltSession<C>,
        data: &[u8],
        alloc: impl FnMut(u64) -> Result<C>,
    ) -> Result<(usize, u64)> {
        self.write_into(&mut session.active, data, alloc)
    }

    fn write_into(
        &mut self,
        active: &mut Vec<C>,
        data: &[u8],
        mut alloc: impl FnMut(u64) -> Result<C>,
    ) -> Result<(usize, u64)> {
        if data.is_empty() {
            anyhow::bail!("StagingBeltCore::write: empty data");
        }
        let len = data.len() as u64;

        if let Some(ch) = active.last_mut() {
            let start = align_up(ch.offset(), self.copy_align.get());
            if start
                .checked_add(len)
                .is_some_and(|end| end <= ch.capacity())
            {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        ch.mapped_ptr().add(usize::try_from(start)?),
                        data.len(),
                    );
                }
                *ch.offset_mut() = start + len;
                return Ok((active.len() - 1, start));
            }
        }

        let needed = align_up(len, self.copy_align.get());
        let alloc_size = self.next_chunk_size.max(needed);

        let mut chunk = if let Some(mut c) = self.free.pop_fit(len, BeltChunk::capacity) {
            c.reset();
            c
        } else {
            // A grown chunk is a preference, not a requirement: on
            // allocation failure retry at the exact needed size.
            let chunk = match alloc(alloc_size) {
                Ok(chunk) => chunk,
                Err(error) if alloc_size > needed => alloc(needed).map_err(|_| error)?,
                Err(error) => return Err(error),
            };
            self.next_chunk_size = alloc_size
                .saturating_mul(2)
                .min(self.retained_budget.max(needed));
            chunk
        };

        debug_assert_eq!(chunk.offset(), 0);
        let start = 0u64;
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                chunk.mapped_ptr().add(usize::try_from(start)?),
                data.len(),
            );
        }
        *chunk.offset_mut() = start + len;
        active.push(chunk);
        Ok((active.len() - 1, start))
    }

    #[cfg_attr(
        all(not(test), not(all(feature = "dx12", target_os = "windows"))),
        expect(dead_code)
    )]
    pub fn finish(&mut self, token: u64) {
        if self.active.is_empty() {
            return;
        }
        self.in_flight
            .push_back((token, std::mem::take(&mut self.active)));
    }

    /// Tag only `session`'s chunks with `token`; other sessions and the
    /// core-wide active set are untouched.
    #[cfg_attr(
        all(
            not(test),
            not(any(
                all(feature = "metal", any(target_os = "macos", target_os = "ios")),
                feature = "vulkan"
            ))
        ),
        expect(dead_code)
    )]
    pub fn finish_session(&mut self, session: StagingBeltSession<C>, token: u64) {
        if session.active.is_empty() {
            return;
        }
        self.in_flight.push_back((token, session.active));
    }

    /// Return an unsubmitted session's chunks to the free list. Only valid
    /// when no recorded GPU work reads them (submission aborted pre-commit).
    #[cfg_attr(
        all(
            not(test),
            not(any(
                all(feature = "metal", any(target_os = "macos", target_os = "ios")),
                feature = "vulkan"
            ))
        ),
        expect(dead_code)
    )]
    pub fn release_session(&mut self, session: StagingBeltSession<C>) {
        for mut chunk in session.active {
            chunk.reset();
            let capacity = chunk.capacity();
            self.free.push(chunk, capacity);
        }
    }

    /// Destroy free chunks past the retained budget. Safe anytime:
    /// free chunks arrive only after their fence/timeline signaled.
    /// Every backend calls this on reclaim and on session release.
    pub fn enforce_retained(&mut self, mut destroy: impl FnMut(C)) {
        for chunk in self.free.drain_excess(BeltChunk::capacity) {
            destroy(chunk);
        }
    }

    /// Explicit trim (same on every backend): halve the chunk-growth
    /// target, destroy free chunks larger than the decayed target,
    /// then enforce the retained budget. Repeated trims decay the
    /// target to zero, after which the next chunk is exact-size again.
    pub fn trim_free(&mut self, mut destroy: impl FnMut(C)) {
        self.next_chunk_size /= 2;
        self.free
            .trim_over(self.next_chunk_size, BeltChunk::capacity, &mut destroy);
        self.enforce_retained(destroy);
    }

    pub fn destroy_all(&mut self, mut destroy: impl FnMut(C)) {
        for ch in self.free.drain_all() {
            destroy(ch);
        }
        for ch in self.active.drain(..) {
            destroy(ch);
        }
        for (_, chunks) in self.in_flight.drain(..) {
            for ch in chunks {
                destroy(ch);
            }
        }
    }
}

#[inline]
pub const fn align_up(x: u64, a: u64) -> u64 {
    x.div_ceil(a).saturating_mul(a)
}
