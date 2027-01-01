//! Size-class placement blocks: equal-size resources share a few large memory blocks.
//!
//! One allocation per resource exhausts allocation limits and fragments VRAM. A block is
//! cut into equal slots of `stride = align_up(size, alignment)`; a resource sits at `index * stride`.
//! A class with `n` live blocks grows by `2^n` slots (capped by [`MAX_HEAP_SLOTS_LOG2`] and
//! the retained budget); sizing from live blocks is also the decay, so a transient peak does
//! not make every future block maximal. Emptied blocks are retained only within byte budgets
//! (the device retained-memory budget, a quarter of it per class); over-budget
//! blocks are freed by the caller and empty classes removed. Blocks are freed only from
//! [`SlotHeaps::release`], after the last resource's GPU use retired.

use crate::backend::shared::align_up;
use anyhow::Result;
use std::collections::HashMap;

const MAX_HEAP_SLOTS_LOG2: u32 = 5;

/// Empty bytes retained per class: a quarter of the device
/// retained-memory budget (64 MiB at the 256 MiB default: one 4K
/// RGBA8 slot, ~33 MiB, with headroom). A larger single slot still
/// retains one block, subject to the total budget.
pub fn retained_empty_cap(stride: u64, retained_budget: u64) -> u64 {
    (retained_budget / 4).max(stride)
}

/// Equal keys are interchangeable in a slot; `kind` separates incompatible memory (Vulkan memory type, D3D12 heap flags).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClassKey {
    kind: u32,
    size: u64,
    alignment: u64,
}

impl ClassKey {
    pub(crate) const fn new(kind: u32, size: u64, alignment: u64) -> Self {
        Self {
            kind,
            size,
            alignment,
        }
    }

    pub(crate) fn stride(self) -> u64 {
        align_up(self.size, self.alignment.max(1))
    }
}

/// Ownership of one slot. Not `Copy`: release consumes it, so a slot cannot be released twice.
#[derive(Debug, PartialEq, Eq)]
pub struct Slot {
    class: ClassKey,
    heap: u32,
    index: u32,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Placement<M> {
    pub(crate) memory: M,
    pub(crate) offset: u64,
    pub(crate) slot: Slot,
}

struct Heap<M> {
    id: u32,
    memory: M,
    slot_count: u32,
    free: Vec<u32>,
}

impl<M> Heap<M> {
    fn is_empty(&self) -> bool {
        u32::try_from(self.free.len()).is_ok_and(|free| free == self.slot_count)
    }

    fn bytes(&self, stride: u64) -> u64 {
        stride.saturating_mul(u64::from(self.slot_count))
    }
}

struct Class<M> {
    heaps: Vec<Heap<M>>,
    /// Monotonic while the class lives, so a live slot's heap id never aliases another block.
    next_id: u32,
    retained_empty_bytes: u64,
    /// Heap ids that may hold a free slot, LIFO. Entries go stale when a
    /// heap fills or is freed; `acquire` discards stale ids on sight, so
    /// each push is paid for once (amortized O(1) block selection).
    free_stack: Vec<u32>,
    /// Heap id -> index in `heaps`, so `release` needs no block scan.
    positions: HashMap<u32, usize>,
    /// Blocks reserved but not yet committed (driver allocation happens
    /// outside the caller's lock); counted for growth sizing.
    reserved_blocks: u32,
}

/// A block allocation reserved under the lock, to be fulfilled by the
/// driver outside it. Commit with the allocated memory, or cancel on
/// failure; dropping the token without either leaks the reservation
/// count (growth sizing only, never correctness).
#[derive(Debug)]
pub struct Reservation {
    key: ClassKey,
    slot_count: u32,
}

impl Reservation {
    /// Bytes to allocate for this reservation; `None` on size overflow.
    pub(crate) fn bytes(&self) -> Option<u64> {
        self.key.stride().checked_mul(u64::from(self.slot_count))
    }

    /// Halve the block after an allocation failure; `false` at one slot.
    pub(crate) const fn shrink(&mut self) -> bool {
        if self.slot_count <= 1 {
            return false;
        }
        self.slot_count /= 2;
        true
    }

    /// Install a block allocated for this reservation; the caller takes
    /// slot 0. Consumes the token, so it commits or cancels exactly once.
    pub(crate) fn commit<M: Clone>(self, heaps: &mut SlotHeaps<M>, memory: M) -> Placement<M> {
        heaps.commit_reservation(self.key, self.slot_count, memory)
    }

    /// Abandon this reservation after allocation failed at one slot.
    /// Consumes the token, so it commits or cancels exactly once.
    pub(crate) fn cancel<M: Clone>(self, heaps: &mut SlotHeaps<M>) {
        heaps.cancel_reservation(self.key);
    }
}

/// Result of [`SlotHeaps::acquire_or_reserve`].
pub enum AcquireOutcome<M> {
    Placed(Placement<M>),
    Reserve(Reservation),
}

pub struct SlotHeaps<M> {
    classes: HashMap<ClassKey, Class<M>>,
    retained_empty_bytes: u64,
    /// Device retained-memory budget: total empty bytes retained
    /// across classes, and the largest block growth targets.
    retained_budget: u64,
}

impl<M> SlotHeaps<M> {
    pub fn new(retained_budget: u64) -> Self {
        Self {
            classes: HashMap::new(),
            retained_empty_bytes: 0,
            retained_budget,
        }
    }
}

impl<M> Default for SlotHeaps<M> {
    fn default() -> Self {
        Self::new(crate::runtime::DEFAULT_RETAINED_MEMORY_BUDGET.get())
    }
}

/// Slots in the next block: geometric growth, capped so one block
/// does not exceed the retained budget (256 MiB at the default).
pub fn next_slot_count(live_blocks: u32, stride: u64, retained_budget: u64) -> u32 {
    let by_growth = 1_u32 << live_blocks.min(MAX_HEAP_SLOTS_LOG2);
    let by_bytes = u32::try_from(retained_budget / stride.max(1))
        .unwrap_or(u32::MAX)
        .max(1);
    by_growth.min(by_bytes)
}

impl<M: Clone> SlotHeaps<M> {
    /// Take a free slot of `key` if one exists; otherwise reserve a new
    /// block. The caller allocates [`Reservation::bytes`] without holding
    /// any lock, then calls [`Reservation::commit`] (or
    /// [`Reservation::cancel`] after shrinking to one slot fails).
    pub(crate) fn acquire_or_reserve(&mut self, key: ClassKey) -> AcquireOutcome<M> {
        let stride = key.stride();
        let class = self.classes.entry(key).or_insert_with(|| Class {
            heaps: Vec::new(),
            next_id: 0,
            retained_empty_bytes: 0,
            free_stack: Vec::new(),
            positions: HashMap::new(),
            reserved_blocks: 0,
        });
        while let Some(&heap_id) = class.free_stack.last() {
            let Some(&position) = class.positions.get(&heap_id) else {
                class.free_stack.pop();
                continue;
            };
            let Some(heap) = class.heaps.get_mut(position) else {
                class.free_stack.pop();
                continue;
            };
            let was_empty = heap.is_empty();
            let Some(index) = heap.free.pop() else {
                class.free_stack.pop();
                continue;
            };
            if heap.free.is_empty() {
                class.free_stack.pop();
            }
            let memory = heap.memory.clone();
            if was_empty {
                let bytes = heap.bytes(stride);
                class.retained_empty_bytes = class.retained_empty_bytes.saturating_sub(bytes);
                self.retained_empty_bytes = self.retained_empty_bytes.saturating_sub(bytes);
            }
            return AcquireOutcome::Placed(Placement {
                memory,
                offset: u64::from(index) * stride,
                slot: Slot {
                    class: key,
                    heap: heap_id,
                    index,
                },
            });
        }
        let live_blocks = u32::try_from(class.heaps.len())
            .unwrap_or(u32::MAX)
            .saturating_add(class.reserved_blocks);
        class.reserved_blocks = class.reserved_blocks.saturating_add(1);
        AcquireOutcome::Reserve(Reservation {
            key,
            slot_count: next_slot_count(live_blocks, stride, self.retained_budget),
        })
    }

    fn commit_reservation(&mut self, key: ClassKey, slot_count: u32, memory: M) -> Placement<M> {
        let class = self.classes.entry(key).or_insert_with(|| Class {
            heaps: Vec::new(),
            next_id: 0,
            retained_empty_bytes: 0,
            free_stack: Vec::new(),
            positions: HashMap::new(),
            reserved_blocks: 0,
        });
        class.reserved_blocks = class.reserved_blocks.saturating_sub(1);
        let id = class.next_id;
        class.next_id = class.next_id.saturating_add(1);
        class.positions.insert(id, class.heaps.len());
        if slot_count > 1 {
            class.free_stack.push(id);
        }
        class.heaps.push(Heap {
            id,
            memory: memory.clone(),
            slot_count,
            free: (1..slot_count).rev().collect(),
        });
        Placement {
            memory,
            offset: 0,
            slot: Slot {
                class: key,
                heap: id,
                index: 0,
            },
        }
    }

    /// An emptied class is removed, matching a failed [`Self::acquire`].
    fn cancel_reservation(&mut self, key: ClassKey) {
        if let Some(class) = self.classes.get_mut(&key) {
            class.reserved_blocks = class.reserved_blocks.saturating_sub(1);
            if class.heaps.is_empty() && class.reserved_blocks == 0 {
                self.classes.remove(&key);
            }
        }
    }

    /// Take a free slot of `key`, creating a block via `allocate(bytes)` when none is free.
    /// On failure, retries with half as many slots down to one, so memory pressure degrades
    /// instead of failing; `allocate` must tolerate repeated calls and leave nothing on failure.
    /// Callers holding a lock should prefer the reservation API so the
    /// driver allocation runs outside the lock.
    ///
    /// # Errors
    /// Every attempt failed or the size overflows; no state changes (a new class is removed).
    #[cfg_attr(not(test), expect(dead_code))]
    pub(crate) fn acquire(
        &mut self,
        key: ClassKey,
        mut allocate: impl FnMut(u64) -> Result<M>,
    ) -> Result<Placement<M>> {
        let mut reservation = match self.acquire_or_reserve(key) {
            AcquireOutcome::Placed(placement) => return Ok(placement),
            AcquireOutcome::Reserve(reservation) => reservation,
        };
        loop {
            let Some(bytes) = reservation.bytes() else {
                reservation.cancel(self);
                anyhow::bail!("image heap size overflows");
            };
            match allocate(bytes) {
                Ok(memory) => return Ok(reservation.commit(self, memory)),
                Err(error) => {
                    if !reservation.shrink() {
                        reservation.cancel(self);
                        return Err(error);
                    }
                }
            }
        }
    }

    /// Return `slot`; yields memory of a block that emptied over the retention budget for the caller to free.
    pub(crate) fn release(&mut self, slot: &Slot) -> Option<M> {
        let stride = slot.class.stride();
        let (position, emptied_bytes, class_retained) = {
            let class = self.classes.get_mut(&slot.class)?;
            let position = *class.positions.get(&slot.heap)?;
            let heap = class.heaps.get_mut(position)?;
            let was_full = heap.free.is_empty();
            heap.free.push(slot.index);
            if was_full {
                class.free_stack.push(slot.heap);
            }
            if !heap.is_empty() {
                return None;
            }
            (position, heap.bytes(stride), class.retained_empty_bytes)
        };
        let fits = class_retained
            .checked_add(emptied_bytes)
            .is_some_and(|total| total <= retained_empty_cap(stride, self.retained_budget))
            && self
                .retained_empty_bytes
                .checked_add(emptied_bytes)
                .is_some_and(|total| total <= self.retained_budget);
        if fits {
            if let Some(class) = self.classes.get_mut(&slot.class) {
                class.retained_empty_bytes += emptied_bytes;
            }
            self.retained_empty_bytes += emptied_bytes;
            return None;
        }
        let class = self.classes.get_mut(&slot.class)?;
        let memory = class.heaps.swap_remove(position).memory;
        class.positions.remove(&slot.heap);
        if let Some(moved) = class.heaps.get(position) {
            class.positions.insert(moved.id, position);
        }
        if class.heaps.is_empty() && class.reserved_blocks == 0 {
            self.classes.remove(&slot.class);
        }
        Some(memory)
    }

    pub(crate) fn drain(&mut self) -> Vec<M> {
        self.retained_empty_bytes = 0;
        self.classes
            .drain()
            .flat_map(|(_, class)| class.heaps.into_iter().map(|heap| heap.memory))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(size: u64, alignment: u64) -> ClassKey {
        ClassKey::new(0, size, alignment)
    }

    #[test]
    fn stride_rounds_size_up_to_alignment() {
        assert_eq!(key(100, 64).stride(), 128);
        assert_eq!(key(128, 64).stride(), 128);
        assert_eq!(key(5, 0).stride(), 5);
    }

    #[test]
    fn blocks_grow_geometrically_and_slots_are_distinct() {
        let mut heaps = SlotHeaps::<u32>::default();
        let mut sizes = Vec::new();
        let k = key(100, 64);
        let mut offsets = Vec::new();
        for _ in 0..7 {
            let placed = heaps
                .acquire(k, |bytes| {
                    sizes.push(bytes);
                    Ok(u32::try_from(sizes.len()).unwrap())
                })
                .unwrap();
            offsets.push((placed.memory, placed.offset));
        }
        assert_eq!(sizes, vec![128, 256, 512]);
        let mut unique = offsets.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 7);
        assert!(offsets.iter().all(|&(_, offset)| offset % 128 == 0));
    }

    #[test]
    fn slot_count_is_capped_by_growth_limit_and_block_bytes() {
        assert_eq!(next_slot_count(0, 1, 256 << 20), 1);
        assert_eq!(next_slot_count(3, 1, 256 << 20), 8);
        assert_eq!(next_slot_count(30, 1, 256 << 20), 32);
        assert_eq!(next_slot_count(30, 100 << 20, 256 << 20), 2);
        assert_eq!(next_slot_count(30, 300 << 20, 256 << 20), 1);
    }

    #[test]
    fn failed_allocation_changes_nothing() {
        let mut heaps = SlotHeaps::<u32>::default();
        let k = key(64, 64);
        assert!(
            heaps
                .acquire(k, |_| anyhow::bail!("out of memory"))
                .is_err()
        );
        assert!(heaps.classes.is_empty(), "failed acquire left a class");
        let placed = heaps.acquire(k, |_| Ok(7)).unwrap();
        assert_eq!((placed.memory, placed.offset), (7, 0));
    }

    #[test]
    fn failed_block_creation_shrinks_to_a_single_slot() {
        let mut heaps = SlotHeaps::<u32>::default();
        let k = key(64, 64);
        for id in 1..=7 {
            // Occupancy is tracked by `heaps`; dropping the placement releases nothing.
            heaps.acquire(k, |_| Ok(id)).unwrap();
        }
        let mut attempts = Vec::new();
        let shrunk = heaps
            .acquire(k, |bytes| {
                attempts.push(bytes);
                anyhow::ensure!(bytes <= 128, "out of memory");
                Ok(99)
            })
            .unwrap();
        assert_eq!(attempts, vec![512, 256, 128]);
        assert_eq!((shrunk.memory, shrunk.offset), (99, 0));
        let reused = heaps
            .acquire(k, |_| anyhow::bail!("must not allocate"))
            .unwrap();
        assert_eq!((reused.memory, reused.offset), (99, 64));
    }

    #[test]
    fn released_slot_is_reused_before_a_new_block() {
        let mut heaps = SlotHeaps::<u32>::default();
        let k = key(64, 64);
        let first = heaps.acquire(k, |_| Ok(1)).unwrap();
        assert_eq!(heaps.release(&first.slot), None);
        let again = heaps
            .acquire(k, |_| anyhow::bail!("must not allocate"))
            .unwrap();
        assert_eq!((again.memory, again.offset), (1, 0));
        assert_eq!(heaps.retained_empty_bytes, 0);
    }

    #[test]
    fn emptied_blocks_are_retained_only_within_the_class_budget() {
        let mut heaps = SlotHeaps::<u32>::default();
        // Stride 16 MiB: blocks of 1, 2, 4 slots (16, 32, 64 MiB); the 64 MiB budget retains the first two emptied.
        let k = key(16 << 20, 1 << 20);
        let mut placed = Vec::new();
        for id in 1..=7 {
            placed.push(heaps.acquire(k, |_| Ok(id)).unwrap());
        }
        let mut freed = Vec::new();
        for placement in &placed {
            freed.extend(heaps.release(&placement.slot));
        }
        // Blocks were created by the 1st, 2nd and 4th acquires, hence ids 1, 2, 4.
        assert_eq!(freed, vec![4]);
        assert_eq!(heaps.retained_empty_bytes, 48 << 20);
        let mut retained = heaps.drain();
        retained.sort_unstable();
        assert_eq!(retained, vec![1, 2]);
        assert_eq!(heaps.retained_empty_bytes, 0);
    }

    #[test]
    fn retained_empty_bytes_are_capped_across_classes() {
        let mut heaps = SlotHeaps::<u32>::default();
        // Four classes fill the 256 MiB total budget; the fifth emptied block is freed, class removed.
        let mut placed = Vec::new();
        for class in 0..5_u32 {
            let k = ClassKey::new(class, 64 << 20, 1 << 20);
            placed.push(heaps.acquire(k, |_| Ok(class)).unwrap());
        }
        let mut freed = Vec::new();
        for placement in &placed {
            freed.extend(heaps.release(&placement.slot));
        }
        assert_eq!(freed, vec![4]);
        assert_eq!(heaps.retained_empty_bytes, 256 << 20);
        assert_eq!(heaps.classes.len(), 4);
    }

    #[test]
    fn a_single_oversized_slot_is_still_retained() {
        let mut heaps = SlotHeaps::<u32>::default();
        // Stride exceeds the per-class budget, but one slot of reuse is kept.
        let k = key(128 << 20, 1 << 20);
        let placed = heaps.acquire(k, |_| Ok(1)).unwrap();
        assert_eq!(heaps.release(&placed.slot), None);
        assert_eq!(heaps.retained_empty_bytes, 128 << 20);
    }

    #[test]
    fn growth_decays_after_a_peak_instead_of_staying_maximal() {
        let mut heaps = SlotHeaps::<u32>::default();
        // A 31-slot peak (blocks of 1..16 slots) far exceeds retention, so releasing it frees the large blocks.
        let k = key(16 << 20, 1 << 20);
        let mut sizes = Vec::new();
        let mut placed = Vec::new();
        for _ in 0..31 {
            placed.push(
                heaps
                    .acquire(k, |bytes| {
                        sizes.push(bytes);
                        Ok(u32::try_from(sizes.len()).unwrap())
                    })
                    .unwrap(),
            );
        }
        assert_eq!(
            sizes,
            vec![16 << 20, 32 << 20, 64 << 20, 128 << 20, 256 << 20]
        );
        for placement in &placed {
            heaps.release(&placement.slot);
        }
        // Growing past retained blocks restarts small (4 slots), not another 16-slot block.
        sizes.clear();
        for _ in 0..4 {
            heaps
                .acquire(k, |bytes| {
                    sizes.push(bytes);
                    Ok(100 + u32::try_from(sizes.len()).unwrap())
                })
                .unwrap();
        }
        assert_eq!(sizes, vec![64 << 20]);
    }

    #[test]
    fn class_is_removed_when_its_last_block_is_freed() {
        let mut heaps = SlotHeaps::<u32>::default();
        for class in 1..=4_u32 {
            let k = ClassKey::new(class, 64 << 20, 1 << 20);
            let placed = heaps.acquire(k, |_| Ok(class)).unwrap();
            assert_eq!(heaps.release(&placed.slot), None);
        }
        let k = key(64 << 20, 1 << 20);
        let placed = heaps.acquire(k, |_| Ok(9)).unwrap();
        assert_eq!(heaps.release(&placed.slot), Some(9));
        assert!(!heaps.classes.contains_key(&k));
        let mut sizes = Vec::new();
        heaps
            .acquire(k, |bytes| {
                sizes.push(bytes);
                Ok(10)
            })
            .unwrap();
        assert_eq!(sizes, vec![64 << 20]);
    }

    #[test]
    fn reservation_commit_and_cancel() {
        let mut heaps = SlotHeaps::<u32>::default();
        let k = key(64, 64);
        // Cancelled reservation leaves no class behind.
        let AcquireOutcome::Reserve(reservation) = heaps.acquire_or_reserve(k) else {
            panic!("empty heaps must reserve");
        };
        assert_eq!(reservation.bytes(), Some(64));
        reservation.cancel(&mut heaps);
        assert!(heaps.classes.is_empty());
        // Committed reservation places slot 0; the next acquire reuses
        // the block's free slot without reserving.
        let AcquireOutcome::Reserve(reservation) = heaps.acquire_or_reserve(k) else {
            panic!("empty heaps must reserve");
        };
        let placed = reservation.commit(&mut heaps, 7);
        assert_eq!((placed.memory, placed.offset), (7, 0));
        heaps.release(&placed.slot);
        let AcquireOutcome::Placed(again) = heaps.acquire_or_reserve(k) else {
            panic!("released slot must place directly");
        };
        assert_eq!((again.memory, again.offset), (7, 0));
    }

    #[test]
    fn retained_budget_scales_class_and_total_caps() {
        // Budget 64 MiB: per-class cap 16 MiB, total cap 64 MiB.
        assert_eq!(retained_empty_cap(1 << 20, 64 << 20), 16 << 20);
        assert_eq!(next_slot_count(30, 16 << 20, 64 << 20), 4);
        let mut heaps = SlotHeaps::<u32>::new(64 << 20);
        let mut placed = Vec::new();
        for class in 0..3_u32 {
            let k = ClassKey::new(class, 32 << 20, 1 << 20);
            placed.push(heaps.acquire(k, |_| Ok(class)).unwrap());
        }
        let mut freed = Vec::new();
        for placement in &placed {
            freed.extend(heaps.release(&placement.slot));
        }
        assert_eq!(freed, vec![2]);
        assert_eq!(heaps.retained_empty_bytes, 64 << 20);
    }

    #[test]
    fn classes_do_not_share_blocks() {
        let mut heaps = SlotHeaps::<u32>::default();
        let a = heaps.acquire(key(64, 64), |_| Ok(1)).unwrap();
        let b = heaps.acquire(key(128, 64), |_| Ok(2)).unwrap();
        assert_ne!(a.memory, b.memory);
    }
}
