//! Size-class placement blocks: equal-size resources share a few large memory blocks.
//!
//! One allocation per resource exhausts the per-device allocation limit and fragments VRAM under
//! create/destroy churn. A block is cut into equal slots of `stride = align_up(size, alignment)`
//! bytes, and a resource is placed at `index * stride`.
//!
//! Growth: a class with `n` live blocks grows by a block of `2^n` slots (capped by
//! [`MAX_HEAP_SLOTS_LOG2`] and [`MAX_HEAP_BYTES`]), so one resource costs one resource of memory
//! and N resources cost about `log2(N)` allocations. Sizing from the live block count instead of
//! a historical high-water mark is also the decay: every emptied block that is freed shrinks the
//! next block by one growth step, so a transient peak does not make every future block maximal.
//!
//! Retention: emptied blocks are kept for reuse only within a byte budget
//! ([`MAX_RETAINED_EMPTY_BYTES_PER_CLASS`] per class, [`MAX_RETAINED_EMPTY_BYTES_TOTAL`] across
//! classes); an emptied block that would exceed either budget is freed by the caller, and a
//! class left with no blocks is removed. Without the budget the last block of every class ever
//! seen (up to [`MAX_HEAP_BYTES`] each) would be held until device destruction.
//!
//! A block is only ever freed from [`SlotHeaps::release`], i.e. after the caller has destroyed
//! the last resource placed in it and its GPU use has retired, so the budget never frees memory
//! the GPU may still touch.

use crate::backend::shared::align_up;
use anyhow::Result;
use std::collections::HashMap;

/// Largest slot count of one block is `1 << MAX_HEAP_SLOTS_LOG2`.
const MAX_HEAP_SLOTS_LOG2: u32 = 5;
/// Upper bound of one block, unless a single slot is larger.
const MAX_HEAP_BYTES: u64 = 256 << 20;
/// Empty bytes retained per class for reuse. Sized to hold one 4K RGBA8 slot (~33 MiB) with
/// headroom, or several smaller blocks; a single slot larger than this is still retainable (see
/// [`retained_empty_cap`]) so huge textures keep one slot of reuse.
pub(crate) const MAX_RETAINED_EMPTY_BYTES_PER_CLASS: u64 = 64 << 20;
/// Empty bytes retained across all classes: one maximal block's worth, shared by every class
/// instead of held per class.
pub(crate) const MAX_RETAINED_EMPTY_BYTES_TOTAL: u64 = 256 << 20;

/// Per-class retention budget for a class with this slot size.
pub(crate) fn retained_empty_cap(stride: u64) -> u64 {
    MAX_RETAINED_EMPTY_BYTES_PER_CLASS.max(stride)
}

/// Resources with equal keys are interchangeable in a slot. `kind` separates incompatible
/// memory (Vulkan memory type, D3D12 heap flags).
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

    /// Slot size. A multiple of `alignment`, so every slot offset satisfies the resource alignment.
    pub(crate) fn stride(self) -> u64 {
        align_up(self.size, self.alignment.max(1))
    }
}

/// Ownership of one slot. Not `Copy`: the owning pool's release method consumes it, so a slot
/// cannot be released twice.
#[derive(Debug, PartialEq, Eq)]
pub struct Slot {
    class: ClassKey,
    heap: u32,
    index: u32,
}

/// Memory block and offset a resource is placed at.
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
    /// Numbers the blocks. Monotonic while the class lives so a live slot's heap id never
    /// aliases another block; growth is driven by `heaps.len()` instead (see module docs).
    next_id: u32,
    /// Bytes of this class's blocks that are empty and retained for reuse.
    retained_empty_bytes: u64,
}

/// Slot bookkeeping of equal-size placement blocks, independent of the graphics API.
pub struct SlotHeaps<M> {
    classes: HashMap<ClassKey, Class<M>>,
    /// Bytes of empty blocks retained across all classes.
    retained_empty_bytes: u64,
}

impl<M> Default for SlotHeaps<M> {
    fn default() -> Self {
        Self {
            classes: HashMap::new(),
            retained_empty_bytes: 0,
        }
    }
}

/// Slot count of the next block of a class that currently has `live_blocks` blocks.
pub fn next_slot_count(live_blocks: u32, stride: u64) -> u32 {
    let by_growth = 1_u32 << live_blocks.min(MAX_HEAP_SLOTS_LOG2);
    let by_bytes = u32::try_from(MAX_HEAP_BYTES / stride.max(1))
        .unwrap_or(u32::MAX)
        .max(1);
    by_growth.min(by_bytes)
}

impl<M: Clone> SlotHeaps<M> {
    /// Takes a free slot of `key`, creating a block through `allocate(bytes)` when none is free.
    ///
    /// If creating the growth-sized block fails, retries with half as many slots down to a
    /// single slot, so memory pressure degrades to smaller blocks instead of failing a
    /// placement that a one-slot block would satisfy. `allocate` must therefore tolerate
    /// being called several times and leave nothing behind on failure.
    ///
    /// # Errors
    /// Every `allocate` attempt failed or the block size overflows; no state changes in that
    /// case (a class created by this call is removed again).
    pub(crate) fn acquire(
        &mut self,
        key: ClassKey,
        mut allocate: impl FnMut(u64) -> Result<M>,
    ) -> Result<Placement<M>> {
        let stride = key.stride();
        let class = self.classes.entry(key).or_insert_with(|| Class {
            heaps: Vec::new(),
            next_id: 0,
            retained_empty_bytes: 0,
        });
        let mut reused = None;
        for heap in &mut class.heaps {
            let was_empty = heap.is_empty();
            if let Some(index) = heap.free.pop() {
                reused = Some((
                    heap.memory.clone(),
                    heap.id,
                    index,
                    was_empty.then(|| heap.bytes(stride)),
                ));
                break;
            }
        }
        if let Some((memory, heap, index, retained_bytes)) = reused {
            if let Some(bytes) = retained_bytes {
                // The block was empty and retained; it no longer counts against the budget.
                class.retained_empty_bytes = class.retained_empty_bytes.saturating_sub(bytes);
                self.retained_empty_bytes = self.retained_empty_bytes.saturating_sub(bytes);
            }
            return Ok(Placement {
                memory,
                offset: u64::from(index) * stride,
                slot: Slot {
                    class: key,
                    heap,
                    index,
                },
            });
        }
        let live_blocks = u32::try_from(class.heaps.len()).unwrap_or(u32::MAX);
        let mut slot_count = next_slot_count(live_blocks, stride);
        let memory = loop {
            let Some(bytes) = stride.checked_mul(u64::from(slot_count)) else {
                if class.heaps.is_empty() {
                    self.classes.remove(&key);
                }
                anyhow::bail!("image heap size overflows");
            };
            match allocate(bytes) {
                Ok(memory) => break memory,
                Err(error) if slot_count == 1 => {
                    if class.heaps.is_empty() {
                        self.classes.remove(&key);
                    }
                    return Err(error);
                }
                Err(_) => slot_count /= 2,
            }
        };
        let id = class.next_id;
        class.next_id = class.next_id.saturating_add(1);
        class.heaps.push(Heap {
            id,
            memory: memory.clone(),
            slot_count,
            free: (1..slot_count).rev().collect(),
        });
        Ok(Placement {
            memory,
            offset: 0,
            slot: Slot {
                class: key,
                heap: id,
                index: 0,
            },
        })
    }

    /// Returns `slot`. Yields the memory of a block that became empty and does not fit the
    /// retention budget; the caller frees it. A class left with no blocks is removed.
    pub(crate) fn release(&mut self, slot: &Slot) -> Option<M> {
        let stride = slot.class.stride();
        let (position, emptied_bytes, class_retained) = {
            let class = self.classes.get_mut(&slot.class)?;
            let position = class.heaps.iter().position(|heap| heap.id == slot.heap)?;
            let heap = class.heaps.get_mut(position)?;
            heap.free.push(slot.index);
            if !heap.is_empty() {
                return None;
            }
            (position, heap.bytes(stride), class.retained_empty_bytes)
        };
        let fits = class_retained
            .checked_add(emptied_bytes)
            .is_some_and(|total| total <= retained_empty_cap(stride))
            && self
                .retained_empty_bytes
                .checked_add(emptied_bytes)
                .is_some_and(|total| total <= MAX_RETAINED_EMPTY_BYTES_TOTAL);
        if fits {
            if let Some(class) = self.classes.get_mut(&slot.class) {
                class.retained_empty_bytes += emptied_bytes;
            }
            self.retained_empty_bytes += emptied_bytes;
            return None;
        }
        let class = self.classes.get_mut(&slot.class)?;
        let memory = class.heaps.swap_remove(position).memory;
        if class.heaps.is_empty() {
            self.classes.remove(&slot.class);
        }
        Some(memory)
    }

    /// Removes every block and yields its memory.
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
        assert_eq!(next_slot_count(0, 1), 1);
        assert_eq!(next_slot_count(3, 1), 8);
        assert_eq!(next_slot_count(30, 1), 32);
        assert_eq!(next_slot_count(30, 100 << 20), 2);
        assert_eq!(next_slot_count(30, 300 << 20), 1);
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
        // Fill blocks of 1, 2 and 4 slots so the next block would hold 8.
        let mut placed = Vec::new();
        for id in 1..=7 {
            placed.push(heaps.acquire(k, |_| Ok(id)).unwrap());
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
        // The shrunk block really has 2 slots: one more placement reuses it.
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
        // Stride 16 MiB: blocks of 1, 2, 4 slots hold 16, 32, 64 MiB. The 64 MiB class
        // budget retains the first two emptied blocks (48 MiB) but not the third.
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
        // One 64 MiB slot per class: four classes fill the 256 MiB total budget, the fifth
        // class's emptied block is freed and its class removed.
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
        assert_eq!(heaps.retained_empty_bytes, MAX_RETAINED_EMPTY_BYTES_TOTAL);
        assert_eq!(heaps.classes.len(), 4);
    }

    #[test]
    fn a_single_oversized_slot_is_still_retained() {
        let mut heaps = SlotHeaps::<u32>::default();
        // Stride 128 MiB exceeds the per-class budget, but one slot of reuse is kept.
        let k = key(128 << 20, 1 << 20);
        let placed = heaps.acquire(k, |_| Ok(1)).unwrap();
        assert_eq!(heaps.release(&placed.slot), None);
        assert_eq!(heaps.retained_empty_bytes, 128 << 20);
    }

    #[test]
    fn growth_decays_after_a_peak_instead_of_staying_maximal() {
        let mut heaps = SlotHeaps::<u32>::default();
        // Stride 16 MiB: a 31-slot peak needs blocks of 1..16 slots (496 MiB total), far
        // beyond the retention budget, so releasing the peak frees the large blocks.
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
        // Retained blocks hold 3 slots (16 + 32 MiB); growing past them must restart from a
        // small block (4 slots for the third live block), not another 16-slot block.
        sizes.clear();
        let mut regrown = Vec::new();
        for _ in 0..4 {
            regrown.push(
                heaps
                    .acquire(k, |bytes| {
                        sizes.push(bytes);
                        Ok(100 + u32::try_from(sizes.len()).unwrap())
                    })
                    .unwrap(),
            );
        }
        assert_eq!(sizes, vec![64 << 20]);
    }

    #[test]
    fn class_is_removed_when_its_last_block_is_freed() {
        let mut heaps = SlotHeaps::<u32>::default();
        // Fill the total budget with other classes so this class cannot retain anything.
        let mut filler = Vec::new();
        for class in 1..=4_u32 {
            let k = ClassKey::new(class, 64 << 20, 1 << 20);
            let placed = heaps.acquire(k, |_| Ok(class)).unwrap();
            assert_eq!(heaps.release(&placed.slot), None);
            filler.push(placed);
        }
        let k = key(64 << 20, 1 << 20);
        let placed = heaps.acquire(k, |_| Ok(9)).unwrap();
        assert_eq!(heaps.release(&placed.slot), Some(9));
        assert!(!heaps.classes.contains_key(&k));
        // A later acquire of the same class starts over with a one-slot block.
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
    fn classes_do_not_share_blocks() {
        let mut heaps = SlotHeaps::<u32>::default();
        let a = heaps.acquire(key(64, 64), |_| Ok(1)).unwrap();
        let b = heaps.acquire(key(128, 64), |_| Ok(2)).unwrap();
        assert_ne!(a.memory, b.memory);
    }
}
