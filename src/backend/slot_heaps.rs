//! Size-class placement blocks: equal-size resources share a few large memory blocks.
//!
//! One allocation per resource exhausts allocation limits and fragments VRAM. A block is
//! cut into equal slots of `stride = align_up(size, alignment)`; a resource sits at `index * stride`.
//! A class with `n` live blocks grows by `2^n` slots (capped by [`MAX_HEAP_SLOTS_LOG2`] and
//! [`MAX_HEAP_BYTES`]); sizing from live blocks is also the decay, so a transient peak does
//! not make every future block maximal. Emptied blocks are retained only within byte budgets
//! ([`MAX_RETAINED_EMPTY_BYTES_PER_CLASS`], [`MAX_RETAINED_EMPTY_BYTES_TOTAL`]); over-budget
//! blocks are freed by the caller and empty classes removed. Blocks are freed only from
//! [`SlotHeaps::release`], after the last resource's GPU use retired.

use crate::backend::shared::align_up;
use anyhow::Result;
use std::collections::HashMap;

const MAX_HEAP_SLOTS_LOG2: u32 = 5;
const MAX_HEAP_BYTES: u64 = 256 << 20;
/// Empty bytes retained per class: one 4K RGBA8 slot (~33 MiB) with headroom; larger single slots still retain one (see [`retained_empty_cap`]).
pub const MAX_RETAINED_EMPTY_BYTES_PER_CLASS: u64 = 64 << 20;
/// Empty bytes retained across all classes: one maximal block, shared.
pub const MAX_RETAINED_EMPTY_BYTES_TOTAL: u64 = 256 << 20;

pub fn retained_empty_cap(stride: u64) -> u64 {
    MAX_RETAINED_EMPTY_BYTES_PER_CLASS.max(stride)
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
}

pub struct SlotHeaps<M> {
    classes: HashMap<ClassKey, Class<M>>,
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

pub fn next_slot_count(live_blocks: u32, stride: u64) -> u32 {
    let by_growth = 1_u32 << live_blocks.min(MAX_HEAP_SLOTS_LOG2);
    let by_bytes = u32::try_from(MAX_HEAP_BYTES / stride.max(1))
        .unwrap_or(u32::MAX)
        .max(1);
    by_growth.min(by_bytes)
}

impl<M: Clone> SlotHeaps<M> {
    /// Take a free slot of `key`, creating a block via `allocate(bytes)` when none is free.
    /// On failure, retries with half as many slots down to one, so memory pressure degrades
    /// instead of failing; `allocate` must tolerate repeated calls and leave nothing on failure.
    ///
    /// # Errors
    /// Every attempt failed or the size overflows; no state changes (a new class is removed).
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

    /// Return `slot`; yields memory of a block that emptied over the retention budget for the caller to free.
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
        assert_eq!(heaps.retained_empty_bytes, MAX_RETAINED_EMPTY_BYTES_TOTAL);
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
    fn classes_do_not_share_blocks() {
        let mut heaps = SlotHeaps::<u32>::default();
        let a = heaps.acquire(key(64, 64), |_| Ok(1)).unwrap();
        let b = heaps.acquire(key(128, 64), |_| Ok(2)).unwrap();
        assert_ne!(a.memory, b.memory);
    }
}
