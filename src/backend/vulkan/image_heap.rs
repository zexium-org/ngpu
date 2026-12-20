//! Placement heaps for images with equal memory requirements.
//!
//! One `vkAllocateMemory` per image exhausts `maxMemoryAllocationCount` (guaranteed minimum
//! 4096) and fragments VRAM under create/destroy churn. Pooled textures with equal requirements
//! instead share a few `VkDeviceMemory` blocks: a block is cut into equal slots of
//! `stride = align_up(size, alignment)` bytes, and an image binds at `index * stride`.
//!
//! Growth: the n-th block of a class holds `2^n` slots (capped by [`MAX_HEAP_SLOTS_LOG2`] and
//! [`MAX_HEAP_BYTES`]), so one texture costs one image of memory and N textures cost about
//! `log2(N)` allocations. An emptied block is freed unless it is the last block of its class.
//!
//! Blocks hold optimal-tiling images only; `bufferImageGranularity` does not apply.

use super::sys;
use crate::backend::shared::align_up;
use crate::sync::MutexExt;
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::sync::Mutex;

/// Largest slot count of one block is `1 << MAX_HEAP_SLOTS_LOG2`.
const MAX_HEAP_SLOTS_LOG2: u32 = 5;
/// Upper bound of one block, unless a single slot is larger.
const MAX_HEAP_BYTES: u64 = 256 << 20;

/// Images with equal keys are interchangeable in a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ClassKey {
    memory_type: u32,
    size: u64,
    alignment: u64,
}

impl ClassKey {
    pub(super) const fn new(memory_type: u32, size: u64, alignment: u64) -> Self {
        Self {
            memory_type,
            size,
            alignment,
        }
    }

    /// Slot size. A multiple of `alignment`, so every slot offset satisfies the image alignment.
    fn stride(self) -> u64 {
        align_up(self.size, self.alignment.max(1))
    }
}

/// Ownership of one slot. Not `Copy`: `ImageHeaps::release_memory` consumes it, so a slot cannot be
/// released twice.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Slot {
    class: ClassKey,
    heap: u32,
    index: u32,
}

/// Memory and offset an image binds to.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Placement<M> {
    pub(super) memory: M,
    pub(super) offset: u64,
    pub(super) slot: Slot,
}

struct Heap<M> {
    id: u32,
    memory: M,
    slot_count: u32,
    free: Vec<u32>,
}

struct Class<M> {
    heaps: Vec<Heap<M>>,
    /// Blocks ever created; drives growth and numbers the blocks.
    created: u32,
}

/// Slot bookkeeping, independent of the graphics API.
pub(super) struct SlotHeaps<M> {
    classes: HashMap<ClassKey, Class<M>>,
}

impl<M> Default for SlotHeaps<M> {
    fn default() -> Self {
        Self {
            classes: HashMap::new(),
        }
    }
}

fn next_slot_count(created: u32, stride: u64) -> u32 {
    let by_growth = 1_u32 << created.min(MAX_HEAP_SLOTS_LOG2);
    let by_bytes = u32::try_from(MAX_HEAP_BYTES / stride.max(1))
        .unwrap_or(u32::MAX)
        .max(1);
    by_growth.min(by_bytes)
}

impl<M: Copy> SlotHeaps<M> {
    /// Takes a free slot of `key`, creating a block through `allocate(bytes)` when none is free.
    ///
    /// # Errors
    /// `allocate` failed or the block size overflows; no state changes in that case.
    pub(super) fn acquire(
        &mut self,
        key: ClassKey,
        allocate: impl FnOnce(u64) -> Result<M>,
    ) -> Result<Placement<M>> {
        let stride = key.stride();
        let class = self.classes.entry(key).or_insert_with(|| Class {
            heaps: Vec::new(),
            created: 0,
        });
        for heap in &mut class.heaps {
            if let Some(index) = heap.free.pop() {
                return Ok(Placement {
                    memory: heap.memory,
                    offset: u64::from(index) * stride,
                    slot: Slot {
                        class: key,
                        heap: heap.id,
                        index,
                    },
                });
            }
        }
        let slot_count = next_slot_count(class.created, stride);
        let bytes = stride
            .checked_mul(u64::from(slot_count))
            .context("image heap size overflows")?;
        let memory = allocate(bytes)?;
        let id = class.created;
        class.created = class.created.saturating_add(1);
        class.heaps.push(Heap {
            id,
            memory,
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

    /// Returns `slot`. Yields the memory of a block that became empty and is not the last block
    /// of its class; the caller frees it.
    pub(super) fn release(&mut self, slot: &Slot) -> Option<M> {
        let class = self.classes.get_mut(&slot.class)?;
        let position = class.heaps.iter().position(|heap| heap.id == slot.heap)?;
        let heap = class.heaps.get_mut(position)?;
        heap.free.push(slot.index);
        let emptied = u32::try_from(heap.free.len()).is_ok_and(|free| free == heap.slot_count);
        (emptied && class.heaps.len() > 1).then(|| class.heaps.swap_remove(position).memory)
    }

    /// Removes every block and yields its memory.
    pub(super) fn drain(&mut self) -> Vec<M> {
        self.classes
            .drain()
            .flat_map(|(_, class)| class.heaps.into_iter().map(|heap| heap.memory))
            .collect()
    }
}

/// Image heaps of one logical device.
#[derive(Default)]
pub(super) struct ImageHeaps {
    heaps: Mutex<SlotHeaps<sys::DeviceMemory>>,
}

impl ImageHeaps {
    pub(super) fn acquire(
        &self,
        key: ClassKey,
        allocate: impl FnOnce(u64) -> Result<sys::DeviceMemory>,
    ) -> Result<Placement<sys::DeviceMemory>> {
        self.heaps.lock_unpoisoned().acquire(key, allocate)
    }

    /// Gives back the memory of a destroyed image: the heap slot, or the dedicated allocation
    /// when `slot` is `None`.
    ///
    /// The image bound to `memory` must already be destroyed and its GPU use retired.
    pub(super) fn release_memory(
        &self,
        device: &sys::Device,
        memory: sys::DeviceMemory,
        slot: Option<Slot>,
    ) {
        let Some(slot) = slot else {
            unsafe { device.free_memory(memory) };
            return;
        };
        let emptied = self.heaps.lock_unpoisoned().release(&slot);
        if let Some(memory) = emptied {
            unsafe { device.free_memory(memory) };
        }
    }

    /// Frees all blocks. Every image placed in them must already be destroyed.
    pub(super) fn destroy_all(&self, device: &sys::Device) {
        let memories = self.heaps.lock_unpoisoned().drain();
        for memory in memories {
            unsafe { device.free_memory(memory) };
        }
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
        let placed = heaps.acquire(k, |_| Ok(7)).unwrap();
        assert_eq!((placed.memory, placed.offset), (7, 0));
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
    }

    #[test]
    fn emptied_surplus_block_is_freed_but_the_last_block_stays() {
        let mut heaps = SlotHeaps::<u32>::default();
        let k = key(64, 64);
        let a = heaps.acquire(k, |_| Ok(1)).unwrap();
        let b = heaps.acquire(k, |_| Ok(2)).unwrap();
        let c = heaps
            .acquire(k, |_| anyhow::bail!("block 2 has a free slot"))
            .unwrap();
        assert_eq!((a.memory, b.memory, c.memory), (1, 2, 2));
        assert_eq!(heaps.release(&a.slot), Some(1));
        assert_eq!(heaps.release(&b.slot), None);
        assert_eq!(heaps.release(&c.slot), None);
        assert_eq!(heaps.drain(), vec![2]);
    }

    #[test]
    fn classes_do_not_share_blocks() {
        let mut heaps = SlotHeaps::<u32>::default();
        let a = heaps.acquire(key(64, 64), |_| Ok(1)).unwrap();
        let b = heaps.acquire(key(128, 64), |_| Ok(2)).unwrap();
        assert_ne!(a.memory, b.memory);
    }
}
