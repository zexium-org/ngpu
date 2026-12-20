//! Size-class `MTLHeap` blocks for textures.
//!
//! A class holds textures with equal heap size and alignment. Its blocks are cut into
//! `stride = align_up(size, alignment)` slots by size alone, so equal-size textures reuse each
//! other's memory and the heap cannot fragment. The block keeps its tracked automatic mode: Metal
//! places each texture, so no aliasing or manual hazard handling is involved.
//!
//! Growth, decay and retention follow [`crate::backend::slot_heaps`]: a class with `n` live
//! blocks grows by a `2^n`-slot block (so freed blocks shrink the next one), creating a block
//! that fails retries with half as many slots, and [`TextureClassHeaps::compact`] drops emptied
//! blocks beyond the shared retention budget instead of keeping the last block of every class
//! until device destruction.

use super::mtl;
use super::types::new_tracked_heap;
use crate::backend::slot_heaps::{
    ClassKey, MAX_RETAINED_EMPTY_BYTES_TOTAL, next_slot_count, retained_empty_cap,
};
use mtl::{MTLDevice as _, MTLHeap as _};
use std::collections::HashMap;

struct ClassBlock {
    heap: mtl::Heap,
    /// Requested block size; the retention budget is charged in these bytes.
    bytes: u64,
}

#[derive(Default)]
struct ClassBlocks {
    blocks: Vec<ClassBlock>,
}

/// Class blocks of one logical device.
#[derive(Default)]
pub(super) struct TextureClassHeaps {
    classes: HashMap<ClassKey, ClassBlocks>,
}

impl TextureClassHeaps {
    /// Allocates a texture for `descriptor` from its class, creating a block when no block has
    /// room. `storage` is the storage mode of `descriptor`. `None`: the block cannot be created
    /// or the texture does not fit; the caller falls back to another heap.
    pub(super) fn allocate(
        &mut self,
        device: &mtl::Device,
        descriptor: &mtl::TextureDescriptorRef,
        storage: mtl::MTLStorageMode,
    ) -> Option<mtl::Texture> {
        let size_and_align = device.heapTextureSizeAndAlignWithDescriptor(descriptor);
        let key = ClassKey::new(
            0,
            mtl::u64_from_ns(size_and_align.size),
            mtl::u64_from_ns(size_and_align.align),
        );
        let stride = key.stride();
        let texture = {
            let class = self.classes.entry(key).or_default();
            let mut texture = None;
            for block in class.blocks.iter().rev() {
                if let Some(placed) = block.heap.newTextureWithDescriptor(descriptor) {
                    texture = Some(mtl::Texture::from(placed));
                    break;
                }
            }
            if texture.is_none() {
                let live_blocks = u32::try_from(class.blocks.len()).unwrap_or(u32::MAX);
                let mut slot_count = next_slot_count(live_blocks, stride);
                texture = loop {
                    let Some(bytes) = stride.checked_mul(u64::from(slot_count)) else {
                        break None;
                    };
                    match new_tracked_heap(device, bytes, storage) {
                        Some(heap) => {
                            let placed = heap
                                .newTextureWithDescriptor(descriptor)
                                .map(mtl::Texture::from);
                            if placed.is_some() {
                                class.blocks.push(ClassBlock { heap, bytes });
                            }
                            break placed;
                        }
                        // Memory pressure degrades to a smaller block instead of falling back.
                        None if slot_count > 1 => slot_count /= 2,
                        None => break None,
                    }
                };
            }
            texture
        };
        if texture.is_none()
            && self
                .classes
                .get(&key)
                .is_some_and(|class| class.blocks.is_empty())
        {
            self.classes.remove(&key);
        }
        texture
    }

    /// Drops emptied blocks beyond the retention budget (per class and across classes) and
    /// removes classes left with no blocks. Returns the count dropped.
    ///
    /// Only call when the GPU has retired the work that used the freed textures, as with the
    /// overflow-heap compaction this runs alongside.
    pub(super) fn compact(&mut self) -> usize {
        let mut dropped = 0;
        let mut retained_total = 0_u64;
        let keys: Vec<ClassKey> = self.classes.keys().copied().collect();
        for key in keys {
            let cap = retained_empty_cap(key.stride());
            let mut retained_class = 0_u64;
            if let Some(class) = self.classes.get_mut(&key) {
                class.blocks.retain(|block| {
                    if mtl::u64_from_ns(block.heap.usedSize()) > 0 {
                        return true;
                    }
                    let fits = retained_class
                        .checked_add(block.bytes)
                        .is_some_and(|total| total <= cap)
                        && retained_total
                            .checked_add(block.bytes)
                            .is_some_and(|total| total <= MAX_RETAINED_EMPTY_BYTES_TOTAL);
                    if fits {
                        retained_class += block.bytes;
                        retained_total += block.bytes;
                    } else {
                        dropped += 1;
                    }
                    fits
                });
                if class.blocks.is_empty() {
                    self.classes.remove(&key);
                }
            }
        }
        dropped
    }

    pub(super) fn heaps(&self) -> impl Iterator<Item = &mtl::Heap> {
        self.classes
            .values()
            .flat_map(|class| class.blocks.iter().map(|block| &block.heap))
    }
}
