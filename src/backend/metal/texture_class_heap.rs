//! Size-class `MTLHeap` blocks for textures.
//!
//! A class holds textures with equal heap size and alignment. Its blocks are cut into
//! `stride = align_up(size, alignment)` slots by size alone, so equal-size textures reuse each
//! other's memory and the heap cannot fragment. The block keeps its tracked automatic mode: Metal
//! places each texture, so no aliasing or manual hazard handling is involved.
//!
//! Growth and release follow [`crate::backend::slot_heaps`]: the n-th block of a class holds
//! `2^n` slots, and an emptied block is dropped unless it is the last of its class.

use super::mtl;
use super::types::new_tracked_heap;
use crate::backend::slot_heaps::{ClassKey, next_slot_count};
use mtl::{MTLDevice as _, MTLHeap as _};
use std::collections::HashMap;

struct ClassBlocks {
    heaps: Vec<mtl::Heap>,
    /// Blocks ever created; drives growth.
    created: u32,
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
        let class = self.classes.entry(key).or_insert_with(|| ClassBlocks {
            heaps: Vec::new(),
            created: 0,
        });
        for heap in class.heaps.iter().rev() {
            if let Some(texture) = heap.newTextureWithDescriptor(descriptor) {
                return Some(mtl::Texture::from(texture));
            }
        }
        let stride = key.stride();
        let bytes = stride.checked_mul(u64::from(next_slot_count(class.created, stride)))?;
        let heap = new_tracked_heap(device, bytes, storage)?;
        let texture = heap
            .newTextureWithDescriptor(descriptor)
            .map(mtl::Texture::from)?;
        class.created = class.created.saturating_add(1);
        class.heaps.push(heap);
        Some(texture)
    }

    /// Drops emptied blocks that are not the last block of their class. Returns the count.
    pub(super) fn compact(&mut self) -> usize {
        let mut dropped = 0;
        for class in self.classes.values_mut() {
            let mut index = 0;
            while class.heaps.len() > 1 {
                let Some(heap) = class.heaps.get(index) else {
                    break;
                };
                if mtl::u64_from_ns(heap.usedSize()) == 0 {
                    class.heaps.swap_remove(index);
                    dropped += 1;
                } else {
                    index += 1;
                }
            }
        }
        dropped
    }

    pub(super) fn heaps(&self) -> impl Iterator<Item = &mtl::Heap> {
        self.classes.values().flat_map(|class| class.heaps.iter())
    }
}
