//! Size-class `MTLHeap` blocks for textures: equal heap size/alignment share a class,
//! cut into `align_up(size, alignment)` slots, so reuse cannot fragment. Blocks keep
//! tracked automatic mode; Metal places each texture, so no aliasing hazards.
//! Growth/decay/retention follow [`crate::backend::slot_heaps`].

use super::mtl;
use super::types::new_tracked_heap;
use crate::backend::slot_heaps::{ClassKey, next_slot_count, retained_empty_cap};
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
    /// Indices of blocks that may still fit a texture, LIFO. A block
    /// that refuses placement is discarded until `compact` rebuilds
    /// the stack (texture frees have no hook here), so allocation is
    /// amortized O(1) driver calls instead of one per block.
    candidates: Vec<usize>,
}

pub(super) struct TextureClassHeaps {
    classes: HashMap<ClassKey, ClassBlocks>,
    retained_budget: u64,
}

impl TextureClassHeaps {
    pub(super) fn new(retained_budget: u64) -> Self {
        Self {
            classes: HashMap::new(),
            retained_budget,
        }
    }

    /// `None` if no block can be created or the texture does not fit; caller falls back.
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
            while let Some(index) = class.candidates.pop() {
                let Some(block) = class.blocks.get(index) else {
                    continue;
                };
                if let Some(placed) = block.heap.newTextureWithDescriptor(descriptor) {
                    texture = Some(mtl::Texture::from(placed));
                    let used = mtl::u64_from_ns(block.heap.usedSize());
                    if used.saturating_add(stride) <= block.bytes {
                        class.candidates.push(index);
                    }
                    break;
                }
            }
            if texture.is_none() {
                let live_blocks = u32::try_from(class.blocks.len()).unwrap_or(u32::MAX);
                let mut slot_count = next_slot_count(live_blocks, stride, self.retained_budget);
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
                                let used = mtl::u64_from_ns(heap.usedSize());
                                class.blocks.push(ClassBlock { heap, bytes });
                                if used.saturating_add(stride) <= bytes {
                                    class.candidates.push(class.blocks.len() - 1);
                                }
                            }
                            break placed;
                        }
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

    /// Drop emptied blocks beyond the retention budget; returns the count dropped.
    /// Call only after the GPU retired work using the freed textures.
    pub(super) fn compact(&mut self) -> usize {
        let mut dropped = 0;
        let mut retained_total = 0_u64;
        let keys: Vec<ClassKey> = self.classes.keys().copied().collect();
        for key in keys {
            let cap = retained_empty_cap(key.stride(), self.retained_budget);
            let mut retained_class = 0_u64;
            if let Some(class) = self.classes.get_mut(&key) {
                let stride = key.stride();
                class.blocks.retain(|block| {
                    if mtl::u64_from_ns(block.heap.usedSize()) > 0 {
                        return true;
                    }
                    let fits = retained_class
                        .checked_add(block.bytes)
                        .is_some_and(|total| total <= cap)
                        && retained_total
                            .checked_add(block.bytes)
                            .is_some_and(|total| total <= self.retained_budget);
                    if fits {
                        retained_class += block.bytes;
                        retained_total += block.bytes;
                    } else {
                        dropped += 1;
                    }
                    fits
                });
                // Rebuild candidates against the compacted vec: a
                // survivor may fit iff its used size leaves a stride.
                class.candidates = class
                    .blocks
                    .iter()
                    .enumerate()
                    .filter(|(_, block)| {
                        mtl::u64_from_ns(block.heap.usedSize()).saturating_add(stride)
                            <= block.bytes
                    })
                    .map(|(position, _)| position)
                    .collect();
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
