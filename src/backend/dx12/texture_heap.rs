//! Size-class `ID3D12Heap` blocks for placed 2D textures.
//!
//! Slot bookkeeping lives in [`crate::backend::slot_heaps`]; this module backs its blocks with
//! `DEFAULT` heaps. Resource heap tier 1 forbids mixing render-target/depth-stencil textures with
//! other textures in one heap, so [`HeapKind`] is part of the size class.

use crate::backend::slot_heaps::{ClassKey, Placement, Slot, SlotHeaps};
use crate::sync::MutexExt;
use anyhow::{Context, Result};
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_HEAP_DESC,
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_UNKNOWN,
    D3D12_RESOURCE_DESC, ID3D12Device10, ID3D12Heap,
};

/// Texture class a heap block accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HeapKind {
    /// Textures without render-target or depth-stencil access.
    Sampled,
    /// Render-target and depth-stencil textures.
    RenderTarget,
}

impl HeapKind {
    const fn class_id(self) -> u32 {
        match self {
            Self::Sampled => 0,
            Self::RenderTarget => 1,
        }
    }

    const fn heap_flags(self) -> D3D12_HEAP_FLAGS {
        match self {
            Self::Sampled => D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            Self::RenderTarget => D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
        }
    }
}

/// Texture heap blocks of one logical device. Blocks are released with the device.
#[derive(Default)]
pub(super) struct TextureHeaps {
    heaps: Mutex<SlotHeaps<ID3D12Heap>>,
}

impl TextureHeaps {
    /// Takes the slot for a texture described by `desc`, creating a block when the size class
    /// has no free slot.
    ///
    /// # Errors
    /// `desc` has no valid allocation info or the heap block cannot be created.
    pub(super) fn acquire(
        &self,
        device: &ID3D12Device10,
        desc: &D3D12_RESOURCE_DESC,
        kind: HeapKind,
    ) -> Result<Placement<ID3D12Heap>> {
        let info = unsafe { device.GetResourceAllocationInfo(0, std::slice::from_ref(desc)) };
        anyhow::ensure!(
            info.SizeInBytes != 0 && info.SizeInBytes != u64::MAX,
            "texture has no valid D3D12 allocation info"
        );
        let key = ClassKey::new(kind.class_id(), info.SizeInBytes, info.Alignment);
        // `acquire` retries a failed block creation with half as many slots, so the
        // oversubscribed signal is raised here, once, only when even one slot fails.
        self.heaps
            .lock_unpoisoned()
            .acquire(key, |bytes| {
                create_heap(device, bytes, info.Alignment, kind)
            })
            .inspect_err(|_| {
                crate::signal::push_sync_signal(crate::signal::Signal::Oversubscribed {
                    reason: crate::signal::OversubscribedReason::TextureHeap,
                    size_hint: info.SizeInBytes,
                });
            })
    }

    /// Gives back the slot of a texture whose resource was already released and whose GPU use
    /// has retired. `None` (not pooled) does nothing.
    pub(super) fn release(&self, slot: Option<Slot>) {
        let Some(slot) = slot else {
            return;
        };
        let emptied = self.heaps.lock_unpoisoned().release(&slot);
        drop(emptied);
    }
}

fn create_heap(
    device: &ID3D12Device10,
    bytes: u64,
    alignment: u64,
    kind: HeapKind,
) -> Result<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: bytes,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
            MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
            CreationNodeMask: 0,
            VisibleNodeMask: 0,
        },
        Alignment: alignment,
        Flags: kind.heap_flags(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    unsafe { device.CreateHeap(&raw const desc, &raw mut heap) }
        .context("Failed to create texture heap")?;
    heap.context("CreateHeap returned null")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_kinds_never_share_a_size_class() {
        assert_ne!(
            HeapKind::Sampled.class_id(),
            HeapKind::RenderTarget.class_id()
        );
        assert_ne!(
            HeapKind::Sampled.heap_flags(),
            HeapKind::RenderTarget.heap_flags()
        );
    }
}
