//! Size-class `ID3D12Heap` blocks for placed 2D textures (bookkeeping in
//! [`crate::backend::slot_heaps`]). Heap tier 1 forbids mixing RT/DS textures with
//! others in one heap, so [`HeapKind`] is part of the size class.

use crate::backend::slot_heaps::{AcquireOutcome, ClassKey, Placement, Slot, SlotHeaps};
use crate::sync::MutexExt;
use anyhow::{Context, Result};
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_HEAP_DESC,
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_UNKNOWN,
    D3D12_RESOURCE_DESC, ID3D12Device10, ID3D12Heap,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HeapKind {
    Sampled,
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

/// Blocks are released with the device.
pub(super) struct TextureHeaps {
    heaps: Mutex<SlotHeaps<ID3D12Heap>>,
}

impl TextureHeaps {
    pub(super) fn new(retained_budget: u64) -> Self {
        Self {
            heaps: Mutex::new(SlotHeaps::new(retained_budget)),
        }
    }

    /// # Errors
    /// No valid allocation info, or the heap block cannot be created.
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
        // Reserve under the lock, CreateHeap outside it: driver allocation
        // must not serialize unrelated texture creation. Oversubscription
        // is signalled only when even a one-slot block fails.
        let outcome = self.heaps.lock_unpoisoned().acquire_or_reserve(key);
        let mut reservation = match outcome {
            AcquireOutcome::Placed(placement) => return Ok(placement),
            AcquireOutcome::Reserve(reservation) => reservation,
        };
        loop {
            let Some(bytes) = reservation.bytes() else {
                reservation.cancel(&mut self.heaps.lock_unpoisoned());
                anyhow::bail!("image heap size overflows");
            };
            match create_heap(device, bytes, info.Alignment, kind) {
                Ok(heap) => {
                    return Ok(reservation.commit(&mut self.heaps.lock_unpoisoned(), heap));
                }
                Err(error) => {
                    if !reservation.shrink() {
                        reservation.cancel(&mut self.heaps.lock_unpoisoned());
                        crate::signal::push_sync_signal(crate::signal::Signal::Oversubscribed {
                            reason: crate::signal::OversubscribedReason::TextureHeap,
                            size_hint: info.SizeInBytes,
                        });
                        return Err(error);
                    }
                }
            }
        }
    }

    /// Resource must already be released and GPU-retired; `None` does nothing.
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
