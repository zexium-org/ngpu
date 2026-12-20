//! Placement heaps for images with equal memory requirements.
//!
//! Slot bookkeeping lives in [`crate::backend::slot_heaps`]; this module binds it to
//! `VkDeviceMemory` blocks. Blocks hold optimal-tiling images only; `bufferImageGranularity`
//! does not apply.

use super::sys;
pub(super) use crate::backend::slot_heaps::{ClassKey, Slot};
use crate::backend::slot_heaps::{Placement, SlotHeaps};
use crate::sync::MutexExt;
use anyhow::Result;
use std::sync::Mutex;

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
