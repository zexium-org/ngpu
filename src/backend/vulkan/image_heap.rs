//! Placement heaps for equal-requirement optimal-tiling images;
//! `bufferImageGranularity` does not apply.

use super::sys;
pub(super) use crate::backend::slot_heaps::{ClassKey, Slot};
use crate::backend::slot_heaps::{Placement, SlotHeaps};
use crate::sync::MutexExt;
use anyhow::Result;
use std::sync::Mutex;

#[derive(Default)]
pub(super) struct ImageHeaps {
    heaps: Mutex<SlotHeaps<sys::DeviceMemory>>,
}

impl ImageHeaps {
    pub(super) fn acquire(
        &self,
        key: ClassKey,
        allocate: impl FnMut(u64) -> Result<sys::DeviceMemory>,
    ) -> Result<Placement<sys::DeviceMemory>> {
        self.heaps.lock_unpoisoned().acquire(key, allocate)
    }

    /// The bound image must be destroyed and its GPU use retired.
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

    /// Every placed image must already be destroyed.
    pub(super) fn destroy_all(&self, device: &sys::Device) {
        let memories = self.heaps.lock_unpoisoned().drain();
        for memory in memories {
            unsafe { device.free_memory(memory) };
        }
    }
}
