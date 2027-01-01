//! Placement heaps for equal-requirement optimal-tiling images;
//! `bufferImageGranularity` does not apply.

use super::sys;
use crate::backend::slot_heaps::{AcquireOutcome, Placement, SlotHeaps};
pub(super) use crate::backend::slot_heaps::{ClassKey, Slot};
use crate::sync::MutexExt;
use anyhow::Result;
use std::sync::Mutex;

pub(super) struct ImageHeaps {
    heaps: Mutex<SlotHeaps<sys::DeviceMemory>>,
}

impl ImageHeaps {
    pub(super) fn new(retained_budget: u64) -> Self {
        Self {
            heaps: Mutex::new(SlotHeaps::new(retained_budget)),
        }
    }

    pub(super) fn acquire(
        &self,
        key: ClassKey,
        mut allocate: impl FnMut(u64) -> Result<sys::DeviceMemory>,
    ) -> Result<Placement<sys::DeviceMemory>> {
        // Reserve under the lock, allocate outside it (see slot_heaps).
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
            match allocate(bytes) {
                Ok(memory) => {
                    return Ok(reservation.commit(&mut self.heaps.lock_unpoisoned(), memory));
                }
                Err(error) => {
                    if !reservation.shrink() {
                        reservation.cancel(&mut self.heaps.lock_unpoisoned());
                        return Err(error);
                    }
                }
            }
        }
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
