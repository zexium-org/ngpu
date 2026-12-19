//! Device state: raw handle, dispatch table, resolved commands.

use core::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use vulkane::raw::bindings::VkDeviceDispatchTable;

use super::error::InitError;
use super::fns::DeviceFns;
use super::handle::{DeviceHandle, InstanceHandle};
use super::library::Library;

pub(super) struct DeviceShared {
    /// Keeps the loaded library alive for the device and every clone.
    #[expect(dead_code, reason = "owns the library for the device lifetime")]
    library: Library,
    table: VkDeviceDispatchTable,
    fns: DeviceFns,
    memory: MemoryAllocationCounter,
}

/// `vkAllocateMemory` calls of one device. The Vulkan guarantee for
/// `maxMemoryAllocationCount` is only 4096, so the live count is the figure to watch.
#[derive(Debug, Default)]
pub(super) struct MemoryAllocationCounter {
    total: AtomicU64,
    live: AtomicU64,
}

/// Counter values right after one update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MemoryAllocationCount {
    /// Successful allocations since device creation.
    total: u64,
    /// Allocations not yet freed.
    live: u64,
}

impl MemoryAllocationCounter {
    fn record_allocate(&self) -> MemoryAllocationCount {
        MemoryAllocationCount {
            total: self.total.fetch_add(1, Ordering::Relaxed).saturating_add(1),
            live: self.live.fetch_add(1, Ordering::Relaxed).saturating_add(1),
        }
    }

    /// Every memory freed through [`Device::free_memory`] was allocated through
    /// [`Device::allocate_memory`], so `live` never underflows.
    fn record_free(&self) -> MemoryAllocationCount {
        MemoryAllocationCount {
            total: self.total.load(Ordering::Relaxed),
            live: self.live.fetch_sub(1, Ordering::Relaxed).saturating_sub(1),
        }
    }
}

impl MemoryAllocationCount {
    /// Emits a trace event and, with the `tracy` feature, plots both counters.
    fn report(self, event: &'static str) {
        tracing::trace!(
            event,
            total = self.total,
            live = self.live,
            "vulkan memory allocation count"
        );
        #[cfg(feature = "tracy")]
        {
            let plot_value = |value: u64| f64::from(u32::try_from(value).unwrap_or(u32::MAX));
            crate::tracy_plot!("vk.allocate_memory.total", plot_value(self.total));
            crate::tracy_plot!("vk.allocate_memory.live", plot_value(self.live));
        }
    }
}

/// Device with its dispatch tables. Clones share the tables (`ash::Device` equivalent).
/// Destruction is explicit: [`Device::destroy_device`]. The owning instance must outlive
/// the device.
#[derive(Clone)]
pub struct Device {
    pub(super) handle: DeviceHandle,
    shared: Arc<DeviceShared>,
}

impl Device {
    /// Loads the device tables and verifies the commands required for `api_version`
    /// (Vulkan 1.3 commands only from 1.3). On failure the device is destroyed.
    ///
    /// # Safety
    ///
    /// `handle` must be a valid device created from `instance` with the negotiated
    /// `api_version` (the minimum of instance and physical-device version).
    pub(super) unsafe fn from_raw_parts(
        library: Library,
        instance: InstanceHandle,
        handle: DeviceHandle,
        api_version: u32,
    ) -> Result<Self, InitError> {
        let table = unsafe { library.raw().load_device(instance.raw(), handle.raw()) };
        let fns = match DeviceFns::resolve(&table, api_version) {
            Ok(fns) => fns,
            Err(error) => {
                if let Some(destroy) = table.vkDestroyDevice {
                    unsafe { destroy(handle.raw(), ptr::null()) };
                }
                return Err(error);
            }
        };
        Ok(Self {
            handle,
            shared: Arc::new(DeviceShared {
                library,
                table,
                fns,
                memory: MemoryAllocationCounter::default(),
            }),
        })
    }

    pub const fn handle(&self) -> DeviceHandle {
        self.handle
    }

    pub(super) fn f(&self) -> &DeviceFns {
        &self.shared.fns
    }

    pub(super) fn table(&self) -> &VkDeviceDispatchTable {
        &self.shared.table
    }

    /// Counts a successful `vkAllocateMemory`.
    pub(super) fn note_memory_allocated(&self) {
        self.shared
            .memory
            .record_allocate()
            .report("vkAllocateMemory");
    }

    /// Counts a `vkFreeMemory`.
    pub(super) fn note_memory_freed(&self) {
        self.shared.memory.record_free().report("vkFreeMemory");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counter_tracks_total_and_live() {
        let counter = MemoryAllocationCounter::default();
        assert_eq!(
            counter.record_allocate(),
            MemoryAllocationCount { total: 1, live: 1 }
        );
        assert_eq!(
            counter.record_allocate(),
            MemoryAllocationCount { total: 2, live: 2 }
        );
        assert_eq!(
            counter.record_free(),
            MemoryAllocationCount { total: 2, live: 1 }
        );
        assert_eq!(
            counter.record_allocate(),
            MemoryAllocationCount { total: 3, live: 2 }
        );
    }
}
