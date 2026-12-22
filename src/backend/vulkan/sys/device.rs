use core::ptr;
use std::sync::Arc;

use vulkane::raw::bindings::VkDeviceDispatchTable;

use super::error::InitError;
use super::fns::DeviceFns;
use super::handle::{DeviceHandle, InstanceHandle};
use super::library::Library;

pub(super) struct DeviceShared {
    /// Keeps the library alive for the device and every clone.
    #[expect(dead_code, reason = "owns the library for the device lifetime")]
    library: Library,
    table: VkDeviceDispatchTable,
    fns: DeviceFns,
}

/// Clones share the tables. Destruction is explicit; the instance must outlive it.
#[derive(Clone)]
pub struct Device {
    pub(super) handle: DeviceHandle,
    shared: Arc<DeviceShared>,
}

impl Device {
    /// On failure the device is destroyed.
    ///
    /// # Safety
    /// `handle` is a valid device from `instance` at the negotiated `api_version`.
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
}
