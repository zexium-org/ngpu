//! Device state: raw handle, dispatch table, resolved commands.

use core::ptr;
use std::sync::Arc;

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
    api_version: u32,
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
                api_version,
            }),
        })
    }

    pub const fn handle(&self) -> DeviceHandle {
        self.handle
    }

    /// Negotiated device API version (packed `VK_MAKE_API_VERSION`).
    pub fn api_version(&self) -> u32 {
        self.shared.api_version
    }

    pub(super) fn f(&self) -> &DeviceFns {
        &self.shared.fns
    }

    pub(super) fn table(&self) -> &VkDeviceDispatchTable {
        &self.shared.table
    }
}
