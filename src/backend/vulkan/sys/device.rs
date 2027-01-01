use core::ptr;
use std::sync::Arc;

use vulkane::raw::bindings::VkDeviceDispatchTable;

use super::command::cast_fn;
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
    /// `handle` is a valid Vulkan 1.4+ device from `instance`.
    pub(super) unsafe fn from_raw_parts(
        library: Library,
        instance: InstanceHandle,
        handle: DeviceHandle,
    ) -> Result<Self, InitError> {
        let mut table = unsafe { library.raw().load_device(instance.raw(), handle.raw()) };
        fill_map_memory2_alias(handle, &mut table);
        let fns = match DeviceFns::resolve(&table) {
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

/// `vkMapMemory2`/`vkUnmapMemory2` are the only required 1.4-core commands.
/// A loader or validation layer older than 1.4 cannot surface the core names
/// through `vkGetDeviceProcAddr` (the instance `apiVersion` is also clamped
/// to the validation layer), even on a 1.4 device such as llvmpipe. The
/// `VK_KHR_map_memory2` aliases are the same commands with identical
/// signatures; the extension is enabled at device creation when advertised
/// so the alias names resolve. The 1.4 device requirement is unchanged.
fn fill_map_memory2_alias(handle: DeviceHandle, table: &mut VkDeviceDispatchTable) {
    if table.vkMapMemory2.is_some() && table.vkUnmapMemory2.is_some() {
        return;
    }
    let Some(get_device_proc_addr) = table.vkGetDeviceProcAddr else {
        return;
    };
    if table.vkMapMemory2.is_none() {
        let alias = unsafe { get_device_proc_addr(handle.raw(), c"vkMapMemory2KHR".as_ptr()) };
        table.vkMapMemory2 = cast_fn(alias);
    }
    if table.vkUnmapMemory2.is_none() {
        let alias = unsafe { get_device_proc_addr(handle.raw(), c"vkUnmapMemory2KHR".as_ptr()) };
        table.vkUnmapMemory2 = cast_fn(alias);
    }
}
