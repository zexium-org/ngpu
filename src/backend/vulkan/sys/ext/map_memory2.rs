//! Memory mapping with `vkMapMemory2` / `vkUnmapMemory2` (Vulkan 1.4 core names; the `KHR` aliases are not used).

use core::ffi::c_void;
use core::ptr;

use vulkane::raw::bindings::{VkDeviceDispatchTable, VkMemoryMapInfo, VkMemoryUnmapInfo};

use crate::backend::vulkan::sys::command::required;
use crate::backend::vulkan::sys::device::Device;
use crate::backend::vulkan::sys::error::{InitError, RawResult, Result, check};

/// Memory mapping with `vkMapMemory2` / `vkUnmapMemory2` (Vulkan 1.4 core names; the `KHR` aliases are not used).
#[derive(Clone, Copy)]
struct Fns {
    map: unsafe extern "system" fn(
        *mut c_void,
        *const VkMemoryMapInfo,
        *mut *mut c_void,
    ) -> RawResult,
    unmap: unsafe extern "system" fn(*mut c_void, *const VkMemoryUnmapInfo) -> RawResult,
}

impl Fns {
    fn resolve(table: &VkDeviceDispatchTable) -> Result<Self, InitError> {
        Ok(Self {
            map: required(table.vkMapMemory2, "vkMapMemory2")?,
            unmap: required(table.vkUnmapMemory2, "vkUnmapMemory2")?,
        })
    }
}

pub struct MapMemory2 {
    device: Device,
    fns: Fns,
}

impl MapMemory2 {
    /// Resolves the commands from the device table. Fails when the extension commands
    /// are missing (extension not enabled at device creation).
    pub fn new(device: &Device) -> Result<Self, InitError> {
        Ok(Self {
            fns: Fns::resolve(device.table())?,
            device: device.clone(),
        })
    }

    /// The pointer is valid until the memory is unmapped or freed.
    pub unsafe fn map_memory2(&self, info: &VkMemoryMapInfo) -> Result<*mut c_void> {
        let mut data: *mut c_void = ptr::null_mut();
        check(unsafe { (self.fns.map)(self.device.handle().raw(), info, &raw mut data) })?;
        Ok(data)
    }

    pub unsafe fn unmap_memory2(&self, info: &VkMemoryUnmapInfo) -> Result<()> {
        check(unsafe { (self.fns.unmap)(self.device.handle().raw(), info) })
    }
}
