//! Memory mapping with `vkMapMemory2` / `vkUnmapMemory2` when available
//! (Vulkan 1.4 core or `VK_KHR_map_memory2`), falling back to the legacy
//! `vkMapMemory` / `vkUnmapMemory` on devices that advertise neither
//! (e.g. lavapipe). Extension enablement is gated on advertisement, so
//! command loading must be gated the same way.

use core::ffi::c_void;
use core::ptr;

use vulkane::raw::bindings::{VkDeviceDispatchTable, VkMemoryMapInfo, VkMemoryUnmapInfo};

use crate::backend::vulkan::sys::DeviceMemory;
use crate::backend::vulkan::sys::MemoryMap;
use crate::backend::vulkan::sys::command::required;
use crate::backend::vulkan::sys::device::Device;
use crate::backend::vulkan::sys::error::{RawResult, Result, check};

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
    /// `None` when either command is missing (extension not enabled).
    fn resolve(table: &VkDeviceDispatchTable) -> Option<Self> {
        Some(Self {
            map: required(table.vkMapMemory2, "vkMapMemory2").ok()?,
            unmap: required(table.vkUnmapMemory2, "vkUnmapMemory2").ok()?,
        })
    }
}

pub struct MapMemory2 {
    device: Device,
    fns: Option<Fns>,
}

impl MapMemory2 {
    /// Resolves the commands from the device table. Missing
    /// `vkMapMemory2`/`vkUnmapMemory2` is not an error: mapping then goes
    /// through legacy `vkMapMemory`/`vkUnmapMemory`.
    pub fn new(device: &Device) -> Self {
        Self {
            fns: Fns::resolve(device.table()),
            device: device.clone(),
        }
    }

    /// The pointer is valid until the memory is unmapped or freed.
    pub unsafe fn map_memory2(&self, info: &VkMemoryMapInfo) -> Result<*mut c_void> {
        if let Some(fns) = self.fns {
            let mut data: *mut c_void = ptr::null_mut();
            check(unsafe { (fns.map)(self.device.handle().raw(), info, &raw mut data) })?;
            return Ok(data);
        }
        // Legacy fallback: same memory/offset/size. ngpu never sets map
        // flags (VkMemoryMapInfo.flags is always 0 at call sites).
        unsafe {
            self.device.map_memory(
                DeviceMemory::from_raw(info.memory),
                info.offset,
                info.size,
                MemoryMap::empty(),
            )
        }
    }

    pub unsafe fn unmap_memory2(&self, info: &VkMemoryUnmapInfo) -> Result<()> {
        if let Some(fns) = self.fns {
            return check(unsafe { (fns.unmap)(self.device.handle().raw(), info) });
        }
        unsafe {
            self.device
                .unmap_memory(DeviceMemory::from_raw(info.memory));
        }
        Ok(())
    }
}
