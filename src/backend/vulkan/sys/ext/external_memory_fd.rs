use core::ffi::c_void;

use vulkane::raw::bindings::{VkDeviceDispatchTable, VkMemoryFdPropertiesKHR};

use crate::backend::vulkan::sys::command::required;
use crate::backend::vulkan::sys::device::Device;
use crate::backend::vulkan::sys::error::{InitError, RawResult, Result, check};
use crate::backend::vulkan::sys::flags::ExternalMemoryHandleType;

#[derive(Clone, Copy)]
struct Fns {
    get_props:
        unsafe extern "system" fn(*mut c_void, u32, i32, *mut VkMemoryFdPropertiesKHR) -> RawResult,
}

impl Fns {
    fn resolve(table: &VkDeviceDispatchTable) -> Result<Self, InitError> {
        Ok(Self {
            get_props: required(
                table.vkGetMemoryFdPropertiesKHR,
                "vkGetMemoryFdPropertiesKHR",
            )?,
        })
    }
}

pub struct ExternalMemoryFd {
    device: Device,
    fns: Fns,
}

impl ExternalMemoryFd {
    pub fn new(device: &Device) -> Result<Self, InitError> {
        Ok(Self {
            fns: Fns::resolve(device.table())?,
            device: device.clone(),
        })
    }

    pub unsafe fn get_memory_fd_properties(
        &self,
        handle_type: ExternalMemoryHandleType,
        fd: i32,
        out: &mut VkMemoryFdPropertiesKHR,
    ) -> Result<()> {
        check(unsafe {
            (self.fns.get_props)(self.device.handle().raw(), handle_type.bits(), fd, out)
        })
    }
}
