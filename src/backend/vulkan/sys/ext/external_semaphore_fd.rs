//! `VK_KHR_external_semaphore_fd` commands.

use core::ffi::c_void;

use vulkane::raw::bindings::{VkDeviceDispatchTable, VkImportSemaphoreFdInfoKHR};

use crate::backend::vulkan::sys::command::required;
use crate::backend::vulkan::sys::device::Device;
use crate::backend::vulkan::sys::error::{InitError, RawResult, Result, check};

/// `VK_KHR_external_semaphore_fd` commands.
#[derive(Clone, Copy)]
struct Fns {
    import: unsafe extern "system" fn(*mut c_void, *const VkImportSemaphoreFdInfoKHR) -> RawResult,
}

impl Fns {
    fn resolve(table: &VkDeviceDispatchTable) -> Result<Self, InitError> {
        Ok(Self {
            import: required(table.vkImportSemaphoreFdKHR, "vkImportSemaphoreFdKHR")?,
        })
    }
}

pub struct ExternalSemaphoreFd {
    device: Device,
    fns: Fns,
}

impl ExternalSemaphoreFd {
    /// Resolves the commands from the device table. Fails when the extension commands
    /// are missing (extension not enabled at device creation).
    pub fn new(device: &Device) -> Result<Self, InitError> {
        Ok(Self {
            fns: Fns::resolve(device.table())?,
            device: device.clone(),
        })
    }

    pub unsafe fn import_semaphore_fd(&self, info: &VkImportSemaphoreFdInfoKHR) -> Result<()> {
        check(unsafe { (self.fns.import)(self.device.handle().raw(), info) })
    }
}
