//! `VK_EXT_debug_utils`: messenger (instance table) and object naming (device table).

use core::ffi::c_void;
use core::ptr;

use vulkane::raw::bindings::{
    VkAllocationCallbacks, VkDebugUtilsMessengerCreateInfoEXT, VkDebugUtilsObjectNameInfoEXT,
    VkDeviceDispatchTable, VkInstanceDispatchTable,
};

use crate::backend::vulkan::sys::command::required;
use crate::backend::vulkan::sys::device::Device;
use crate::backend::vulkan::sys::error::{Error, InitError, RawResult, Result, check};
use crate::backend::vulkan::sys::handle::DebugUtilsMessenger;
use crate::backend::vulkan::sys::instance::Instance;

/// Instance-level commands.
#[derive(Clone, Copy)]
struct InstanceFns {
    create: unsafe extern "system" fn(
        *mut c_void,
        *const VkDebugUtilsMessengerCreateInfoEXT,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    destroy: unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
}

impl InstanceFns {
    fn resolve(table: &VkInstanceDispatchTable) -> Result<Self, InitError> {
        Ok(Self {
            create: required(
                table.vkCreateDebugUtilsMessengerEXT,
                "vkCreateDebugUtilsMessengerEXT",
            )?,
            destroy: required(
                table.vkDestroyDebugUtilsMessengerEXT,
                "vkDestroyDebugUtilsMessengerEXT",
            )?,
        })
    }
}

/// Device-level commands.
#[derive(Clone, Copy)]
struct DeviceFns {
    set_name:
        unsafe extern "system" fn(*mut c_void, *const VkDebugUtilsObjectNameInfoEXT) -> RawResult,
}

impl DeviceFns {
    fn resolve(table: &VkDeviceDispatchTable) -> Result<Self, InitError> {
        Ok(Self {
            set_name: required(
                table.vkSetDebugUtilsObjectNameEXT,
                "vkSetDebugUtilsObjectNameEXT",
            )?,
        })
    }
}

pub struct DebugUtils {
    instance: Instance,
    instance_fns: InstanceFns,
    device: Option<(Device, DeviceFns)>,
}

impl DebugUtils {
    /// Resolves the messenger commands from `instance`, and the naming command from
    /// `device` when given. Fails when the extension commands are missing.
    pub fn new(instance: &Instance, device: Option<&Device>) -> Result<Self, InitError> {
        let device = match device {
            Some(device) => Some((device.clone(), DeviceFns::resolve(device.table())?)),
            None => None,
        };
        Ok(Self {
            instance_fns: InstanceFns::resolve(instance.table())?,
            instance: instance.clone(),
            device,
        })
    }

    pub unsafe fn create_debug_utils_messenger(
        &self,
        info: &VkDebugUtilsMessengerCreateInfoEXT,
    ) -> Result<DebugUtilsMessenger> {
        let mut raw = 0u64;
        check(unsafe {
            (self.instance_fns.create)(
                self.instance.handle().raw(),
                info,
                ptr::null(),
                &raw mut raw,
            )
        })?;
        Ok(DebugUtilsMessenger::from_raw(raw))
    }

    pub unsafe fn destroy_debug_utils_messenger(&self, messenger: DebugUtilsMessenger) {
        unsafe {
            (self.instance_fns.destroy)(self.instance.handle().raw(), messenger.raw(), ptr::null());
        };
    }

    /// `ERROR_EXTENSION_NOT_PRESENT` when constructed without a device.
    pub unsafe fn set_debug_utils_object_name(
        &self,
        info: &VkDebugUtilsObjectNameInfoEXT,
    ) -> Result<()> {
        let (device, fns) = self
            .device
            .as_ref()
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        check(unsafe { (fns.set_name)(device.handle().raw(), info) })
    }
}
