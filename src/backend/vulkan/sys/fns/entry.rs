use core::ffi::{c_char, c_void};

use vulkane::raw::bindings::{
    VkAllocationCallbacks, VkEntryDispatchTable, VkExtensionProperties, VkInstanceCreateInfo,
    VkLayerProperties,
};

use super::super::command::{optional, required};
use super::super::error::{InitError, RawResult};

#[derive(Clone, Copy)]
pub(in crate::backend::vulkan::sys) struct EntryFns {
    pub(in crate::backend::vulkan::sys) create_instance: unsafe extern "system" fn(
        *const VkInstanceCreateInfo,
        *const VkAllocationCallbacks,
        *mut *mut c_void,
    )
        -> RawResult,
    pub(in crate::backend::vulkan::sys) enumerate_instance_extension_properties:
        unsafe extern "system" fn(*const c_char, *mut u32, *mut VkExtensionProperties) -> RawResult,
    pub(in crate::backend::vulkan::sys) enumerate_instance_layer_properties:
        unsafe extern "system" fn(*mut u32, *mut VkLayerProperties) -> RawResult,
    pub(in crate::backend::vulkan::sys) enumerate_instance_version:
        Option<unsafe extern "system" fn(*mut u32) -> RawResult>,
}

impl EntryFns {
    pub(in crate::backend::vulkan::sys) fn resolve(
        table: &VkEntryDispatchTable,
    ) -> Result<Self, InitError> {
        Ok(Self {
            create_instance: required(table.vkCreateInstance, "vkCreateInstance")?,
            enumerate_instance_extension_properties: required(
                table.vkEnumerateInstanceExtensionProperties,
                "vkEnumerateInstanceExtensionProperties",
            )?,
            enumerate_instance_layer_properties: required(
                table.vkEnumerateInstanceLayerProperties,
                "vkEnumerateInstanceLayerProperties",
            )?,
            enumerate_instance_version: optional(table.vkEnumerateInstanceVersion),
        })
    }
}
