use core::ffi::{c_char, c_void};

#[cfg(unix)]
use vulkane::raw::bindings::{
    VkFormatProperties2, VkImageFormatProperties2, VkPhysicalDeviceImageFormatInfo2,
};

use vulkane::raw::bindings::{
    VkAllocationCallbacks, VkDeviceCreateInfo, VkExtensionProperties, VkFormat,
    VkImageFormatProperties, VkImageTiling, VkImageType, VkInstanceDispatchTable,
    VkPhysicalDeviceFeatures, VkPhysicalDeviceFeatures2, VkPhysicalDeviceMemoryProperties,
    VkPhysicalDeviceProperties, VkPhysicalDeviceProperties2, VkQueueFamilyProperties,
    VkSurfaceCapabilitiesKHR,
};

use super::super::command::{optional, required};
use super::super::error::{InitError, RawResult};
use super::super::reported::RawSurfaceFormat;

#[derive(Clone, Copy)]
pub(in crate::backend::vulkan::sys) struct InstanceFns {
    pub(in crate::backend::vulkan::sys) destroy_instance:
        unsafe extern "system" fn(*mut c_void, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) enumerate_physical_devices:
        unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> RawResult,
    pub(in crate::backend::vulkan::sys) create_device: unsafe extern "system" fn(
        *mut c_void,
        *const VkDeviceCreateInfo,
        *const VkAllocationCallbacks,
        *mut *mut c_void,
    ) -> RawResult,
    pub(in crate::backend::vulkan::sys) get_physical_device_features:
        unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceFeatures),
    pub(in crate::backend::vulkan::sys) get_physical_device_features2:
        unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceFeatures2),
    pub(in crate::backend::vulkan::sys) get_physical_device_properties:
        unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceProperties),
    pub(in crate::backend::vulkan::sys) get_physical_device_properties2:
        unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceProperties2),
    pub(in crate::backend::vulkan::sys) get_physical_device_memory_properties:
        unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceMemoryProperties),
    pub(in crate::backend::vulkan::sys) get_physical_device_queue_family_properties:
        unsafe extern "system" fn(*mut c_void, *mut u32, *mut VkQueueFamilyProperties),
    pub(in crate::backend::vulkan::sys) get_physical_device_image_format_properties:
        unsafe extern "system" fn(
            *mut c_void,
            VkFormat,
            VkImageType,
            VkImageTiling,
            u32,
            u32,
            *mut VkImageFormatProperties,
        ) -> RawResult,
    #[cfg(unix)]
    pub(in crate::backend::vulkan::sys) get_physical_device_format_properties2:
        unsafe extern "system" fn(*mut c_void, VkFormat, *mut VkFormatProperties2),
    #[cfg(unix)]
    pub(in crate::backend::vulkan::sys) get_physical_device_image_format_properties2:
        unsafe extern "system" fn(
            *mut c_void,
            *const VkPhysicalDeviceImageFormatInfo2,
            *mut VkImageFormatProperties2,
        ) -> RawResult,
    pub(in crate::backend::vulkan::sys) enumerate_device_extension_properties:
        unsafe extern "system" fn(
            *mut c_void,
            *const c_char,
            *mut u32,
            *mut VkExtensionProperties,
        ) -> RawResult,
    pub(in crate::backend::vulkan::sys) destroy_surface:
        Option<unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks)>,
    pub(in crate::backend::vulkan::sys) get_physical_device_surface_capabilities: Option<
        unsafe extern "system" fn(*mut c_void, u64, *mut VkSurfaceCapabilitiesKHR) -> RawResult,
    >,
    pub(in crate::backend::vulkan::sys) get_physical_device_surface_formats: Option<
        unsafe extern "system" fn(*mut c_void, u64, *mut u32, *mut RawSurfaceFormat) -> RawResult,
    >,
    pub(in crate::backend::vulkan::sys) get_physical_device_surface_present_modes:
        Option<unsafe extern "system" fn(*mut c_void, u64, *mut u32, *mut i32) -> RawResult>,
    pub(in crate::backend::vulkan::sys) get_physical_device_surface_support:
        Option<unsafe extern "system" fn(*mut c_void, u32, u64, *mut u32) -> RawResult>,
    #[cfg(target_os = "windows")]
    pub(in crate::backend::vulkan::sys) create_win32_surface: Option<
        unsafe extern "system" fn(
            *mut c_void,
            *const vulkane::raw::bindings::VkWin32SurfaceCreateInfoKHR,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    >,
    #[cfg(target_os = "linux")]
    pub(in crate::backend::vulkan::sys) create_wayland_surface: Option<
        unsafe extern "system" fn(
            *mut c_void,
            *const vulkane::raw::bindings::VkWaylandSurfaceCreateInfoKHR,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    >,
    #[cfg(target_os = "android")]
    pub(in crate::backend::vulkan::sys) create_android_surface: Option<
        unsafe extern "system" fn(
            *mut c_void,
            *const vulkane::raw::bindings::VkAndroidSurfaceCreateInfoKHR,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    >,
}

impl InstanceFns {
    pub(in crate::backend::vulkan::sys) fn resolve(
        table: &VkInstanceDispatchTable,
    ) -> Result<Self, InitError> {
        Ok(Self {
            destroy_instance: required(table.vkDestroyInstance, "vkDestroyInstance")?,
            enumerate_physical_devices: required(
                table.vkEnumeratePhysicalDevices,
                "vkEnumeratePhysicalDevices",
            )?,
            create_device: required(table.vkCreateDevice, "vkCreateDevice")?,
            get_physical_device_features: required(
                table.vkGetPhysicalDeviceFeatures,
                "vkGetPhysicalDeviceFeatures",
            )?,
            get_physical_device_features2: required(
                table.vkGetPhysicalDeviceFeatures2,
                "vkGetPhysicalDeviceFeatures2",
            )?,
            get_physical_device_properties: required(
                table.vkGetPhysicalDeviceProperties,
                "vkGetPhysicalDeviceProperties",
            )?,
            get_physical_device_properties2: required(
                table.vkGetPhysicalDeviceProperties2,
                "vkGetPhysicalDeviceProperties2",
            )?,
            get_physical_device_memory_properties: required(
                table.vkGetPhysicalDeviceMemoryProperties,
                "vkGetPhysicalDeviceMemoryProperties",
            )?,
            get_physical_device_queue_family_properties: required(
                table.vkGetPhysicalDeviceQueueFamilyProperties,
                "vkGetPhysicalDeviceQueueFamilyProperties",
            )?,
            get_physical_device_image_format_properties: required(
                table.vkGetPhysicalDeviceImageFormatProperties,
                "vkGetPhysicalDeviceImageFormatProperties",
            )?,
            #[cfg(unix)]
            get_physical_device_format_properties2: required(
                table.vkGetPhysicalDeviceFormatProperties2,
                "vkGetPhysicalDeviceFormatProperties2",
            )?,
            #[cfg(unix)]
            get_physical_device_image_format_properties2: required(
                table.vkGetPhysicalDeviceImageFormatProperties2,
                "vkGetPhysicalDeviceImageFormatProperties2",
            )?,
            enumerate_device_extension_properties: required(
                table.vkEnumerateDeviceExtensionProperties,
                "vkEnumerateDeviceExtensionProperties",
            )?,
            destroy_surface: optional(table.vkDestroySurfaceKHR),
            get_physical_device_surface_capabilities: optional(
                table.vkGetPhysicalDeviceSurfaceCapabilitiesKHR,
            ),
            get_physical_device_surface_formats: optional(
                table.vkGetPhysicalDeviceSurfaceFormatsKHR,
            ),
            get_physical_device_surface_present_modes: optional(
                table.vkGetPhysicalDeviceSurfacePresentModesKHR,
            ),
            get_physical_device_surface_support: optional(
                table.vkGetPhysicalDeviceSurfaceSupportKHR,
            ),
            #[cfg(target_os = "windows")]
            create_win32_surface: optional(table.vkCreateWin32SurfaceKHR),
            #[cfg(target_os = "linux")]
            create_wayland_surface: optional(table.vkCreateWaylandSurfaceKHR),
            #[cfg(target_os = "android")]
            create_android_surface: optional(table.vkCreateAndroidSurfaceKHR),
        })
    }
}
