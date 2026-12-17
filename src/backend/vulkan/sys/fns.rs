//! Dispatch tables resolved at construction (generated from `vk.xml` command signatures).
//!
//! Each field is a function pointer with the facade's own signature. Required commands
//! are verified once, so command wrappers never unwrap an `Option`. Commands of an
//! optional extension, or core in a later API version than negotiated, stay `Option`.

use core::ffi::{c_char, c_void};

use vulkane::raw::bindings::{
    VkAllocationCallbacks, VkBindSparseInfo, VkBufferCopy, VkBufferCreateInfo,
    VkBufferDeviceAddressInfo, VkBufferImageCopy, VkCommandBufferAllocateInfo,
    VkCommandBufferBeginInfo, VkCommandPoolCreateInfo, VkComputePipelineCreateInfo,
    VkCopyDescriptorSet, VkDependencyInfo, VkDescriptorPoolCreateInfo, VkDescriptorSetAllocateInfo,
    VkDescriptorSetLayoutCreateInfo, VkDeviceCreateInfo, VkDeviceDispatchTable,
    VkEntryDispatchTable, VkExtensionProperties, VkFenceCreateInfo, VkFormat,
    VkGraphicsPipelineCreateInfo, VkImageCopy, VkImageCreateInfo, VkImageFormatProperties,
    VkImageLayout, VkImageTiling, VkImageType, VkImageViewCreateInfo, VkIndexType,
    VkInstanceCreateInfo, VkInstanceDispatchTable, VkLayerProperties, VkMemoryAllocateInfo,
    VkMemoryRequirements, VkPhysicalDeviceFeatures, VkPhysicalDeviceFeatures2,
    VkPhysicalDeviceMemoryProperties, VkPhysicalDeviceProperties, VkPhysicalDeviceProperties2,
    VkPipelineBindPoint, VkPipelineCacheCreateInfo, VkPipelineLayoutCreateInfo, VkPresentInfoKHR,
    VkQueryPoolCreateInfo, VkQueueFamilyProperties, VkRect2D, VkRenderingInfo, VkSamplerCreateInfo,
    VkSemaphoreCreateInfo, VkSemaphoreWaitInfo, VkShaderModuleCreateInfo, VkSubmitInfo,
    VkSubmitInfo2, VkSurfaceCapabilitiesKHR, VkSwapchainCreateInfoKHR, VkViewport,
    VkWriteDescriptorSet,
};
#[cfg(unix)]
use vulkane::raw::bindings::{
    VkBindImageMemoryInfo, VkImageMemoryRequirementsInfo2, VkMemoryRequirements2,
};

use super::command::{api_at_least, gated, optional, required};
use super::error::{InitError, RawResult};
use super::reported::RawSurfaceFormat;

/// Entry-level commands (no instance).
#[derive(Clone, Copy)]
pub(super) struct EntryFns {
    pub(super) create_instance: unsafe extern "system" fn(
        *const VkInstanceCreateInfo,
        *const VkAllocationCallbacks,
        *mut *mut c_void,
    ) -> RawResult,
    pub(super) enumerate_instance_extension_properties:
        unsafe extern "system" fn(*const c_char, *mut u32, *mut VkExtensionProperties) -> RawResult,
    pub(super) enumerate_instance_layer_properties:
        unsafe extern "system" fn(*mut u32, *mut VkLayerProperties) -> RawResult,
    pub(super) enumerate_instance_version: Option<unsafe extern "system" fn(*mut u32) -> RawResult>,
}

impl EntryFns {
    pub(super) fn resolve(table: &VkEntryDispatchTable) -> Result<Self, InitError> {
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

/// Instance and physical-device commands.
#[derive(Clone, Copy)]
pub(super) struct InstanceFns {
    pub(super) destroy_instance:
        unsafe extern "system" fn(*mut c_void, *const VkAllocationCallbacks),
    pub(super) enumerate_physical_devices:
        unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> RawResult,
    pub(super) create_device: unsafe extern "system" fn(
        *mut c_void,
        *const VkDeviceCreateInfo,
        *const VkAllocationCallbacks,
        *mut *mut c_void,
    ) -> RawResult,
    pub(super) get_physical_device_features:
        unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceFeatures),
    pub(super) get_physical_device_features2:
        unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceFeatures2),
    pub(super) get_physical_device_properties:
        unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceProperties),
    pub(super) get_physical_device_properties2:
        unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceProperties2),
    pub(super) get_physical_device_memory_properties:
        unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceMemoryProperties),
    pub(super) get_physical_device_queue_family_properties:
        unsafe extern "system" fn(*mut c_void, *mut u32, *mut VkQueueFamilyProperties),
    pub(super) get_physical_device_image_format_properties: unsafe extern "system" fn(
        *mut c_void,
        VkFormat,
        VkImageType,
        VkImageTiling,
        u32,
        u32,
        *mut VkImageFormatProperties,
    )
        -> RawResult,
    pub(super) enumerate_device_extension_properties: unsafe extern "system" fn(
        *mut c_void,
        *const c_char,
        *mut u32,
        *mut VkExtensionProperties,
    ) -> RawResult,
    pub(super) destroy_surface:
        Option<unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks)>,
    pub(super) get_physical_device_surface_capabilities: Option<
        unsafe extern "system" fn(*mut c_void, u64, *mut VkSurfaceCapabilitiesKHR) -> RawResult,
    >,
    pub(super) get_physical_device_surface_formats: Option<
        unsafe extern "system" fn(*mut c_void, u64, *mut u32, *mut RawSurfaceFormat) -> RawResult,
    >,
    pub(super) get_physical_device_surface_present_modes:
        Option<unsafe extern "system" fn(*mut c_void, u64, *mut u32, *mut i32) -> RawResult>,
    #[cfg(target_os = "windows")]
    pub(super) create_win32_surface: Option<
        unsafe extern "system" fn(
            *mut c_void,
            *const vulkane::raw::bindings::VkWin32SurfaceCreateInfoKHR,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    >,
    #[cfg(target_os = "linux")]
    pub(super) create_wayland_surface: Option<
        unsafe extern "system" fn(
            *mut c_void,
            *const vulkane::raw::bindings::VkWaylandSurfaceCreateInfoKHR,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    >,
    #[cfg(target_os = "android")]
    pub(super) create_android_surface: Option<
        unsafe extern "system" fn(
            *mut c_void,
            *const vulkane::raw::bindings::VkAndroidSurfaceCreateInfoKHR,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    >,
}

impl InstanceFns {
    pub(super) fn resolve(table: &VkInstanceDispatchTable) -> Result<Self, InitError> {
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
            #[cfg(target_os = "windows")]
            create_win32_surface: optional(table.vkCreateWin32SurfaceKHR),
            #[cfg(target_os = "linux")]
            create_wayland_surface: optional(table.vkCreateWaylandSurfaceKHR),
            #[cfg(target_os = "android")]
            create_android_surface: optional(table.vkCreateAndroidSurfaceKHR),
        })
    }
}

/// Device, queue and command-buffer commands.
#[derive(Clone, Copy)]
pub(super) struct DeviceFns {
    pub(super) destroy_device: unsafe extern "system" fn(*mut c_void, *const VkAllocationCallbacks),
    pub(super) get_device_queue: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void),
    pub(super) create_buffer: unsafe extern "system" fn(
        *mut c_void,
        *const VkBufferCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) create_command_pool: unsafe extern "system" fn(
        *mut c_void,
        *const VkCommandPoolCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) create_descriptor_pool: unsafe extern "system" fn(
        *mut c_void,
        *const VkDescriptorPoolCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) create_descriptor_set_layout: unsafe extern "system" fn(
        *mut c_void,
        *const VkDescriptorSetLayoutCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) create_fence: unsafe extern "system" fn(
        *mut c_void,
        *const VkFenceCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) create_image: unsafe extern "system" fn(
        *mut c_void,
        *const VkImageCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) create_image_view: unsafe extern "system" fn(
        *mut c_void,
        *const VkImageViewCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) create_pipeline_cache: unsafe extern "system" fn(
        *mut c_void,
        *const VkPipelineCacheCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) create_pipeline_layout: unsafe extern "system" fn(
        *mut c_void,
        *const VkPipelineLayoutCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) create_query_pool: unsafe extern "system" fn(
        *mut c_void,
        *const VkQueryPoolCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) create_sampler: unsafe extern "system" fn(
        *mut c_void,
        *const VkSamplerCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) create_semaphore: unsafe extern "system" fn(
        *mut c_void,
        *const VkSemaphoreCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) create_shader_module: unsafe extern "system" fn(
        *mut c_void,
        *const VkShaderModuleCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) allocate_memory: unsafe extern "system" fn(
        *mut c_void,
        *const VkMemoryAllocateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) create_graphics_pipelines: unsafe extern "system" fn(
        *mut c_void,
        u64,
        u32,
        *const VkGraphicsPipelineCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) create_compute_pipelines: unsafe extern "system" fn(
        *mut c_void,
        u64,
        u32,
        *const VkComputePipelineCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(super) destroy_buffer:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) destroy_command_pool:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) destroy_descriptor_pool:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) destroy_descriptor_set_layout:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) destroy_fence:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) destroy_image:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) destroy_image_view:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) destroy_pipeline:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) destroy_pipeline_cache:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) destroy_pipeline_layout:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) destroy_query_pool:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) destroy_sampler:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) destroy_semaphore:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) destroy_shader_module:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) free_memory:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(super) allocate_command_buffers: unsafe extern "system" fn(
        *mut c_void,
        *const VkCommandBufferAllocateInfo,
        *mut *mut c_void,
    ) -> RawResult,
    pub(super) allocate_descriptor_sets: unsafe extern "system" fn(
        *mut c_void,
        *const VkDescriptorSetAllocateInfo,
        *mut u64,
    ) -> RawResult,
    pub(super) free_command_buffers:
        unsafe extern "system" fn(*mut c_void, u64, u32, *const *mut c_void),
    pub(super) bind_buffer_memory:
        unsafe extern "system" fn(*mut c_void, u64, u64, u64) -> RawResult,
    pub(super) bind_image_memory:
        unsafe extern "system" fn(*mut c_void, u64, u64, u64) -> RawResult,
    #[cfg(unix)]
    pub(super) bind_image_memory2:
        unsafe extern "system" fn(*mut c_void, u32, *const VkBindImageMemoryInfo) -> RawResult,
    pub(super) begin_command_buffer:
        unsafe extern "system" fn(*mut c_void, *const VkCommandBufferBeginInfo) -> RawResult,
    pub(super) end_command_buffer: unsafe extern "system" fn(*mut c_void) -> RawResult,
    pub(super) reset_command_buffer: unsafe extern "system" fn(*mut c_void, u32) -> RawResult,
    pub(super) reset_fences: unsafe extern "system" fn(*mut c_void, u32, *const u64) -> RawResult,
    pub(super) wait_for_fences:
        unsafe extern "system" fn(*mut c_void, u32, *const u64, u32, u64) -> RawResult,
    pub(super) get_fence_status: unsafe extern "system" fn(*mut c_void, u64) -> RawResult,
    pub(super) device_wait_idle: unsafe extern "system" fn(*mut c_void) -> RawResult,
    pub(super) queue_wait_idle: unsafe extern "system" fn(*mut c_void) -> RawResult,
    pub(super) queue_submit:
        unsafe extern "system" fn(*mut c_void, u32, *const VkSubmitInfo, u64) -> RawResult,
    pub(super) queue_bind_sparse:
        unsafe extern "system" fn(*mut c_void, u32, *const VkBindSparseInfo, u64) -> RawResult,
    pub(super) map_memory:
        unsafe extern "system" fn(*mut c_void, u64, u64, u64, u32, *mut *mut c_void) -> RawResult,
    pub(super) unmap_memory: unsafe extern "system" fn(*mut c_void, u64),
    pub(super) get_buffer_memory_requirements:
        unsafe extern "system" fn(*mut c_void, u64, *mut VkMemoryRequirements),
    pub(super) get_image_memory_requirements:
        unsafe extern "system" fn(*mut c_void, u64, *mut VkMemoryRequirements),
    #[cfg(unix)]
    pub(super) get_image_memory_requirements2: unsafe extern "system" fn(
        *mut c_void,
        *const VkImageMemoryRequirementsInfo2,
        *mut VkMemoryRequirements2,
    ),
    pub(super) get_buffer_device_address:
        unsafe extern "system" fn(*mut c_void, *const VkBufferDeviceAddressInfo) -> u64,
    pub(super) get_semaphore_counter_value:
        unsafe extern "system" fn(*mut c_void, u64, *mut u64) -> RawResult,
    pub(super) wait_semaphores:
        unsafe extern "system" fn(*mut c_void, *const VkSemaphoreWaitInfo, u64) -> RawResult,
    pub(super) get_pipeline_cache_data:
        unsafe extern "system" fn(*mut c_void, u64, *mut usize, *mut c_void) -> RawResult,
    pub(super) get_query_pool_results: unsafe extern "system" fn(
        *mut c_void,
        u64,
        u32,
        u32,
        usize,
        *mut c_void,
        u64,
        u32,
    ) -> RawResult,
    pub(super) update_descriptor_sets: unsafe extern "system" fn(
        *mut c_void,
        u32,
        *const VkWriteDescriptorSet,
        u32,
        *const VkCopyDescriptorSet,
    ),
    pub(super) cmd_bind_descriptor_sets: unsafe extern "system" fn(
        *mut c_void,
        VkPipelineBindPoint,
        u64,
        u32,
        u32,
        *const u64,
        u32,
        *const u32,
    ),
    pub(super) cmd_bind_index_buffer: unsafe extern "system" fn(*mut c_void, u64, u64, VkIndexType),
    pub(super) cmd_bind_pipeline: unsafe extern "system" fn(*mut c_void, VkPipelineBindPoint, u64),
    pub(super) cmd_bind_vertex_buffers:
        unsafe extern "system" fn(*mut c_void, u32, u32, *const u64, *const u64),
    pub(super) cmd_copy_buffer:
        unsafe extern "system" fn(*mut c_void, u64, u64, u32, *const VkBufferCopy),
    pub(super) cmd_copy_buffer_to_image: unsafe extern "system" fn(
        *mut c_void,
        u64,
        u64,
        VkImageLayout,
        u32,
        *const VkBufferImageCopy,
    ),
    pub(super) cmd_copy_image: unsafe extern "system" fn(
        *mut c_void,
        u64,
        VkImageLayout,
        u64,
        VkImageLayout,
        u32,
        *const VkImageCopy,
    ),
    pub(super) cmd_copy_image_to_buffer: unsafe extern "system" fn(
        *mut c_void,
        u64,
        VkImageLayout,
        u64,
        u32,
        *const VkBufferImageCopy,
    ),
    pub(super) cmd_dispatch: unsafe extern "system" fn(*mut c_void, u32, u32, u32),
    pub(super) cmd_dispatch_indirect: unsafe extern "system" fn(*mut c_void, u64, u64),
    pub(super) cmd_draw: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32),
    pub(super) cmd_draw_indexed: unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32),
    pub(super) cmd_fill_buffer: unsafe extern "system" fn(*mut c_void, u64, u64, u64, u32),
    pub(super) cmd_push_constants:
        unsafe extern "system" fn(*mut c_void, u64, u32, u32, u32, *const c_void),
    pub(super) cmd_reset_query_pool: unsafe extern "system" fn(*mut c_void, u64, u32, u32),
    pub(super) cmd_set_scissor: unsafe extern "system" fn(*mut c_void, u32, u32, *const VkRect2D),
    pub(super) cmd_set_viewport:
        unsafe extern "system" fn(*mut c_void, u32, u32, *const VkViewport),
    pub(super) cmd_begin_rendering:
        Option<unsafe extern "system" fn(*mut c_void, *const VkRenderingInfo)>,
    pub(super) cmd_end_rendering: Option<unsafe extern "system" fn(*mut c_void)>,
    pub(super) cmd_pipeline_barrier2:
        Option<unsafe extern "system" fn(*mut c_void, *const VkDependencyInfo)>,
    pub(super) cmd_write_timestamp2: Option<unsafe extern "system" fn(*mut c_void, u64, u64, u32)>,
    pub(super) queue_submit2:
        Option<unsafe extern "system" fn(*mut c_void, u32, *const VkSubmitInfo2, u64) -> RawResult>,
    pub(super) create_swapchain: Option<
        unsafe extern "system" fn(
            *mut c_void,
            *const VkSwapchainCreateInfoKHR,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    >,
    pub(super) destroy_swapchain:
        Option<unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks)>,
    pub(super) get_swapchain_images:
        Option<unsafe extern "system" fn(*mut c_void, u64, *mut u32, *mut u64) -> RawResult>,
    pub(super) acquire_next_image:
        Option<unsafe extern "system" fn(*mut c_void, u64, u64, u64, u64, *mut u32) -> RawResult>,
    pub(super) queue_present:
        Option<unsafe extern "system" fn(*mut c_void, *const VkPresentInfoKHR) -> RawResult>,
}

macro_rules! resolve_device_fns {
    ($table:expr, $api_version:expr) => {
        Self {
            destroy_device: required($table.vkDestroyDevice, "vkDestroyDevice")?,
            get_device_queue: required($table.vkGetDeviceQueue, "vkGetDeviceQueue")?,
            create_buffer: required($table.vkCreateBuffer, "vkCreateBuffer")?,
            create_command_pool: required($table.vkCreateCommandPool, "vkCreateCommandPool")?,
            create_descriptor_pool: required(
                $table.vkCreateDescriptorPool,
                "vkCreateDescriptorPool",
            )?,
            create_descriptor_set_layout: required(
                $table.vkCreateDescriptorSetLayout,
                "vkCreateDescriptorSetLayout",
            )?,
            create_fence: required($table.vkCreateFence, "vkCreateFence")?,
            create_image: required($table.vkCreateImage, "vkCreateImage")?,
            create_image_view: required($table.vkCreateImageView, "vkCreateImageView")?,
            create_pipeline_cache: required($table.vkCreatePipelineCache, "vkCreatePipelineCache")?,
            create_pipeline_layout: required(
                $table.vkCreatePipelineLayout,
                "vkCreatePipelineLayout",
            )?,
            create_query_pool: required($table.vkCreateQueryPool, "vkCreateQueryPool")?,
            create_sampler: required($table.vkCreateSampler, "vkCreateSampler")?,
            create_semaphore: required($table.vkCreateSemaphore, "vkCreateSemaphore")?,
            create_shader_module: required($table.vkCreateShaderModule, "vkCreateShaderModule")?,
            allocate_memory: required($table.vkAllocateMemory, "vkAllocateMemory")?,
            create_graphics_pipelines: required(
                $table.vkCreateGraphicsPipelines,
                "vkCreateGraphicsPipelines",
            )?,
            create_compute_pipelines: required(
                $table.vkCreateComputePipelines,
                "vkCreateComputePipelines",
            )?,
            destroy_buffer: required($table.vkDestroyBuffer, "vkDestroyBuffer")?,
            destroy_command_pool: required($table.vkDestroyCommandPool, "vkDestroyCommandPool")?,
            destroy_descriptor_pool: required(
                $table.vkDestroyDescriptorPool,
                "vkDestroyDescriptorPool",
            )?,
            destroy_descriptor_set_layout: required(
                $table.vkDestroyDescriptorSetLayout,
                "vkDestroyDescriptorSetLayout",
            )?,
            destroy_fence: required($table.vkDestroyFence, "vkDestroyFence")?,
            destroy_image: required($table.vkDestroyImage, "vkDestroyImage")?,
            destroy_image_view: required($table.vkDestroyImageView, "vkDestroyImageView")?,
            destroy_pipeline: required($table.vkDestroyPipeline, "vkDestroyPipeline")?,
            destroy_pipeline_cache: required(
                $table.vkDestroyPipelineCache,
                "vkDestroyPipelineCache",
            )?,
            destroy_pipeline_layout: required(
                $table.vkDestroyPipelineLayout,
                "vkDestroyPipelineLayout",
            )?,
            destroy_query_pool: required($table.vkDestroyQueryPool, "vkDestroyQueryPool")?,
            destroy_sampler: required($table.vkDestroySampler, "vkDestroySampler")?,
            destroy_semaphore: required($table.vkDestroySemaphore, "vkDestroySemaphore")?,
            destroy_shader_module: required($table.vkDestroyShaderModule, "vkDestroyShaderModule")?,
            free_memory: required($table.vkFreeMemory, "vkFreeMemory")?,
            allocate_command_buffers: required(
                $table.vkAllocateCommandBuffers,
                "vkAllocateCommandBuffers",
            )?,
            allocate_descriptor_sets: required(
                $table.vkAllocateDescriptorSets,
                "vkAllocateDescriptorSets",
            )?,
            free_command_buffers: required($table.vkFreeCommandBuffers, "vkFreeCommandBuffers")?,
            bind_buffer_memory: required($table.vkBindBufferMemory, "vkBindBufferMemory")?,
            bind_image_memory: required($table.vkBindImageMemory, "vkBindImageMemory")?,
            #[cfg(unix)]
            bind_image_memory2: required($table.vkBindImageMemory2, "vkBindImageMemory2")?,
            begin_command_buffer: required($table.vkBeginCommandBuffer, "vkBeginCommandBuffer")?,
            end_command_buffer: required($table.vkEndCommandBuffer, "vkEndCommandBuffer")?,
            reset_command_buffer: required($table.vkResetCommandBuffer, "vkResetCommandBuffer")?,
            reset_fences: required($table.vkResetFences, "vkResetFences")?,
            wait_for_fences: required($table.vkWaitForFences, "vkWaitForFences")?,
            get_fence_status: required($table.vkGetFenceStatus, "vkGetFenceStatus")?,
            device_wait_idle: required($table.vkDeviceWaitIdle, "vkDeviceWaitIdle")?,
            queue_wait_idle: required($table.vkQueueWaitIdle, "vkQueueWaitIdle")?,
            queue_submit: required($table.vkQueueSubmit, "vkQueueSubmit")?,
            queue_bind_sparse: required($table.vkQueueBindSparse, "vkQueueBindSparse")?,
            map_memory: required($table.vkMapMemory, "vkMapMemory")?,
            unmap_memory: required($table.vkUnmapMemory, "vkUnmapMemory")?,
            get_buffer_memory_requirements: required(
                $table.vkGetBufferMemoryRequirements,
                "vkGetBufferMemoryRequirements",
            )?,
            get_image_memory_requirements: required(
                $table.vkGetImageMemoryRequirements,
                "vkGetImageMemoryRequirements",
            )?,
            #[cfg(unix)]
            get_image_memory_requirements2: required(
                $table.vkGetImageMemoryRequirements2,
                "vkGetImageMemoryRequirements2",
            )?,
            get_buffer_device_address: required(
                $table.vkGetBufferDeviceAddress,
                "vkGetBufferDeviceAddress",
            )?,
            get_semaphore_counter_value: required(
                $table.vkGetSemaphoreCounterValue,
                "vkGetSemaphoreCounterValue",
            )?,
            wait_semaphores: required($table.vkWaitSemaphores, "vkWaitSemaphores")?,
            get_pipeline_cache_data: required(
                $table.vkGetPipelineCacheData,
                "vkGetPipelineCacheData",
            )?,
            get_query_pool_results: required(
                $table.vkGetQueryPoolResults,
                "vkGetQueryPoolResults",
            )?,
            update_descriptor_sets: required(
                $table.vkUpdateDescriptorSets,
                "vkUpdateDescriptorSets",
            )?,
            cmd_bind_descriptor_sets: required(
                $table.vkCmdBindDescriptorSets,
                "vkCmdBindDescriptorSets",
            )?,
            cmd_bind_index_buffer: required($table.vkCmdBindIndexBuffer, "vkCmdBindIndexBuffer")?,
            cmd_bind_pipeline: required($table.vkCmdBindPipeline, "vkCmdBindPipeline")?,
            cmd_bind_vertex_buffers: required(
                $table.vkCmdBindVertexBuffers,
                "vkCmdBindVertexBuffers",
            )?,
            cmd_copy_buffer: required($table.vkCmdCopyBuffer, "vkCmdCopyBuffer")?,
            cmd_copy_buffer_to_image: required(
                $table.vkCmdCopyBufferToImage,
                "vkCmdCopyBufferToImage",
            )?,
            cmd_copy_image: required($table.vkCmdCopyImage, "vkCmdCopyImage")?,
            cmd_copy_image_to_buffer: required(
                $table.vkCmdCopyImageToBuffer,
                "vkCmdCopyImageToBuffer",
            )?,
            cmd_dispatch: required($table.vkCmdDispatch, "vkCmdDispatch")?,
            cmd_dispatch_indirect: required($table.vkCmdDispatchIndirect, "vkCmdDispatchIndirect")?,
            cmd_draw: required($table.vkCmdDraw, "vkCmdDraw")?,
            cmd_draw_indexed: required($table.vkCmdDrawIndexed, "vkCmdDrawIndexed")?,
            cmd_fill_buffer: required($table.vkCmdFillBuffer, "vkCmdFillBuffer")?,
            cmd_push_constants: required($table.vkCmdPushConstants, "vkCmdPushConstants")?,
            cmd_reset_query_pool: required($table.vkCmdResetQueryPool, "vkCmdResetQueryPool")?,
            cmd_set_scissor: required($table.vkCmdSetScissor, "vkCmdSetScissor")?,
            cmd_set_viewport: required($table.vkCmdSetViewport, "vkCmdSetViewport")?,
            cmd_begin_rendering: gated(
                $table.vkCmdBeginRendering,
                "vkCmdBeginRendering",
                api_at_least($api_version, 1, 3),
            )?,
            cmd_end_rendering: gated(
                $table.vkCmdEndRendering,
                "vkCmdEndRendering",
                api_at_least($api_version, 1, 3),
            )?,
            cmd_pipeline_barrier2: gated(
                $table.vkCmdPipelineBarrier2,
                "vkCmdPipelineBarrier2",
                api_at_least($api_version, 1, 3),
            )?,
            cmd_write_timestamp2: gated(
                $table.vkCmdWriteTimestamp2,
                "vkCmdWriteTimestamp2",
                api_at_least($api_version, 1, 3),
            )?,
            queue_submit2: gated(
                $table.vkQueueSubmit2,
                "vkQueueSubmit2",
                api_at_least($api_version, 1, 3),
            )?,
            create_swapchain: optional($table.vkCreateSwapchainKHR),
            destroy_swapchain: optional($table.vkDestroySwapchainKHR),
            get_swapchain_images: optional($table.vkGetSwapchainImagesKHR),
            acquire_next_image: optional($table.vkAcquireNextImageKHR),
            queue_present: optional($table.vkQueuePresentKHR),
        }
    };
}

impl DeviceFns {
    pub(super) fn resolve(
        table: &VkDeviceDispatchTable,
        api_version: u32,
    ) -> Result<Self, InitError> {
        Ok(resolve_device_fns!(table, api_version))
    }
}
