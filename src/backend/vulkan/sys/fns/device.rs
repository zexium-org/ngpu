use core::ffi::c_void;

use vulkane::raw::bindings::{
    VkAllocationCallbacks, VkBindSparseInfo, VkBufferCopy, VkBufferCreateInfo,
    VkBufferDeviceAddressInfo, VkBufferImageCopy, VkCommandBufferAllocateInfo,
    VkCommandBufferBeginInfo, VkCommandPoolCreateInfo, VkComputePipelineCreateInfo,
    VkCopyDescriptorSet, VkDependencyInfo, VkDescriptorPoolCreateInfo, VkDescriptorSetAllocateInfo,
    VkDescriptorSetLayoutCreateInfo, VkFenceCreateInfo, VkGraphicsPipelineCreateInfo, VkImageCopy,
    VkImageCreateInfo, VkImageLayout, VkImageViewCreateInfo, VkIndexType, VkMemoryAllocateInfo,
    VkMemoryMapInfo, VkMemoryRequirements, VkMemoryUnmapInfo, VkPipelineBindPoint,
    VkPipelineCacheCreateInfo, VkPipelineLayoutCreateInfo, VkPresentInfoKHR, VkQueryPoolCreateInfo,
    VkRect2D, VkRenderingInfo, VkSamplerCreateInfo, VkSemaphoreCreateInfo, VkSemaphoreWaitInfo,
    VkShaderModuleCreateInfo, VkSubmitInfo, VkSubmitInfo2, VkSwapchainCreateInfoKHR, VkViewport,
    VkWriteDescriptorSet,
};
#[cfg(unix)]
use vulkane::raw::bindings::{
    VkBindImageMemoryInfo, VkImageMemoryRequirementsInfo2, VkImageSubresource,
    VkMemoryRequirements2, VkSubresourceLayout,
};

use super::super::error::RawResult;

#[derive(Clone, Copy)]
pub(in crate::backend::vulkan::sys) struct DeviceFns {
    pub(in crate::backend::vulkan::sys) destroy_device:
        unsafe extern "system" fn(*mut c_void, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) get_device_queue:
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void),
    pub(in crate::backend::vulkan::sys) create_buffer: unsafe extern "system" fn(
        *mut c_void,
        *const VkBufferCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(in crate::backend::vulkan::sys) create_command_pool: unsafe extern "system" fn(
        *mut c_void,
        *const VkCommandPoolCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    )
        -> RawResult,
    pub(in crate::backend::vulkan::sys) create_descriptor_pool:
        unsafe extern "system" fn(
            *mut c_void,
            *const VkDescriptorPoolCreateInfo,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    pub(in crate::backend::vulkan::sys) create_descriptor_set_layout:
        unsafe extern "system" fn(
            *mut c_void,
            *const VkDescriptorSetLayoutCreateInfo,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    pub(in crate::backend::vulkan::sys) create_fence: unsafe extern "system" fn(
        *mut c_void,
        *const VkFenceCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(in crate::backend::vulkan::sys) create_image: unsafe extern "system" fn(
        *mut c_void,
        *const VkImageCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(in crate::backend::vulkan::sys) create_image_view: unsafe extern "system" fn(
        *mut c_void,
        *const VkImageViewCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    )
        -> RawResult,
    pub(in crate::backend::vulkan::sys) create_pipeline_cache:
        unsafe extern "system" fn(
            *mut c_void,
            *const VkPipelineCacheCreateInfo,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    pub(in crate::backend::vulkan::sys) create_pipeline_layout:
        unsafe extern "system" fn(
            *mut c_void,
            *const VkPipelineLayoutCreateInfo,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    pub(in crate::backend::vulkan::sys) create_query_pool: unsafe extern "system" fn(
        *mut c_void,
        *const VkQueryPoolCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    )
        -> RawResult,
    pub(in crate::backend::vulkan::sys) create_sampler: unsafe extern "system" fn(
        *mut c_void,
        *const VkSamplerCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    pub(in crate::backend::vulkan::sys) create_semaphore: unsafe extern "system" fn(
        *mut c_void,
        *const VkSemaphoreCreateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    )
        -> RawResult,
    pub(in crate::backend::vulkan::sys) create_shader_module:
        unsafe extern "system" fn(
            *mut c_void,
            *const VkShaderModuleCreateInfo,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    pub(in crate::backend::vulkan::sys) allocate_memory: unsafe extern "system" fn(
        *mut c_void,
        *const VkMemoryAllocateInfo,
        *const VkAllocationCallbacks,
        *mut u64,
    )
        -> RawResult,
    pub(in crate::backend::vulkan::sys) create_graphics_pipelines:
        unsafe extern "system" fn(
            *mut c_void,
            u64,
            u32,
            *const VkGraphicsPipelineCreateInfo,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    pub(in crate::backend::vulkan::sys) create_compute_pipelines:
        unsafe extern "system" fn(
            *mut c_void,
            u64,
            u32,
            *const VkComputePipelineCreateInfo,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    pub(in crate::backend::vulkan::sys) destroy_buffer:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) destroy_command_pool:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) destroy_descriptor_pool:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) destroy_descriptor_set_layout:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) destroy_fence:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) destroy_image:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) destroy_image_view:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) destroy_pipeline:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) destroy_pipeline_cache:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) destroy_pipeline_layout:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) destroy_query_pool:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) destroy_sampler:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) destroy_semaphore:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) destroy_shader_module:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) free_memory:
        unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    pub(in crate::backend::vulkan::sys) allocate_command_buffers:
        unsafe extern "system" fn(
            *mut c_void,
            *const VkCommandBufferAllocateInfo,
            *mut *mut c_void,
        ) -> RawResult,
    pub(in crate::backend::vulkan::sys) allocate_descriptor_sets:
        unsafe extern "system" fn(
            *mut c_void,
            *const VkDescriptorSetAllocateInfo,
            *mut u64,
        ) -> RawResult,
    pub(in crate::backend::vulkan::sys) free_command_buffers:
        unsafe extern "system" fn(*mut c_void, u64, u32, *const *mut c_void),
    pub(in crate::backend::vulkan::sys) bind_buffer_memory:
        unsafe extern "system" fn(*mut c_void, u64, u64, u64) -> RawResult,
    pub(in crate::backend::vulkan::sys) bind_image_memory:
        unsafe extern "system" fn(*mut c_void, u64, u64, u64) -> RawResult,
    #[cfg(unix)]
    pub(in crate::backend::vulkan::sys) bind_image_memory2:
        unsafe extern "system" fn(*mut c_void, u32, *const VkBindImageMemoryInfo) -> RawResult,
    pub(in crate::backend::vulkan::sys) begin_command_buffer:
        unsafe extern "system" fn(*mut c_void, *const VkCommandBufferBeginInfo) -> RawResult,
    pub(in crate::backend::vulkan::sys) end_command_buffer:
        unsafe extern "system" fn(*mut c_void) -> RawResult,
    pub(in crate::backend::vulkan::sys) reset_command_buffer:
        unsafe extern "system" fn(*mut c_void, u32) -> RawResult,
    pub(in crate::backend::vulkan::sys) reset_fences:
        unsafe extern "system" fn(*mut c_void, u32, *const u64) -> RawResult,
    pub(in crate::backend::vulkan::sys) wait_for_fences:
        unsafe extern "system" fn(*mut c_void, u32, *const u64, u32, u64) -> RawResult,
    pub(in crate::backend::vulkan::sys) get_fence_status:
        unsafe extern "system" fn(*mut c_void, u64) -> RawResult,
    pub(in crate::backend::vulkan::sys) device_wait_idle:
        unsafe extern "system" fn(*mut c_void) -> RawResult,
    pub(in crate::backend::vulkan::sys) queue_wait_idle:
        unsafe extern "system" fn(*mut c_void) -> RawResult,
    pub(in crate::backend::vulkan::sys) queue_submit:
        unsafe extern "system" fn(*mut c_void, u32, *const VkSubmitInfo, u64) -> RawResult,
    pub(in crate::backend::vulkan::sys) queue_bind_sparse:
        unsafe extern "system" fn(*mut c_void, u32, *const VkBindSparseInfo, u64) -> RawResult,
    pub(in crate::backend::vulkan::sys) map_memory2: unsafe extern "system" fn(
        *mut c_void,
        *const VkMemoryMapInfo,
        *mut *mut c_void,
    ) -> RawResult,
    pub(in crate::backend::vulkan::sys) unmap_memory2:
        unsafe extern "system" fn(*mut c_void, *const VkMemoryUnmapInfo) -> RawResult,
    pub(in crate::backend::vulkan::sys) get_buffer_memory_requirements:
        unsafe extern "system" fn(*mut c_void, u64, *mut VkMemoryRequirements),
    pub(in crate::backend::vulkan::sys) get_image_memory_requirements:
        unsafe extern "system" fn(*mut c_void, u64, *mut VkMemoryRequirements),
    #[cfg(unix)]
    pub(in crate::backend::vulkan::sys) get_image_memory_requirements2:
        unsafe extern "system" fn(
            *mut c_void,
            *const VkImageMemoryRequirementsInfo2,
            *mut VkMemoryRequirements2,
        ),
    #[cfg(unix)]
    pub(in crate::backend::vulkan::sys) get_image_subresource_layout: unsafe extern "system" fn(
        *mut c_void,
        u64,
        *const VkImageSubresource,
        *mut VkSubresourceLayout,
    ),
    pub(in crate::backend::vulkan::sys) get_buffer_device_address:
        unsafe extern "system" fn(*mut c_void, *const VkBufferDeviceAddressInfo) -> u64,
    pub(in crate::backend::vulkan::sys) get_semaphore_counter_value:
        unsafe extern "system" fn(*mut c_void, u64, *mut u64) -> RawResult,
    pub(in crate::backend::vulkan::sys) wait_semaphores:
        unsafe extern "system" fn(*mut c_void, *const VkSemaphoreWaitInfo, u64) -> RawResult,
    pub(in crate::backend::vulkan::sys) get_pipeline_cache_data:
        unsafe extern "system" fn(*mut c_void, u64, *mut usize, *mut c_void) -> RawResult,
    pub(in crate::backend::vulkan::sys) get_query_pool_results:
        unsafe extern "system" fn(
            *mut c_void,
            u64,
            u32,
            u32,
            usize,
            *mut c_void,
            u64,
            u32,
        ) -> RawResult,
    pub(in crate::backend::vulkan::sys) update_descriptor_sets: unsafe extern "system" fn(
        *mut c_void,
        u32,
        *const VkWriteDescriptorSet,
        u32,
        *const VkCopyDescriptorSet,
    ),
    pub(in crate::backend::vulkan::sys) cmd_bind_descriptor_sets: unsafe extern "system" fn(
        *mut c_void,
        VkPipelineBindPoint,
        u64,
        u32,
        u32,
        *const u64,
        u32,
        *const u32,
    ),
    pub(in crate::backend::vulkan::sys) cmd_bind_index_buffer:
        unsafe extern "system" fn(*mut c_void, u64, u64, VkIndexType),
    pub(in crate::backend::vulkan::sys) cmd_bind_pipeline:
        unsafe extern "system" fn(*mut c_void, VkPipelineBindPoint, u64),
    pub(in crate::backend::vulkan::sys) cmd_bind_vertex_buffers:
        unsafe extern "system" fn(*mut c_void, u32, u32, *const u64, *const u64),
    pub(in crate::backend::vulkan::sys) cmd_copy_buffer:
        unsafe extern "system" fn(*mut c_void, u64, u64, u32, *const VkBufferCopy),
    pub(in crate::backend::vulkan::sys) cmd_copy_buffer_to_image: unsafe extern "system" fn(
        *mut c_void,
        u64,
        u64,
        VkImageLayout,
        u32,
        *const VkBufferImageCopy,
    ),
    pub(in crate::backend::vulkan::sys) cmd_copy_image: unsafe extern "system" fn(
        *mut c_void,
        u64,
        VkImageLayout,
        u64,
        VkImageLayout,
        u32,
        *const VkImageCopy,
    ),
    pub(in crate::backend::vulkan::sys) cmd_copy_image_to_buffer: unsafe extern "system" fn(
        *mut c_void,
        u64,
        VkImageLayout,
        u64,
        u32,
        *const VkBufferImageCopy,
    ),
    pub(in crate::backend::vulkan::sys) cmd_dispatch:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32),
    pub(in crate::backend::vulkan::sys) cmd_dispatch_indirect:
        unsafe extern "system" fn(*mut c_void, u64, u64),
    pub(in crate::backend::vulkan::sys) cmd_draw:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32),
    pub(in crate::backend::vulkan::sys) cmd_draw_indexed:
        unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32),
    pub(in crate::backend::vulkan::sys) cmd_fill_buffer:
        unsafe extern "system" fn(*mut c_void, u64, u64, u64, u32),
    pub(in crate::backend::vulkan::sys) cmd_push_constants:
        unsafe extern "system" fn(*mut c_void, u64, u32, u32, u32, *const c_void),
    pub(in crate::backend::vulkan::sys) cmd_reset_query_pool:
        unsafe extern "system" fn(*mut c_void, u64, u32, u32),
    pub(in crate::backend::vulkan::sys) cmd_set_scissor:
        unsafe extern "system" fn(*mut c_void, u32, u32, *const VkRect2D),
    pub(in crate::backend::vulkan::sys) cmd_set_viewport:
        unsafe extern "system" fn(*mut c_void, u32, u32, *const VkViewport),
    pub(in crate::backend::vulkan::sys) cmd_begin_rendering:
        unsafe extern "system" fn(*mut c_void, *const VkRenderingInfo),
    pub(in crate::backend::vulkan::sys) cmd_end_rendering: unsafe extern "system" fn(*mut c_void),
    pub(in crate::backend::vulkan::sys) cmd_pipeline_barrier2:
        unsafe extern "system" fn(*mut c_void, *const VkDependencyInfo),
    pub(in crate::backend::vulkan::sys) cmd_write_timestamp2:
        unsafe extern "system" fn(*mut c_void, u64, u64, u32),
    pub(in crate::backend::vulkan::sys) queue_submit2:
        unsafe extern "system" fn(*mut c_void, u32, *const VkSubmitInfo2, u64) -> RawResult,
    pub(in crate::backend::vulkan::sys) create_swapchain: Option<
        unsafe extern "system" fn(
            *mut c_void,
            *const VkSwapchainCreateInfoKHR,
            *const VkAllocationCallbacks,
            *mut u64,
        ) -> RawResult,
    >,
    pub(in crate::backend::vulkan::sys) destroy_swapchain:
        Option<unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks)>,
    pub(in crate::backend::vulkan::sys) get_swapchain_images:
        Option<unsafe extern "system" fn(*mut c_void, u64, *mut u32, *mut u64) -> RawResult>,
    pub(in crate::backend::vulkan::sys) acquire_next_image:
        Option<unsafe extern "system" fn(*mut c_void, u64, u64, u64, u64, *mut u32) -> RawResult>,
    pub(in crate::backend::vulkan::sys) queue_present:
        Option<unsafe extern "system" fn(*mut c_void, *const VkPresentInfoKHR) -> RawResult>,
}
