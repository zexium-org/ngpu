use vulkane::raw::bindings::VkDeviceDispatchTable;

use super::super::command::{api_at_least, gated, optional, required};
use super::super::error::InitError;
use super::device::DeviceFns;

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
    pub(in crate::backend::vulkan::sys) fn resolve(
        table: &VkDeviceDispatchTable,
        api_version: u32,
    ) -> Result<Self, InitError> {
        Ok(resolve_device_fns!(table, api_version))
    }
}
