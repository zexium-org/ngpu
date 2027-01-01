use core::ffi::c_void;
use core::ptr;

use vulkane::raw::bindings::{
    VkBindSparseInfo, VkBufferDeviceAddressInfo, VkCommandBufferBeginInfo,
    VkComputePipelineCreateInfo, VkCopyDescriptorSet, VkGraphicsPipelineCreateInfo,
    VkMemoryMapInfo, VkMemoryRequirements, VkMemoryUnmapInfo, VkPresentInfoKHR,
    VkSemaphoreWaitInfo, VkSubmitInfo, VkSubmitInfo2, VkWriteDescriptorSet,
};
#[cfg(unix)]
use vulkane::raw::bindings::{
    VkImageMemoryRequirementsInfo2, VkImageSubresource, VkMemoryRequirements2, VkSubresourceLayout,
};

use super::super::command::{count, fill_vec, slice_parts};
use super::super::device::Device;
use super::super::error::{Error, RawResult, Result, check};
use super::super::flags::{CommandBufferReset, QueryResult};
use super::super::handle::{
    Buffer, CommandBuffer, Fence, Image, Pipeline, PipelineCache, QueryPool, Queue, Semaphore,
    Swapchain,
};

impl Device {
    pub unsafe fn begin_command_buffer(
        &self,
        command_buffer: CommandBuffer,
        info: &VkCommandBufferBeginInfo,
    ) -> Result<()> {
        check(unsafe { (self.f().begin_command_buffer)(command_buffer.raw(), info) })
    }

    pub unsafe fn end_command_buffer(&self, command_buffer: CommandBuffer) -> Result<()> {
        check(unsafe { (self.f().end_command_buffer)(command_buffer.raw()) })
    }

    pub unsafe fn reset_command_buffer(
        &self,
        command_buffer: CommandBuffer,
        flags: CommandBufferReset,
    ) -> Result<()> {
        check(unsafe { (self.f().reset_command_buffer)(command_buffer.raw(), flags.bits()) })
    }

    pub unsafe fn reset_fences(&self, fences: &[Fence]) -> Result<()> {
        let (data, len) = slice_parts(fences);
        check(unsafe { (self.f().reset_fences)(self.handle.raw(), len, data.cast::<u64>()) })
    }

    /// `Err(TIMEOUT)` when the timeout elapses.
    pub unsafe fn wait_for_fences(
        &self,
        fences: &[Fence],
        wait_all: bool,
        timeout: u64,
    ) -> Result<()> {
        let (data, len) = slice_parts(fences);
        check(unsafe {
            (self.f().wait_for_fences)(
                self.handle.raw(),
                len,
                data.cast::<u64>(),
                u32::from(wait_all),
                timeout,
            )
        })
    }

    /// `Ok(true)` when signalled, `Ok(false)` when not ready.
    pub unsafe fn get_fence_status(&self, fence: Fence) -> Result<bool> {
        let result = unsafe { (self.f().get_fence_status)(self.handle.raw(), fence.raw()) };
        match check(result) {
            Ok(()) => Ok(true),
            Err(Error::NOT_READY) => Ok(false),
            Err(error) => Err(error),
        }
    }

    pub unsafe fn device_wait_idle(&self) -> Result<()> {
        check(unsafe { (self.f().device_wait_idle)(self.handle.raw()) })
    }

    pub unsafe fn queue_wait_idle(&self, queue: Queue) -> Result<()> {
        check(unsafe { (self.f().queue_wait_idle)(queue.raw()) })
    }

    pub unsafe fn queue_submit(
        &self,
        queue: Queue,
        submits: &[VkSubmitInfo],
        fence: Fence,
    ) -> Result<()> {
        let (data, len) = slice_parts(submits);
        check(unsafe { (self.f().queue_submit)(queue.raw(), len, data, fence.raw()) })
    }

    pub unsafe fn queue_submit2(
        &self,
        queue: Queue,
        submits: &[VkSubmitInfo2],
        fence: Fence,
    ) -> Result<()> {
        let (data, len) = slice_parts(submits);
        check(unsafe { (self.f().queue_submit2)(queue.raw(), len, data, fence.raw()) })
    }

    pub unsafe fn queue_bind_sparse(
        &self,
        queue: Queue,
        infos: &[VkBindSparseInfo],
        fence: Fence,
    ) -> Result<()> {
        let (data, len) = slice_parts(infos);
        check(unsafe { (self.f().queue_bind_sparse)(queue.raw(), len, data, fence.raw()) })
    }

    /// Pointer valid until unmapped or freed.
    pub unsafe fn map_memory2(&self, info: &VkMemoryMapInfo) -> Result<*mut c_void> {
        let mut data: *mut c_void = ptr::null_mut();
        check(unsafe { (self.f().map_memory2)(self.handle.raw(), info, &raw mut data) })?;
        Ok(data)
    }

    pub unsafe fn unmap_memory2(&self, info: &VkMemoryUnmapInfo) -> Result<()> {
        check(unsafe { (self.f().unmap_memory2)(self.handle.raw(), info) })
    }

    pub unsafe fn get_buffer_memory_requirements(&self, buffer: Buffer) -> VkMemoryRequirements {
        let mut out = VkMemoryRequirements::default();
        unsafe {
            (self.f().get_buffer_memory_requirements)(
                self.handle.raw(),
                buffer.raw(),
                &raw mut out,
            );
        };
        out
    }

    pub unsafe fn get_image_memory_requirements(&self, image: Image) -> VkMemoryRequirements {
        let mut out = VkMemoryRequirements::default();
        unsafe {
            (self.f().get_image_memory_requirements)(self.handle.raw(), image.raw(), &raw mut out);
        };
        out
    }

    #[cfg(unix)]
    pub unsafe fn get_image_memory_requirements2(
        &self,
        info: &VkImageMemoryRequirementsInfo2,
        out: &mut VkMemoryRequirements2,
    ) {
        unsafe { (self.f().get_image_memory_requirements2)(self.handle.raw(), info, out) };
    }

    #[cfg(unix)]
    pub unsafe fn get_image_subresource_layout(
        &self,
        image: Image,
        subresource: &VkImageSubresource,
    ) -> VkSubresourceLayout {
        let mut out = VkSubresourceLayout::default();
        unsafe {
            (self.f().get_image_subresource_layout)(
                self.handle.raw(),
                image.raw(),
                subresource,
                &raw mut out,
            );
        };
        out
    }

    pub unsafe fn get_buffer_device_address(&self, info: &VkBufferDeviceAddressInfo) -> u64 {
        unsafe { (self.f().get_buffer_device_address)(self.handle.raw(), info) }
    }

    pub unsafe fn get_semaphore_counter_value(&self, semaphore: Semaphore) -> Result<u64> {
        let mut value = 0u64;
        check(unsafe {
            (self.f().get_semaphore_counter_value)(
                self.handle.raw(),
                semaphore.raw(),
                &raw mut value,
            )
        })?;
        Ok(value)
    }

    pub unsafe fn wait_semaphores(&self, info: &VkSemaphoreWaitInfo, timeout: u64) -> Result<()> {
        check(unsafe { (self.f().wait_semaphores)(self.handle.raw(), info, timeout) })
    }

    pub unsafe fn get_pipeline_cache_data(&self, cache: PipelineCache) -> Result<Vec<u8>> {
        loop {
            let mut size = 0usize;
            check(unsafe {
                (self.f().get_pipeline_cache_data)(
                    self.handle.raw(),
                    cache.raw(),
                    &raw mut size,
                    ptr::null_mut(),
                )
            })?;
            let mut data = vec![0u8; size];
            let result = unsafe {
                (self.f().get_pipeline_cache_data)(
                    self.handle.raw(),
                    cache.raw(),
                    &raw mut size,
                    data.as_mut_ptr().cast::<c_void>(),
                )
            };
            if result == RawResult::INCOMPLETE {
                continue;
            }
            check(result)?;
            data.truncate(size);
            return Ok(data);
        }
    }

    /// Tightly packed results of type `T` (`u32` or `u64`).
    pub unsafe fn get_query_pool_results<T: bytemuck::Pod>(
        &self,
        pool: QueryPool,
        first_query: u32,
        data: &mut [T],
        flags: QueryResult,
    ) -> Result<()> {
        let queries = count(data.len())?;
        check(unsafe {
            (self.f().get_query_pool_results)(
                self.handle.raw(),
                pool.raw(),
                first_query,
                queries,
                core::mem::size_of_val(data),
                data.as_mut_ptr().cast::<c_void>(),
                size_of::<T>() as u64,
                flags.bits(),
            )
        })
    }

    pub unsafe fn update_descriptor_sets(
        &self,
        writes: &[VkWriteDescriptorSet],
        copies: &[VkCopyDescriptorSet],
    ) {
        let (write_data, write_len) = slice_parts(writes);
        let (copy_data, copy_len) = slice_parts(copies);
        unsafe {
            (self.f().update_descriptor_sets)(
                self.handle.raw(),
                write_len,
                write_data,
                copy_len,
                copy_data,
            );
        };
    }

    /// On failure, handles created so far return with the error.
    pub unsafe fn create_graphics_pipelines(
        &self,
        cache: PipelineCache,
        infos: &[VkGraphicsPipelineCreateInfo],
    ) -> Result<Vec<Pipeline>, (Vec<Pipeline>, Error)> {
        let len = count(infos.len()).map_err(|error| (Vec::new(), error))?;
        let mut pipelines = vec![Pipeline::NULL; infos.len()];
        let result = unsafe {
            (self.f().create_graphics_pipelines)(
                self.handle.raw(),
                cache.raw(),
                len,
                infos.as_ptr(),
                ptr::null(),
                pipelines.as_mut_ptr().cast::<u64>(),
            )
        };
        match check(result) {
            Ok(()) => Ok(pipelines),
            Err(error) => Err((pipelines, error)),
        }
    }

    pub unsafe fn create_compute_pipelines(
        &self,
        cache: PipelineCache,
        infos: &[VkComputePipelineCreateInfo],
    ) -> Result<Vec<Pipeline>, (Vec<Pipeline>, Error)> {
        let len = count(infos.len()).map_err(|error| (Vec::new(), error))?;
        let mut pipelines = vec![Pipeline::NULL; infos.len()];
        let result = unsafe {
            (self.f().create_compute_pipelines)(
                self.handle.raw(),
                cache.raw(),
                len,
                infos.as_ptr(),
                ptr::null(),
                pipelines.as_mut_ptr().cast::<u64>(),
            )
        };
        match check(result) {
            Ok(()) => Ok(pipelines),
            Err(error) => Err((pipelines, error)),
        }
    }

    pub unsafe fn get_swapchain_images(&self, swapchain: Swapchain) -> Result<Vec<Image>> {
        let f = self
            .f()
            .get_swapchain_images
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        unsafe {
            fill_vec::<Image>(|total, data| {
                f(
                    self.handle.raw(),
                    swapchain.raw(),
                    total,
                    data.cast::<u64>(),
                )
            })
        }
    }

    /// `Ok((image_index, suboptimal))`.
    pub unsafe fn acquire_next_image(
        &self,
        swapchain: Swapchain,
        timeout: u64,
        semaphore: Semaphore,
        fence: Fence,
    ) -> Result<(u32, bool)> {
        let f = self
            .f()
            .acquire_next_image
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        let mut index = 0u32;
        let result = unsafe {
            f(
                self.handle.raw(),
                swapchain.raw(),
                timeout,
                semaphore.raw(),
                fence.raw(),
                &raw mut index,
            )
        };
        match check(result) {
            Ok(()) => Ok((index, false)),
            Err(Error::SUBOPTIMAL_KHR) => Ok((index, true)),
            Err(error) => Err(error),
        }
    }

    /// `Ok(suboptimal)`.
    pub unsafe fn queue_present(&self, queue: Queue, info: &VkPresentInfoKHR) -> Result<bool> {
        let f = self
            .f()
            .queue_present
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        match check(unsafe { f(queue.raw(), info) }) {
            Ok(()) => Ok(false),
            Err(Error::SUBOPTIMAL_KHR) => Ok(true),
            Err(error) => Err(error),
        }
    }
}
