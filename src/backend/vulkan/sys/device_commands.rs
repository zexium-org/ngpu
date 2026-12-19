//! Command wrappers of ``Device`` (names follow `ash`).
//!
//! Invariants referenced by the `SAFETY` comments:
//!
//! - I1: every function pointer was resolved from the dispatch table at construction and
//!   has the signature of its `vk.xml` command (`command::required`).
//! - I2: every pointer argument is derived from a live reference or slice that outlives
//!   the call; counts never exceed the slice length (`slice_parts`, `count`).
//! - I3: handle validity, external synchronisation, and the lifetime of pointers embedded
//!   in the passed structures are the caller's obligations, stated by the `unsafe fn`
//!   contract of each wrapper. The allocator is always null.
//!
//! Commands that may be absent (extension not enabled, or core of a later API version)
//! return `ERROR_EXTENSION_NOT_PRESENT` / `ERROR_FEATURE_NOT_PRESENT`.

use core::ffi::c_void;
use core::ptr;

#[cfg(unix)]
use vulkane::raw::bindings::{
    VkBindImageMemoryInfo, VkImageMemoryRequirementsInfo2, VkMemoryRequirements2,
};
use vulkane::raw::bindings::{
    VkBindSparseInfo, VkBufferCopy, VkBufferCreateInfo, VkBufferDeviceAddressInfo,
    VkBufferImageCopy, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo,
    VkCommandPoolCreateInfo, VkComputePipelineCreateInfo, VkCopyDescriptorSet, VkDependencyInfo,
    VkDescriptorPoolCreateInfo, VkDescriptorSetAllocateInfo, VkDescriptorSetLayoutCreateInfo,
    VkFenceCreateInfo, VkGraphicsPipelineCreateInfo, VkImageCopy, VkImageCreateInfo, VkImageLayout,
    VkImageViewCreateInfo, VkIndexType, VkMemoryAllocateInfo, VkMemoryRequirements,
    VkPipelineBindPoint, VkPipelineCacheCreateInfo, VkPipelineLayoutCreateInfo, VkPresentInfoKHR,
    VkQueryPoolCreateInfo, VkRect2D, VkRenderingInfo, VkSamplerCreateInfo, VkSemaphoreCreateInfo,
    VkSemaphoreWaitInfo, VkShaderModuleCreateInfo, VkSubmitInfo, VkSubmitInfo2,
    VkSwapchainCreateInfoKHR, VkViewport, VkWriteDescriptorSet,
};

use super::command::{count, fill_vec, slice_parts};
use super::device::Device;
use super::error::{Error, RawResult, Result, check};
use super::flags::{CommandBufferReset, MemoryMap, PipelineStageFlags2, QueryResult, ShaderStage};
use super::handle::{
    Buffer, CommandBuffer, CommandPool, DescriptorPool, DescriptorSet, DescriptorSetLayout,
    DeviceMemory, Fence, Image, ImageView, Pipeline, PipelineCache, PipelineLayout, QueryPool,
    Queue, Sampler, Semaphore, ShaderModule, Swapchain,
};

impl Device {
    /// Creates an object from `info`; allocator is null.
    pub unsafe fn create_buffer(&self, info: &VkBufferCreateInfo) -> Result<Buffer> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_buffer)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(Buffer::from_raw(raw))
    }

    /// Creates an object from `info`; allocator is null.
    pub unsafe fn create_command_pool(
        &self,
        info: &VkCommandPoolCreateInfo,
    ) -> Result<CommandPool> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_command_pool)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(CommandPool::from_raw(raw))
    }

    /// Creates an object from `info`; allocator is null.
    pub unsafe fn create_descriptor_pool(
        &self,
        info: &VkDescriptorPoolCreateInfo,
    ) -> Result<DescriptorPool> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_descriptor_pool)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(DescriptorPool::from_raw(raw))
    }

    /// Creates an object from `info`; allocator is null.
    pub unsafe fn create_descriptor_set_layout(
        &self,
        info: &VkDescriptorSetLayoutCreateInfo,
    ) -> Result<DescriptorSetLayout> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_descriptor_set_layout)(
                self.handle.raw(),
                info,
                ptr::null(),
                &raw mut raw,
            )
        })?;
        Ok(DescriptorSetLayout::from_raw(raw))
    }

    /// Creates an object from `info`; allocator is null.
    pub unsafe fn create_fence(&self, info: &VkFenceCreateInfo) -> Result<Fence> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_fence)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(Fence::from_raw(raw))
    }

    /// Creates an object from `info`; allocator is null.
    pub unsafe fn create_image(&self, info: &VkImageCreateInfo) -> Result<Image> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_image)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(Image::from_raw(raw))
    }

    /// Creates an object from `info`; allocator is null.
    pub unsafe fn create_image_view(&self, info: &VkImageViewCreateInfo) -> Result<ImageView> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_image_view)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(ImageView::from_raw(raw))
    }

    /// Creates an object from `info`; allocator is null.
    pub unsafe fn create_pipeline_cache(
        &self,
        info: &VkPipelineCacheCreateInfo,
    ) -> Result<PipelineCache> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_pipeline_cache)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(PipelineCache::from_raw(raw))
    }

    /// Creates an object from `info`; allocator is null.
    pub unsafe fn create_pipeline_layout(
        &self,
        info: &VkPipelineLayoutCreateInfo,
    ) -> Result<PipelineLayout> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_pipeline_layout)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(PipelineLayout::from_raw(raw))
    }

    /// Creates an object from `info`; allocator is null.
    pub unsafe fn create_query_pool(&self, info: &VkQueryPoolCreateInfo) -> Result<QueryPool> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_query_pool)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(QueryPool::from_raw(raw))
    }

    /// Creates an object from `info`; allocator is null.
    pub unsafe fn create_sampler(&self, info: &VkSamplerCreateInfo) -> Result<Sampler> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_sampler)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(Sampler::from_raw(raw))
    }

    /// Creates an object from `info`; allocator is null.
    pub unsafe fn create_semaphore(&self, info: &VkSemaphoreCreateInfo) -> Result<Semaphore> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_semaphore)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(Semaphore::from_raw(raw))
    }

    /// Creates an object from `info`; allocator is null.
    pub unsafe fn create_shader_module(
        &self,
        info: &VkShaderModuleCreateInfo,
    ) -> Result<ShaderModule> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_shader_module)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(ShaderModule::from_raw(raw))
    }

    /// Creates an object from `info`; allocator is null.
    pub unsafe fn allocate_memory(&self, info: &VkMemoryAllocateInfo) -> Result<DeviceMemory> {
        let _zone = crate::tracy_zone!("vk.allocate_memory");
        let mut raw = 0u64;
        check(unsafe {
            (self.f().allocate_memory)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        self.note_memory_allocated();
        Ok(DeviceMemory::from_raw(raw))
    }

    /// Creates an object from `info`; allocator is null.
    pub unsafe fn create_swapchain(&self, info: &VkSwapchainCreateInfoKHR) -> Result<Swapchain> {
        let f = self
            .f()
            .create_swapchain
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        let mut raw = 0u64;
        check(unsafe { f(self.handle.raw(), info, ptr::null(), &raw mut raw) })?;
        Ok(Swapchain::from_raw(raw))
    }

    /// Destroys `buffer`; allocator is null.
    pub unsafe fn destroy_buffer(&self, buffer: Buffer) {
        unsafe { (self.f().destroy_buffer)(self.handle.raw(), buffer.raw(), ptr::null()) };
    }

    /// Destroys `pool`; allocator is null.
    pub unsafe fn destroy_command_pool(&self, pool: CommandPool) {
        unsafe { (self.f().destroy_command_pool)(self.handle.raw(), pool.raw(), ptr::null()) };
    }

    /// Destroys `pool`; allocator is null.
    pub unsafe fn destroy_descriptor_pool(&self, pool: DescriptorPool) {
        unsafe { (self.f().destroy_descriptor_pool)(self.handle.raw(), pool.raw(), ptr::null()) };
    }

    /// Destroys `layout`; allocator is null.
    pub unsafe fn destroy_descriptor_set_layout(&self, layout: DescriptorSetLayout) {
        unsafe {
            (self.f().destroy_descriptor_set_layout)(self.handle.raw(), layout.raw(), ptr::null());
        };
    }

    /// Destroys `fence`; allocator is null.
    pub unsafe fn destroy_fence(&self, fence: Fence) {
        unsafe { (self.f().destroy_fence)(self.handle.raw(), fence.raw(), ptr::null()) };
    }

    /// Destroys `image`; allocator is null.
    pub unsafe fn destroy_image(&self, image: Image) {
        unsafe { (self.f().destroy_image)(self.handle.raw(), image.raw(), ptr::null()) };
    }

    /// Destroys `image_view`; allocator is null.
    pub unsafe fn destroy_image_view(&self, image_view: ImageView) {
        unsafe { (self.f().destroy_image_view)(self.handle.raw(), image_view.raw(), ptr::null()) };
    }

    /// Destroys `pipeline`; allocator is null.
    pub unsafe fn destroy_pipeline(&self, pipeline: Pipeline) {
        unsafe { (self.f().destroy_pipeline)(self.handle.raw(), pipeline.raw(), ptr::null()) };
    }

    /// Destroys `pipeline_cache`; allocator is null.
    pub unsafe fn destroy_pipeline_cache(&self, pipeline_cache: PipelineCache) {
        unsafe {
            (self.f().destroy_pipeline_cache)(self.handle.raw(), pipeline_cache.raw(), ptr::null());
        };
    }

    /// Destroys `pipeline_layout`; allocator is null.
    pub unsafe fn destroy_pipeline_layout(&self, pipeline_layout: PipelineLayout) {
        unsafe {
            (self.f().destroy_pipeline_layout)(
                self.handle.raw(),
                pipeline_layout.raw(),
                ptr::null(),
            );
        };
    }

    /// Destroys `pool`; allocator is null.
    pub unsafe fn destroy_query_pool(&self, pool: QueryPool) {
        unsafe { (self.f().destroy_query_pool)(self.handle.raw(), pool.raw(), ptr::null()) };
    }

    /// Destroys `sampler`; allocator is null.
    pub unsafe fn destroy_sampler(&self, sampler: Sampler) {
        unsafe { (self.f().destroy_sampler)(self.handle.raw(), sampler.raw(), ptr::null()) };
    }

    /// Destroys `semaphore`; allocator is null.
    pub unsafe fn destroy_semaphore(&self, semaphore: Semaphore) {
        unsafe { (self.f().destroy_semaphore)(self.handle.raw(), semaphore.raw(), ptr::null()) };
    }

    /// Destroys `shader`; allocator is null.
    pub unsafe fn destroy_shader_module(&self, shader: ShaderModule) {
        unsafe { (self.f().destroy_shader_module)(self.handle.raw(), shader.raw(), ptr::null()) };
    }

    /// Destroys `memory`; allocator is null.
    pub unsafe fn free_memory(&self, memory: DeviceMemory) {
        let _zone = crate::tracy_zone!("vk.free_memory");
        unsafe { (self.f().free_memory)(self.handle.raw(), memory.raw(), ptr::null()) };
        self.note_memory_freed();
    }

    /// Destroys `swapchain`; allocator is null.
    pub unsafe fn destroy_swapchain(&self, swapchain: Swapchain) -> Result<()> {
        let f = self
            .f()
            .destroy_swapchain
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        unsafe { f(self.handle.raw(), swapchain.raw(), ptr::null()) };
        Ok(())
    }

    /// Destroys the device. The owning [`Instance`](super::Instance) must outlive this call.
    pub unsafe fn destroy_device(&self) {
        unsafe { (self.f().destroy_device)(self.handle.raw(), ptr::null()) };
    }

    /// Returns queue `queue_index` of `queue_family_index`.
    pub unsafe fn get_device_queue(&self, queue_family_index: u32, queue_index: u32) -> Queue {
        let mut raw: *mut c_void = ptr::null_mut();
        unsafe {
            (self.f().get_device_queue)(
                self.handle.raw(),
                queue_family_index,
                queue_index,
                &raw mut raw,
            );
        };
        Queue::from_raw(raw)
    }

    /// Allocates `info.commandBufferCount` command buffers.
    pub unsafe fn allocate_command_buffers(
        &self,
        info: &VkCommandBufferAllocateInfo,
    ) -> Result<Vec<CommandBuffer>> {
        let mut buffers = vec![CommandBuffer::NULL; info.commandBufferCount as usize];
        check(unsafe {
            (self.f().allocate_command_buffers)(
                self.handle.raw(),
                info,
                buffers.as_mut_ptr().cast::<*mut c_void>(),
            )
        })?;
        Ok(buffers)
    }

    /// Allocates `info.descriptorSetCount` descriptor sets.
    pub unsafe fn allocate_descriptor_sets(
        &self,
        info: &VkDescriptorSetAllocateInfo,
    ) -> Result<Vec<DescriptorSet>> {
        let mut sets = vec![DescriptorSet::NULL; info.descriptorSetCount as usize];
        check(unsafe {
            (self.f().allocate_descriptor_sets)(
                self.handle.raw(),
                info,
                sets.as_mut_ptr().cast::<u64>(),
            )
        })?;
        Ok(sets)
    }

    /// Frees `command_buffers` back to `pool`.
    pub unsafe fn free_command_buffers(
        &self,
        pool: CommandPool,
        command_buffers: &[CommandBuffer],
    ) {
        let (data, len) = slice_parts(command_buffers);
        unsafe {
            (self.f().free_command_buffers)(
                self.handle.raw(),
                pool.raw(),
                len,
                data.cast::<*mut c_void>(),
            );
        };
    }

    pub unsafe fn bind_buffer_memory(
        &self,
        buffer: Buffer,
        memory: DeviceMemory,
        offset: u64,
    ) -> Result<()> {
        check(unsafe {
            (self.f().bind_buffer_memory)(self.handle.raw(), buffer.raw(), memory.raw(), offset)
        })
    }

    pub unsafe fn bind_image_memory(
        &self,
        image: Image,
        memory: DeviceMemory,
        offset: u64,
    ) -> Result<()> {
        check(unsafe {
            (self.f().bind_image_memory)(self.handle.raw(), image.raw(), memory.raw(), offset)
        })
    }

    #[cfg(unix)]
    pub unsafe fn bind_image_memory2(&self, infos: &[VkBindImageMemoryInfo]) -> Result<()> {
        let (data, len) = slice_parts(infos);
        check(unsafe { (self.f().bind_image_memory2)(self.handle.raw(), len, data) })
    }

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

    /// Waits for `fences`. `Err(TIMEOUT)` when the timeout elapses.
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

    /// `vkQueueSubmit2`. Requires Vulkan 1.3.
    pub unsafe fn queue_submit2(
        &self,
        queue: Queue,
        submits: &[VkSubmitInfo2],
        fence: Fence,
    ) -> Result<()> {
        let f = self
            .f()
            .queue_submit2
            .ok_or(Error::ERROR_FEATURE_NOT_PRESENT)?;
        let (data, len) = slice_parts(submits);
        check(unsafe { f(queue.raw(), len, data, fence.raw()) })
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

    /// Maps `memory`. The returned pointer is valid until the memory is unmapped or freed.
    pub unsafe fn map_memory(
        &self,
        memory: DeviceMemory,
        offset: u64,
        size: u64,
        flags: MemoryMap,
    ) -> Result<*mut c_void> {
        let mut data: *mut c_void = ptr::null_mut();
        check(unsafe {
            (self.f().map_memory)(
                self.handle.raw(),
                memory.raw(),
                offset,
                size,
                flags.bits(),
                &raw mut data,
            )
        })?;
        Ok(data)
    }

    pub unsafe fn unmap_memory(&self, memory: DeviceMemory) {
        unsafe { (self.f().unmap_memory)(self.handle.raw(), memory.raw()) };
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

    /// Reads `data.len()` query results of type `T` (`u32` or `u64`), tightly packed.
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

    /// Creates one pipeline per entry of `infos`. On failure the handles created so far
    /// are returned with the error, as in `ash`.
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

    /// Compute counterpart of [`create_graphics_pipelines`](Self::create_graphics_pipelines).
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

    /// Records `cmd_begin_rendering`. Requires Vulkan 1.3; `ERROR_FEATURE_NOT_PRESENT` otherwise.
    pub unsafe fn cmd_begin_rendering(
        &self,
        command_buffer: CommandBuffer,
        info: &VkRenderingInfo,
    ) -> Result<()> {
        let f = self
            .f()
            .cmd_begin_rendering
            .ok_or(Error::ERROR_FEATURE_NOT_PRESENT)?;
        unsafe { f(command_buffer.raw(), info) };
        Ok(())
    }

    /// Records `cmd_end_rendering`. Requires Vulkan 1.3; `ERROR_FEATURE_NOT_PRESENT` otherwise.
    pub unsafe fn cmd_end_rendering(&self, command_buffer: CommandBuffer) -> Result<()> {
        let f = self
            .f()
            .cmd_end_rendering
            .ok_or(Error::ERROR_FEATURE_NOT_PRESENT)?;
        unsafe { f(command_buffer.raw()) };
        Ok(())
    }

    /// Records `cmd_pipeline_barrier2`. Requires Vulkan 1.3; `ERROR_FEATURE_NOT_PRESENT` otherwise.
    pub unsafe fn cmd_pipeline_barrier2(
        &self,
        command_buffer: CommandBuffer,
        info: &VkDependencyInfo,
    ) -> Result<()> {
        let f = self
            .f()
            .cmd_pipeline_barrier2
            .ok_or(Error::ERROR_FEATURE_NOT_PRESENT)?;
        unsafe { f(command_buffer.raw(), info) };
        Ok(())
    }

    /// Records `cmd_write_timestamp2`. Requires Vulkan 1.3; `ERROR_FEATURE_NOT_PRESENT` otherwise.
    pub unsafe fn cmd_write_timestamp2(
        &self,
        command_buffer: CommandBuffer,
        stage: PipelineStageFlags2,
        pool: QueryPool,
        query: u32,
    ) -> Result<()> {
        let f = self
            .f()
            .cmd_write_timestamp2
            .ok_or(Error::ERROR_FEATURE_NOT_PRESENT)?;
        unsafe { f(command_buffer.raw(), stage.bits(), pool.raw(), query) };
        Ok(())
    }

    /// Records `cmd_bind_index_buffer`.
    pub unsafe fn cmd_bind_index_buffer(
        &self,
        command_buffer: CommandBuffer,
        buffer: Buffer,
        offset: u64,
        index_type: VkIndexType,
    ) {
        unsafe {
            (self.f().cmd_bind_index_buffer)(
                command_buffer.raw(),
                buffer.raw(),
                offset,
                index_type,
            );
        };
    }

    /// Records `cmd_bind_pipeline`.
    pub unsafe fn cmd_bind_pipeline(
        &self,
        command_buffer: CommandBuffer,
        bind_point: VkPipelineBindPoint,
        pipeline: Pipeline,
    ) {
        unsafe { (self.f().cmd_bind_pipeline)(command_buffer.raw(), bind_point, pipeline.raw()) };
    }

    /// Records `cmd_dispatch`.
    pub unsafe fn cmd_dispatch(&self, command_buffer: CommandBuffer, x: u32, y: u32, z: u32) {
        unsafe { (self.f().cmd_dispatch)(command_buffer.raw(), x, y, z) };
    }

    /// Records `cmd_dispatch_indirect`.
    pub unsafe fn cmd_dispatch_indirect(
        &self,
        command_buffer: CommandBuffer,
        buffer: Buffer,
        offset: u64,
    ) {
        unsafe { (self.f().cmd_dispatch_indirect)(command_buffer.raw(), buffer.raw(), offset) };
    }

    /// Records `cmd_draw`.
    pub unsafe fn cmd_draw(
        &self,
        command_buffer: CommandBuffer,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) {
        unsafe {
            (self.f().cmd_draw)(
                command_buffer.raw(),
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            );
        };
    }

    /// Records `cmd_draw_indexed`.
    pub unsafe fn cmd_draw_indexed(
        &self,
        command_buffer: CommandBuffer,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        unsafe {
            (self.f().cmd_draw_indexed)(
                command_buffer.raw(),
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            );
        };
    }

    /// Records `cmd_fill_buffer`.
    pub unsafe fn cmd_fill_buffer(
        &self,
        command_buffer: CommandBuffer,
        buffer: Buffer,
        offset: u64,
        size: u64,
        data: u32,
    ) {
        unsafe {
            (self.f().cmd_fill_buffer)(command_buffer.raw(), buffer.raw(), offset, size, data);
        };
    }

    /// Records `cmd_reset_query_pool`.
    pub unsafe fn cmd_reset_query_pool(
        &self,
        command_buffer: CommandBuffer,
        pool: QueryPool,
        first_query: u32,
        query_count: u32,
    ) {
        unsafe {
            (self.f().cmd_reset_query_pool)(
                command_buffer.raw(),
                pool.raw(),
                first_query,
                query_count,
            );
        };
    }

    pub unsafe fn cmd_bind_descriptor_sets(
        &self,
        command_buffer: CommandBuffer,
        bind_point: VkPipelineBindPoint,
        layout: PipelineLayout,
        first_set: u32,
        sets: &[DescriptorSet],
        dynamic_offsets: &[u32],
    ) {
        let (set_data, set_len) = slice_parts(sets);
        let (offset_data, offset_len) = slice_parts(dynamic_offsets);
        unsafe {
            (self.f().cmd_bind_descriptor_sets)(
                command_buffer.raw(),
                bind_point,
                layout.raw(),
                first_set,
                set_len,
                set_data.cast::<u64>(),
                offset_len,
                offset_data,
            );
        };
    }

    /// Binds `min(buffers.len(), offsets.len())` vertex buffers.
    pub unsafe fn cmd_bind_vertex_buffers(
        &self,
        command_buffer: CommandBuffer,
        first_binding: u32,
        buffers: &[Buffer],
        offsets: &[u64],
    ) {
        let bindings = buffers.get(..offsets.len()).unwrap_or(buffers);
        let (data, len) = slice_parts(bindings);
        unsafe {
            (self.f().cmd_bind_vertex_buffers)(
                command_buffer.raw(),
                first_binding,
                len,
                data.cast::<u64>(),
                offsets.as_ptr(),
            );
        };
    }

    pub unsafe fn cmd_copy_buffer(
        &self,
        command_buffer: CommandBuffer,
        src: Buffer,
        dst: Buffer,
        regions: &[VkBufferCopy],
    ) {
        let (data, len) = slice_parts(regions);
        unsafe {
            (self.f().cmd_copy_buffer)(command_buffer.raw(), src.raw(), dst.raw(), len, data);
        };
    }

    pub unsafe fn cmd_copy_buffer_to_image(
        &self,
        command_buffer: CommandBuffer,
        src: Buffer,
        dst: Image,
        dst_layout: VkImageLayout,
        regions: &[VkBufferImageCopy],
    ) {
        let (data, len) = slice_parts(regions);
        unsafe {
            (self.f().cmd_copy_buffer_to_image)(
                command_buffer.raw(),
                src.raw(),
                dst.raw(),
                dst_layout,
                len,
                data,
            );
        };
    }

    pub unsafe fn cmd_copy_image(
        &self,
        command_buffer: CommandBuffer,
        src: Image,
        src_layout: VkImageLayout,
        dst: Image,
        dst_layout: VkImageLayout,
        regions: &[VkImageCopy],
    ) {
        let (data, len) = slice_parts(regions);
        unsafe {
            (self.f().cmd_copy_image)(
                command_buffer.raw(),
                src.raw(),
                src_layout,
                dst.raw(),
                dst_layout,
                len,
                data,
            );
        };
    }

    pub unsafe fn cmd_copy_image_to_buffer(
        &self,
        command_buffer: CommandBuffer,
        src: Image,
        src_layout: VkImageLayout,
        dst: Buffer,
        regions: &[VkBufferImageCopy],
    ) {
        let (data, len) = slice_parts(regions);
        unsafe {
            (self.f().cmd_copy_image_to_buffer)(
                command_buffer.raw(),
                src.raw(),
                src_layout,
                dst.raw(),
                len,
                data,
            );
        };
    }

    pub unsafe fn cmd_push_constants(
        &self,
        command_buffer: CommandBuffer,
        layout: PipelineLayout,
        stages: ShaderStage,
        offset: u32,
        constants: &[u8],
    ) {
        let (data, len) = slice_parts(constants);
        unsafe {
            (self.f().cmd_push_constants)(
                command_buffer.raw(),
                layout.raw(),
                stages.bits(),
                offset,
                len,
                data.cast::<c_void>(),
            );
        };
    }

    pub unsafe fn cmd_set_scissor(
        &self,
        command_buffer: CommandBuffer,
        first: u32,
        scissors: &[VkRect2D],
    ) {
        let (data, len) = slice_parts(scissors);
        unsafe { (self.f().cmd_set_scissor)(command_buffer.raw(), first, len, data) };
    }

    pub unsafe fn cmd_set_viewport(
        &self,
        command_buffer: CommandBuffer,
        first: u32,
        viewports: &[VkViewport],
    ) {
        let (data, len) = slice_parts(viewports);
        unsafe { (self.f().cmd_set_viewport)(command_buffer.raw(), first, len, data) };
    }
}
