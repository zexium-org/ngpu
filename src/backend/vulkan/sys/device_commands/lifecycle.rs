use core::ffi::c_void;
use core::ptr;

#[cfg(unix)]
use vulkane::raw::bindings::VkBindImageMemoryInfo;
use vulkane::raw::bindings::{
    VkBufferCreateInfo, VkCommandBufferAllocateInfo, VkCommandPoolCreateInfo,
    VkDescriptorPoolCreateInfo, VkDescriptorSetAllocateInfo, VkDescriptorSetLayoutCreateInfo,
    VkFenceCreateInfo, VkImageCreateInfo, VkImageViewCreateInfo, VkMemoryAllocateInfo,
    VkPipelineCacheCreateInfo, VkPipelineLayoutCreateInfo, VkQueryPoolCreateInfo,
    VkSamplerCreateInfo, VkSemaphoreCreateInfo, VkShaderModuleCreateInfo, VkSwapchainCreateInfoKHR,
};

use super::super::command::slice_parts;
use super::super::device::Device;
use super::super::error::{Error, Result, check};
use super::super::handle::{
    Buffer, CommandBuffer, CommandPool, DescriptorPool, DescriptorSet, DescriptorSetLayout,
    DeviceMemory, Fence, Image, ImageView, Pipeline, PipelineCache, PipelineLayout, QueryPool,
    Queue, Sampler, Semaphore, ShaderModule, Swapchain,
};

impl Device {
    pub unsafe fn create_buffer(&self, info: &VkBufferCreateInfo) -> Result<Buffer> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_buffer)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(Buffer::from_raw(raw))
    }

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

    pub unsafe fn create_fence(&self, info: &VkFenceCreateInfo) -> Result<Fence> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_fence)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(Fence::from_raw(raw))
    }

    pub unsafe fn create_image(&self, info: &VkImageCreateInfo) -> Result<Image> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_image)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(Image::from_raw(raw))
    }

    pub unsafe fn create_image_view(&self, info: &VkImageViewCreateInfo) -> Result<ImageView> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_image_view)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(ImageView::from_raw(raw))
    }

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

    pub unsafe fn create_query_pool(&self, info: &VkQueryPoolCreateInfo) -> Result<QueryPool> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_query_pool)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(QueryPool::from_raw(raw))
    }

    pub unsafe fn create_sampler(&self, info: &VkSamplerCreateInfo) -> Result<Sampler> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_sampler)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(Sampler::from_raw(raw))
    }

    pub unsafe fn create_semaphore(&self, info: &VkSemaphoreCreateInfo) -> Result<Semaphore> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().create_semaphore)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(Semaphore::from_raw(raw))
    }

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

    pub unsafe fn allocate_memory(&self, info: &VkMemoryAllocateInfo) -> Result<DeviceMemory> {
        let mut raw = 0u64;
        check(unsafe {
            (self.f().allocate_memory)(self.handle.raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(DeviceMemory::from_raw(raw))
    }

    pub unsafe fn create_swapchain(&self, info: &VkSwapchainCreateInfoKHR) -> Result<Swapchain> {
        let f = self
            .f()
            .create_swapchain
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        let mut raw = 0u64;
        check(unsafe { f(self.handle.raw(), info, ptr::null(), &raw mut raw) })?;
        Ok(Swapchain::from_raw(raw))
    }

    pub unsafe fn destroy_buffer(&self, buffer: Buffer) {
        unsafe { (self.f().destroy_buffer)(self.handle.raw(), buffer.raw(), ptr::null()) };
    }

    pub unsafe fn destroy_command_pool(&self, pool: CommandPool) {
        unsafe { (self.f().destroy_command_pool)(self.handle.raw(), pool.raw(), ptr::null()) };
    }

    pub unsafe fn destroy_descriptor_pool(&self, pool: DescriptorPool) {
        unsafe { (self.f().destroy_descriptor_pool)(self.handle.raw(), pool.raw(), ptr::null()) };
    }

    pub unsafe fn destroy_descriptor_set_layout(&self, layout: DescriptorSetLayout) {
        unsafe {
            (self.f().destroy_descriptor_set_layout)(self.handle.raw(), layout.raw(), ptr::null());
        };
    }

    pub unsafe fn destroy_fence(&self, fence: Fence) {
        unsafe { (self.f().destroy_fence)(self.handle.raw(), fence.raw(), ptr::null()) };
    }

    pub unsafe fn destroy_image(&self, image: Image) {
        unsafe { (self.f().destroy_image)(self.handle.raw(), image.raw(), ptr::null()) };
    }

    pub unsafe fn destroy_image_view(&self, image_view: ImageView) {
        unsafe { (self.f().destroy_image_view)(self.handle.raw(), image_view.raw(), ptr::null()) };
    }

    pub unsafe fn destroy_pipeline(&self, pipeline: Pipeline) {
        unsafe { (self.f().destroy_pipeline)(self.handle.raw(), pipeline.raw(), ptr::null()) };
    }

    pub unsafe fn destroy_pipeline_cache(&self, pipeline_cache: PipelineCache) {
        unsafe {
            (self.f().destroy_pipeline_cache)(self.handle.raw(), pipeline_cache.raw(), ptr::null());
        };
    }

    pub unsafe fn destroy_pipeline_layout(&self, pipeline_layout: PipelineLayout) {
        unsafe {
            (self.f().destroy_pipeline_layout)(
                self.handle.raw(),
                pipeline_layout.raw(),
                ptr::null(),
            );
        };
    }

    pub unsafe fn destroy_query_pool(&self, pool: QueryPool) {
        unsafe { (self.f().destroy_query_pool)(self.handle.raw(), pool.raw(), ptr::null()) };
    }

    pub unsafe fn destroy_sampler(&self, sampler: Sampler) {
        unsafe { (self.f().destroy_sampler)(self.handle.raw(), sampler.raw(), ptr::null()) };
    }

    pub unsafe fn destroy_semaphore(&self, semaphore: Semaphore) {
        unsafe { (self.f().destroy_semaphore)(self.handle.raw(), semaphore.raw(), ptr::null()) };
    }

    pub unsafe fn destroy_shader_module(&self, shader: ShaderModule) {
        unsafe { (self.f().destroy_shader_module)(self.handle.raw(), shader.raw(), ptr::null()) };
    }

    pub unsafe fn free_memory(&self, memory: DeviceMemory) {
        unsafe { (self.f().free_memory)(self.handle.raw(), memory.raw(), ptr::null()) };
    }

    pub unsafe fn destroy_swapchain(&self, swapchain: Swapchain) -> Result<()> {
        // Zero-extent surfaces publish a null swapchain; destroying it
        // is a no-op rather than a WSI call.
        if swapchain.is_null() {
            return Ok(());
        }
        let f = self
            .f()
            .destroy_swapchain
            .ok_or(Error::ERROR_EXTENSION_NOT_PRESENT)?;
        unsafe { f(self.handle.raw(), swapchain.raw(), ptr::null()) };
        Ok(())
    }

    /// The owning instance must outlive this call.
    pub unsafe fn destroy_device(&self) {
        unsafe { (self.f().destroy_device)(self.handle.raw(), ptr::null()) };
    }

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
}
