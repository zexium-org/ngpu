use core::ffi::c_void;

use vulkane::raw::bindings::{
    VkBufferCopy, VkBufferImageCopy, VkDependencyInfo, VkImageCopy, VkImageLayout, VkIndexType,
    VkPipelineBindPoint, VkRect2D, VkRenderingInfo, VkViewport,
};

use super::super::command::slice_parts;
use super::super::device::Device;
use super::super::error::{Error, Result};
use super::super::flags::{PipelineStageFlags2, ShaderStage};
use super::super::handle::{
    Buffer, CommandBuffer, DescriptorSet, Image, Pipeline, PipelineLayout, QueryPool,
};

impl Device {
    /// Requires Vulkan 1.3.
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

    /// Requires Vulkan 1.3.
    pub unsafe fn cmd_end_rendering(&self, command_buffer: CommandBuffer) -> Result<()> {
        let f = self
            .f()
            .cmd_end_rendering
            .ok_or(Error::ERROR_FEATURE_NOT_PRESENT)?;
        unsafe { f(command_buffer.raw()) };
        Ok(())
    }

    /// Requires Vulkan 1.3.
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

    /// Requires Vulkan 1.3.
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

    pub unsafe fn cmd_bind_pipeline(
        &self,
        command_buffer: CommandBuffer,
        bind_point: VkPipelineBindPoint,
        pipeline: Pipeline,
    ) {
        unsafe { (self.f().cmd_bind_pipeline)(command_buffer.raw(), bind_point, pipeline.raw()) };
    }

    pub unsafe fn cmd_dispatch(&self, command_buffer: CommandBuffer, x: u32, y: u32, z: u32) {
        unsafe { (self.f().cmd_dispatch)(command_buffer.raw(), x, y, z) };
    }

    pub unsafe fn cmd_dispatch_indirect(
        &self,
        command_buffer: CommandBuffer,
        buffer: Buffer,
        offset: u64,
    ) {
        unsafe { (self.f().cmd_dispatch_indirect)(command_buffer.raw(), buffer.raw(), offset) };
    }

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

    /// Binds `min(buffers.len(), offsets.len())` buffers.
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
