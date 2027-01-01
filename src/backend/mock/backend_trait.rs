use super::types_a::MockBackend;

use super::{
    AccelerationStructureHandle, AdapterInfo, BackendType, BufferFlags, BufferHandle, BufferKind,
    ComputePipelineHandle, ContextHandle, DeviceHandle, GpuAccelCreate, GpuBackendGraphicsMut,
    GpuBackendMut, GpuCommand, GraphCommand, RenderCommand, Result, SamplerDesc, SamplerHandle,
    ShaderHandle, TextureFlags, TextureFormat, TextureHandle, TextureKind,
};
#[cfg(feature = "graphics")]
use super::{DepthStencilState, FrameToken, PipelineHandle, RenderTargetHandle, SurfaceHandle};

impl GpuBackendMut for MockBackend {
    #[cfg(test)]
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self.as_any_mut_impl()
    }

    fn backend_type(&self) -> BackendType {
        Self::backend_type_impl()
    }

    fn validation(&self) -> crate::validation_env::Validation {
        self.validation_impl()
    }

    fn enumerate_adapters(&self) -> Vec<AdapterInfo> {
        self.enumerate_adapters_impl()
    }

    fn adapter_capabilities(&self, adapter_id: u32) -> crate::runtime::RuntimeCapabilities {
        self.adapter_capabilities_impl(adapter_id)
    }

    fn create_device(
        &mut self,
        adapter_id: u32,
        params: crate::backend::DeviceCreateParams,
    ) -> Result<DeviceHandle> {
        self.create_device_impl(adapter_id, params.bindless_capacity)
    }

    fn available_bindless_slots(
        &self,
        device: DeviceHandle,
        category: crate::types::ResourceCategory,
    ) -> u32 {
        self.available_bindless_slots_impl(device, category)
    }

    fn max_bindless_slots_per_category(
        &self,
        device: DeviceHandle,
        _category: crate::types::ResourceCategory,
    ) -> u32 {
        self.max_bindless_slots_impl(device)
    }

    fn destroy_device(&mut self, device: DeviceHandle) {
        self.destroy_device_impl(device);
    }

    fn is_device_valid(&self, device: DeviceHandle) -> bool {
        self.is_device_valid_impl(device)
    }

    fn device_wait_idle(&mut self, device: DeviceHandle) -> Result<()> {
        self.device_wait_idle_impl(device)
    }

    fn create_context(&mut self, device: DeviceHandle) -> Result<ContextHandle> {
        self.create_context_impl(device)
    }

    fn detach_context_for_destroy(
        &mut self,
        ctx: ContextHandle,
    ) -> Option<Box<dyn crate::backend::ContextDestroyHandle>> {
        self.detach_context_for_destroy_impl(ctx)
    }

    fn clone_context_deletion_flush(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn crate::backend::ContextDeferredDeletionFlush>> {
        Some(Self::clone_context_deletion_flush_impl(ctx))
    }

    fn clone_context_gpu_progress(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn crate::backend::ContextGpuProgress>> {
        self.clone_context_gpu_progress_impl(ctx)
    }

    fn context_device(&self, ctx: ContextHandle) -> Result<DeviceHandle> {
        self.context_device_impl(ctx)
    }

    fn create_buffer(
        &mut self,
        device: DeviceHandle,
        size: u64,
        access: BufferKind,
        element_stride: Option<u32>,
        flags: BufferFlags,
    ) -> Result<BufferHandle> {
        self.create_buffer_impl(device, size, access, element_stride, flags)
    }

    fn destroy_buffer(&mut self, buffer: BufferHandle) {
        self.destroy_buffer_impl(buffer);
    }

    fn write_buffer(&mut self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        self.write_buffer_impl(buffer, offset, data)
    }

    fn buffer_bindless_index(&self, buffer: BufferHandle) -> Option<u32> {
        self.buffer_bindless_index_impl(buffer)
    }

    fn buffer_bindless_srv_index(&self, buffer: BufferHandle) -> Option<u32> {
        self.buffer_bindless_srv_index_impl(buffer)
    }

    fn alloc_readback_buffer(&mut self, device: DeviceHandle, size: u64) -> Result<BufferHandle> {
        self.alloc_readback_buffer_impl(device, size)
    }

    fn query_texture_copy_footprint(
        &self,
        _device: DeviceHandle,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<crate::backend::TextureCopyFootprint> {
        Ok(Self::query_texture_copy_footprint_impl(
            width, height, format,
        ))
    }

    fn alloc_texture_readback_staging(
        &mut self,
        device: DeviceHandle,
        layout: crate::backend::TextureCopyFootprint,
    ) -> Result<BufferHandle> {
        self.alloc_texture_readback_staging_impl(device, layout)
    }

    fn read_texture_readback_staging(
        &self,
        buffer: BufferHandle,
        layout: crate::backend::TextureCopyFootprint,
        output: &mut [u8],
    ) -> Result<()> {
        self.read_texture_readback_staging_impl(buffer, layout, output)
    }

    fn read_readback_buffer(&self, buffer: BufferHandle, output: &mut [u8]) -> Result<()> {
        self.read_readback_buffer_impl(buffer, output)
    }

    fn free_readback_buffer(&mut self, buffer: BufferHandle) {
        self.free_readback_buffer_impl(buffer);
    }

    fn create_shader_with_paths(
        &mut self,
        device: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
    ) -> Result<ShaderHandle> {
        self.create_shader_with_paths_impl(
            device,
            slang_source,
            search_paths,
            defines,
            optimization_level,
        )
    }

    fn destroy_shader(&mut self, shader: ShaderHandle) {
        self.destroy_shader_impl(shader);
    }

    fn create_texture(
        &mut self,
        device: DeviceHandle,
        extent: crate::backend::TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle> {
        self.create_texture_impl(device, extent, format, access, flags)
    }

    fn write_texture_region(
        &mut self,
        texture: TextureHandle,
        region: crate::backend::TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        self.write_texture_region_impl(texture, region, data)
    }

    fn destroy_texture(&mut self, texture: TextureHandle) {
        self.destroy_texture_impl(texture);
    }

    fn import_external_texture(
        &mut self,
        device: DeviceHandle,
        desc: &crate::types::ExternalTextureDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        self.import_external_texture_impl(device, desc)
    }

    fn texture_bindless_index(&self, texture: TextureHandle, mip_level: u32) -> Option<u32> {
        self.texture_bindless_index_impl(texture, mip_level)
    }

    fn texture_bindless_sampled_index(&self, texture: TextureHandle) -> Option<u32> {
        self.texture_bindless_sampled_index_impl(texture)
    }

    fn create_sampler(
        &mut self,
        device: DeviceHandle,
        desc: &SamplerDesc,
    ) -> Result<SamplerHandle> {
        self.create_sampler_impl(device, desc)
    }

    fn destroy_sampler(&mut self, sampler: SamplerHandle) {
        self.destroy_sampler_impl(sampler);
    }

    fn sampler_bindless_index(&self, sampler: SamplerHandle) -> Option<u32> {
        self.sampler_bindless_index_impl(sampler)
    }

    fn create_acceleration_structure(
        &mut self,
        device: DeviceHandle,
        desc: &GpuAccelCreate,
    ) -> Result<AccelerationStructureHandle> {
        self.create_acceleration_structure_impl(device, desc)
    }

    fn destroy_acceleration_structure(&mut self, accel: AccelerationStructureHandle) {
        self.destroy_acceleration_structure_impl(accel);
    }

    fn accel_bindless_index(&self, accel: AccelerationStructureHandle) -> Option<u32> {
        self.accel_bindless_index_impl(accel)
    }

    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue {
        self.gpu_progress_impl(ctx)
    }

    fn poll_signals(
        &mut self,
        ctx: ContextHandle,
        progress: crate::timeline::TimelineValue,
    ) -> Vec<crate::signal::QueuedSignal> {
        self.poll_signals_impl(ctx, progress)
    }

    fn submit_standalone(
        &mut self,
        ctx: ContextHandle,
        commands: Vec<GpuCommand>,
        sync: Option<&super::SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        self.submit_standalone_impl(ctx, commands, sync)
    }

    fn submit_graph(
        &mut self,
        ctx: ContextHandle,
        commands: Vec<GraphCommand>,
        sync: Option<&super::SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        self.submit_graph_impl(ctx, commands, sync)
    }

    fn create_compute_pipeline(
        &mut self,
        device: DeviceHandle,
        compute_shader: ShaderHandle,
        debug_name: Option<&str>,
    ) -> Result<ComputePipelineHandle> {
        self.create_compute_pipeline_impl(device, compute_shader, debug_name)
    }

    fn destroy_compute_pipeline(&mut self, pipeline: ComputePipelineHandle) {
        self.destroy_compute_pipeline_impl(pipeline);
    }
}

impl GpuBackendGraphicsMut for MockBackend {
    #[cfg(feature = "graphics")]
    fn create_pipeline(
        &mut self,
        device: DeviceHandle,
        vertex_shader: ShaderHandle,
        fragment_shader: ShaderHandle,
        raster: &crate::backend::shared::PipelineDesc<'_>,
    ) -> Result<PipelineHandle> {
        self.create_pipeline_impl(device, vertex_shader, fragment_shader, raster)
    }
    #[cfg(feature = "graphics")]
    fn destroy_pipeline(&mut self, pipeline: PipelineHandle) {
        self.destroy_pipeline_impl(pipeline);
    }
    #[cfg(feature = "graphics")]
    fn create_render_target_with_depth(
        &mut self,
        device: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle> {
        self.create_render_target_with_depth_impl(device, spec)
    }
    #[cfg(feature = "graphics")]
    fn render_target_texture(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle> {
        self.render_target_texture_impl(target, index)
    }
    #[cfg(feature = "graphics")]
    fn destroy_render_target(&mut self, target: RenderTargetHandle) {
        self.destroy_render_target_impl(target);
    }
    #[cfg(feature = "graphics")]
    fn render_to_target(
        &mut self,
        device: DeviceHandle,
        target: RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        commands: &[RenderCommand],
    ) -> Result<()> {
        self.render_to_target_impl(device, target, colors, commands)
    }
    #[cfg(feature = "graphics")]
    fn create_surface(
        &mut self,
        device: DeviceHandle,
        window: &dyn raw_window_handle::HasWindowHandle,
        display: &dyn raw_window_handle::HasDisplayHandle,
        config: &crate::types::SurfaceConfig,
    ) -> Result<SurfaceHandle> {
        self.create_surface_impl(device, window, display, config)
    }
    #[cfg(feature = "graphics")]
    fn destroy_surface(&mut self, surface: SurfaceHandle) {
        self.destroy_surface_impl(surface);
    }
    #[cfg(feature = "graphics")]
    fn surface_resize(&mut self, surface: SurfaceHandle, width: u32, height: u32) -> Result<()> {
        self.surface_resize_impl(surface, width, height)
    }
    #[cfg(feature = "graphics")]
    fn surface_size(&self, surface: SurfaceHandle) -> (u32, u32) {
        self.surface_size_impl(surface)
    }
    #[cfg(feature = "graphics")]
    fn surface_format(&self, surface: SurfaceHandle) -> TextureFormat {
        self.surface_format_impl(surface)
    }
    #[cfg(feature = "graphics")]
    fn surface_capabilities(
        &self,
        surface: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities> {
        self.surface_capabilities_impl(surface)
    }
    #[cfg(feature = "graphics")]
    fn surface_set_present_mode(
        &mut self,
        surface: SurfaceHandle,
        mode: crate::types::PresentMode,
    ) -> Result<()> {
        {
            self.surface_set_present_mode_impl(surface, mode);
            Ok(())
        }
    }
    #[cfg(feature = "graphics")]
    fn begin_frame(
        &mut self,
        surface: SurfaceHandle,
        ctx: ContextHandle,
    ) -> Result<(FrameToken, TextureHandle)> {
        self.begin_frame_impl(surface, ctx)
    }
    #[cfg(feature = "graphics")]
    fn submit_frame(&mut self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue> {
        self.submit_frame_impl(frame)
    }
    #[cfg(feature = "graphics")]
    fn abandon_frame(&mut self, surface: SurfaceHandle, ctx: ContextHandle) -> Result<()> {
        self.abandon_frame_impl(surface, ctx);
        Ok(())
    }
    #[cfg(feature = "graphics")]
    fn create_mesh_pipeline(
        &mut self,
        device: DeviceHandle,
        desc: crate::backend::GpuMeshPipelineDesc,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        depth_stencil: Option<&DepthStencilState>,
        debug_name: Option<&str>,
    ) -> Result<PipelineHandle> {
        self.create_mesh_pipeline_impl(device, desc, raster, depth_stencil, debug_name)
    }
}
