//! `GpuBackend` implementation for [`SerialBackend`]: lock, delegate, or
//! enqueue destroys on the deferred FIFO.

use super::super::{
    AccelerationStructureHandle, AdapterInfo, Arc, BackendType, BufferFlags, BufferHandle,
    BufferHeapStats, BufferKind, ComputePipelineHandle, ContextDeferredDeletionFlush,
    ContextDestroyHandle, ContextGpuProgress, ContextHandle, ContextReclamationScope,
    ContextSubmitSession, DeviceHandle, GpuAccelCreate, GpuRayTracingPipelineDesc,
    RayTracingPipelineHandle, Result, SamplerDesc, SamplerHandle, ShaderHandle,
    TextureCopyFootprint, TextureExtent, TextureFlags, TextureFormat, TextureHandle,
    TextureHeapStats, TextureKind, TextureRegion, TimelineBlockingWait, UnlockedComputePrepare,
    VideoMemoryInfo, submission_worker,
};
use super::backend::{DeferredDestroy, SerialBackend};
use super::gpu_backend::GpuBackend;

impl GpuBackend for SerialBackend {
    #[cfg(test)]
    fn with_any_mut(&self, f: &mut dyn FnMut(&mut dyn std::any::Any)) {
        let mut guard = self.lock();
        f(guard.as_any_mut());
        drop(guard);
        self.try_drain_deferred_destroys();
    }

    fn backend_type(&self) -> BackendType {
        self.lock().backend_type()
    }

    fn validation(&self) -> crate::validation_env::Validation {
        self.lock().validation()
    }

    fn enumerate_adapters(&self) -> Vec<AdapterInfo> {
        self.lock().enumerate_adapters()
    }

    fn adapter_capabilities(&self, adapter_id: u32) -> crate::runtime::RuntimeCapabilities {
        self.lock().adapter_capabilities(adapter_id)
    }

    fn create_device(
        &self,
        adapter_id: u32,
        params: super::super::DeviceCreateParams,
    ) -> Result<DeviceHandle> {
        self.lock().create_device(adapter_id, params)
    }

    fn destroy_device(&self, device: DeviceHandle) {
        self.enqueue_destroy(DeferredDestroy::Device(device));
    }

    fn is_device_valid(&self, device: DeviceHandle) -> bool {
        self.lock().is_device_valid(device)
    }

    fn device_wait_idle(&self, device: DeviceHandle) -> Result<()> {
        self.lock().device_wait_idle(device)
    }

    fn create_context(&self, device: DeviceHandle) -> Result<ContextHandle> {
        self.lock().create_context(device)
    }

    fn detach_context_for_destroy(
        &self,
        ctx: ContextHandle,
    ) -> Option<Box<dyn ContextDestroyHandle>> {
        self.lock().detach_context_for_destroy(ctx)
    }

    fn destroy_context(&self, ctx: ContextHandle) {
        self.enqueue_destroy(DeferredDestroy::Context(ctx));
    }

    fn clone_context_deletion_flush(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn ContextDeferredDeletionFlush>> {
        self.lock().clone_context_deletion_flush(ctx)
    }

    fn clone_context_gpu_progress(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn ContextGpuProgress>> {
        self.lock().clone_context_gpu_progress(ctx)
    }

    fn clone_context_gpu_timing(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<crate::context::GpuTimingAccumulator> {
        self.lock().clone_context_gpu_timing(ctx)
    }

    fn clone_context_reclamation_scope(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<dyn ContextReclamationScope> {
        self.lock().clone_context_reclamation_scope(ctx)
    }

    fn is_device_lost(&self, device: DeviceHandle) -> bool {
        self.lock().is_device_lost(device)
    }

    fn query_video_memory(&self, device: DeviceHandle) -> Option<VideoMemoryInfo> {
        self.lock().query_video_memory(device)
    }

    fn create_buffer(
        &self,
        device: DeviceHandle,
        size: u64,
        access: BufferKind,
        element_stride: Option<u32>,
        flags: BufferFlags,
    ) -> Result<BufferHandle> {
        self.lock()
            .create_buffer(device, size, access, element_stride, flags)
    }

    fn destroy_buffer(&self, buffer: BufferHandle) {
        self.enqueue_destroy(DeferredDestroy::Buffer(buffer));
    }

    fn write_buffer(&self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        self.lock().write_buffer(buffer, offset, data)
    }

    fn alloc_readback_buffer(&self, device: DeviceHandle, size: u64) -> Result<BufferHandle> {
        self.lock().alloc_readback_buffer(device, size)
    }

    fn read_readback_buffer(&self, buffer: BufferHandle, output: &mut [u8]) -> Result<()> {
        self.lock().read_readback_buffer(buffer, output)
    }

    fn free_readback_buffer(&self, buffer: BufferHandle) {
        self.enqueue_destroy(DeferredDestroy::ReadbackBuffer(buffer));
    }

    fn query_texture_copy_footprint(
        &self,
        device: DeviceHandle,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<TextureCopyFootprint> {
        self.lock()
            .query_texture_copy_footprint(device, width, height, format)
    }

    fn alloc_texture_readback_staging(
        &self,
        device: DeviceHandle,
        layout: TextureCopyFootprint,
    ) -> Result<BufferHandle> {
        self.lock().alloc_texture_readback_staging(device, layout)
    }

    fn read_texture_readback_staging(
        &self,
        buffer: BufferHandle,
        layout: TextureCopyFootprint,
        output: &mut [u8],
    ) -> Result<()> {
        self.lock()
            .read_texture_readback_staging(buffer, layout, output)
    }

    fn buffer_bindless_index(&self, buffer: BufferHandle) -> Option<u32> {
        self.lock().buffer_bindless_index(buffer)
    }

    fn buffer_bindless_srv_index(&self, buffer: BufferHandle) -> Option<u32> {
        self.lock().buffer_bindless_srv_index(buffer)
    }

    fn create_shader_with_paths(
        &self,
        device: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
    ) -> Result<ShaderHandle> {
        self.lock().create_shader_with_paths(
            device,
            slang_source,
            search_paths,
            defines,
            optimization_level,
        )
    }

    fn create_shader_with_checks(
        &self,
        device: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
        layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    ) -> Result<ShaderHandle> {
        self.lock().create_shader_with_checks(
            device,
            slang_source,
            search_paths,
            defines,
            optimization_level,
            layout_checks,
        )
    }

    fn destroy_shader(&self, shader: ShaderHandle) {
        self.enqueue_destroy(DeferredDestroy::Shader(shader));
    }

    fn create_texture(
        &self,
        device: DeviceHandle,
        extent: TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle> {
        self.lock()
            .create_texture(device, extent, format, access, flags)
    }

    fn create_texture_pooled(
        &self,
        device: DeviceHandle,
        extent: TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle> {
        self.lock()
            .create_texture_pooled(device, extent, format, access, flags)
    }

    fn write_texture_region(
        &self,
        texture: TextureHandle,
        region: TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        self.lock().write_texture_region(texture, region, data)
    }

    fn destroy_texture(&self, texture: TextureHandle) {
        self.enqueue_destroy(DeferredDestroy::Texture(texture));
    }

    fn import_external_texture(
        &self,
        device: DeviceHandle,
        desc: &crate::external_import::ExternalImportDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        self.lock().import_external_texture(device, desc)
    }

    fn set_texture_debug_name(&self, handle: TextureHandle, name: &str) {
        self.lock().set_texture_debug_name(handle, name);
    }

    fn set_buffer_debug_name(&self, handle: BufferHandle, name: &str) {
        self.lock().set_buffer_debug_name(handle, name);
    }

    fn set_sampler_debug_name(&self, handle: SamplerHandle, name: &str) {
        self.lock().set_sampler_debug_name(handle, name);
    }

    fn texture_bindless_index(&self, texture: TextureHandle, mip_level: u32) -> Option<u32> {
        self.lock().texture_bindless_index(texture, mip_level)
    }

    fn texture_bindless_sampled_index(&self, texture: TextureHandle) -> Option<u32> {
        self.lock().texture_bindless_sampled_index(texture)
    }

    fn create_sampler(
        &self,
        device: DeviceHandle,
        desc: &SamplerDesc<'_>,
    ) -> Result<SamplerHandle> {
        self.lock().create_sampler(device, desc)
    }

    fn destroy_sampler(&self, sampler: SamplerHandle) {
        self.enqueue_destroy(DeferredDestroy::Sampler(sampler));
    }

    fn sampler_bindless_index(&self, sampler: SamplerHandle) -> Option<u32> {
        self.lock().sampler_bindless_index(sampler)
    }

    fn create_acceleration_structure(
        &self,
        device: DeviceHandle,
        desc: &GpuAccelCreate,
    ) -> Result<AccelerationStructureHandle> {
        self.lock().create_acceleration_structure(device, desc)
    }

    fn destroy_acceleration_structure(&self, accel: AccelerationStructureHandle) {
        self.enqueue_destroy(DeferredDestroy::AccelerationStructure(accel));
    }

    fn accel_bindless_index(&self, accel: AccelerationStructureHandle) -> Option<u32> {
        self.lock().accel_bindless_index(accel)
    }

    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue {
        self.lock().gpu_progress(ctx)
    }

    fn poll_signals(
        &self,
        ctx: ContextHandle,
        progress: crate::timeline::TimelineValue,
    ) -> Vec<crate::signal::QueuedSignal> {
        self.lock().poll_signals(ctx, progress)
    }

    fn create_compute_pipeline(
        &self,
        device: DeviceHandle,
        compute_shader: ShaderHandle,
        debug_name: Option<&str>,
    ) -> Result<ComputePipelineHandle> {
        self.lock()
            .create_compute_pipeline(device, compute_shader, debug_name)
    }

    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineHandle) {
        self.enqueue_destroy(DeferredDestroy::ComputePipeline(pipeline));
    }

    fn compute_shader_target(&self) -> Option<crate::slang::ShaderTarget> {
        self.lock().compute_shader_target()
    }

    fn seed_compute_stage(
        &self,
        shader: ShaderHandle,
        bytecode: &[u8],
        reflection: crate::slang::ShaderReflection,
    ) -> Result<()> {
        self.lock().seed_compute_stage(shader, bytecode, reflection)
    }

    fn unlocked_compute_prepare(&self, shader: ShaderHandle) -> Option<UnlockedComputePrepare> {
        self.lock().unlocked_compute_prepare(shader)
    }

    fn seed_compute_pipeline(
        &self,
        shader: ShaderHandle,
        prepared: Box<dyn std::any::Any + Send>,
    ) -> Result<()> {
        self.lock().seed_compute_pipeline(shader, prepared)
    }

    fn create_ray_tracing_pipeline(
        &self,
        device: DeviceHandle,
        desc: GpuRayTracingPipelineDesc,
        debug_name: Option<&str>,
    ) -> Result<RayTracingPipelineHandle> {
        self.lock()
            .create_ray_tracing_pipeline(device, desc, debug_name)
    }

    fn destroy_ray_tracing_pipeline(&self, pipeline: RayTracingPipelineHandle) {
        self.enqueue_destroy(DeferredDestroy::RayTracingPipeline(pipeline));
    }

    fn reset_buffer_heaps(&self, device: DeviceHandle) {
        self.lock().reset_buffer_heaps(device);
    }

    fn ensure_buffer_heap_capacity(&self, device: DeviceHandle, min_capacity: u64) {
        self.lock()
            .ensure_buffer_heap_capacity(device, min_capacity);
    }

    fn compact_overflow_heaps(&self, device: DeviceHandle) {
        self.lock().compact_overflow_heaps(device);
    }

    fn release_idle_shader_compiler(&self) {
        self.lock().release_idle_shader_compiler();
    }

    fn available_bindless_slots(
        &self,
        device: DeviceHandle,
        category: crate::types::ResourceCategory,
    ) -> u32 {
        self.lock().available_bindless_slots(device, category)
    }

    fn max_bindless_slots_per_category(
        &self,
        device: DeviceHandle,
        category: crate::types::ResourceCategory,
    ) -> u32 {
        self.lock()
            .max_bindless_slots_per_category(device, category)
    }

    fn limit_storage_binding_range(&self, device: DeviceHandle, bytes: u64) {
        self.lock().limit_storage_binding_range(device, bytes);
    }

    fn max_submission_contexts(&self, device: DeviceHandle) -> u32 {
        self.lock().max_submission_contexts(device)
    }

    fn buffer_page_size(&self, device: DeviceHandle) -> Option<std::num::NonZeroU64> {
        self.lock().buffer_page_size(device)
    }

    fn deferred_deletion_pending_count(&self, ctx: ContextHandle) -> usize {
        self.lock().deferred_deletion_pending_count(ctx)
    }

    fn device_deferred_deletion_pending_count(&self, device: DeviceHandle) -> usize {
        self.lock().device_deferred_deletion_pending_count(device)
    }

    fn buffer_heap_stats(&self, device: DeviceHandle) -> Option<BufferHeapStats> {
        self.lock().buffer_heap_stats(device)
    }

    fn texture_heap_stats(&self, device: DeviceHandle) -> Option<TextureHeapStats> {
        self.lock().texture_heap_stats(device)
    }

    fn in_flight_command_buffer_count(&self, ctx: ContextHandle) -> usize {
        self.lock().in_flight_command_buffer_count(ctx)
    }

    fn retained_pressure(
        &self,
        ctx: ContextHandle,
        device: DeviceHandle,
    ) -> super::super::RetainedPressureRaw {
        self.lock().retained_pressure(ctx, device)
    }

    fn slot_exhaustion_blockers(&self, device: DeviceHandle) -> Vec<(ContextHandle, u64)> {
        self.lock().slot_exhaustion_blockers(device)
    }

    fn take_timeline_submission_epoch_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<submission_worker::SubmissionEpochWait>> {
        self.lock().take_timeline_submission_epoch_wait(ctx, value)
    }

    fn take_timeline_blocking_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<Box<dyn TimelineBlockingWait>>> {
        self.lock().take_timeline_blocking_wait(ctx, value)
    }

    fn finish_timeline_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()> {
        self.lock().finish_timeline_wait(ctx, value)
    }

    fn clone_context_submit_session(
        &self,
        ctx: ContextHandle,
    ) -> Result<std::sync::Arc<dyn ContextSubmitSession>> {
        self.lock()
            .clone_context_submit_session(ctx, Arc::clone(&self.inner))
    }
}
