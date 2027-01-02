//! The `GpuBackend` trait: the `&self` backend interface.

use super::super::{
    AccelerationStructureHandle, AdapterInfo, Arc, BackendType, BufferFlags, BufferHandle,
    BufferHeapStats, BufferKind, ComputePipelineHandle, ContextDeferredDeletionFlush,
    ContextDestroyHandle, ContextGpuProgress, ContextHandle, ContextReclamationScope,
    ContextSubmitSession, DeviceHandle, GpuAccelCreate, GpuRayTracingPipelineDesc,
    RayTracingPipelineHandle, Result, SamplerDesc, SamplerHandle, ShaderHandle,
    TextureCopyFootprint, TextureExtent, TextureFlags, TextureFormat, TextureHandle,
    TextureHeapStats, TextureKind, TextureRegion, TimelineBlockingWait, UnlockedComputePrepare,
    VideoMemoryInfo, run_context_destroy, submission_worker,
};
use super::graphics::GpuBackendGraphicsShared;

pub type SharedBackend = Arc<dyn GpuBackend>;

/// `&self` backend interface; implementations own their synchronization.
///
/// Destroy methods must be safe from resource `Drop`, even while another operation
/// (or a `with_any_mut` callback) holds the backend lock on the same thread, so
/// destroys may defer until the lock is free. Deferred destroys run before the next
/// backend operation and on shutdown; GPU retirement deferral stays with the backend.
pub trait GpuBackend: Send + Sync + GpuBackendGraphicsShared {
    #[cfg(test)]
    fn with_any_mut(&self, f: &mut dyn FnMut(&mut dyn std::any::Any));

    fn backend_type(&self) -> BackendType;

    fn validation(&self) -> crate::validation_env::Validation;

    fn enumerate_adapters(&self) -> Vec<AdapterInfo>;

    fn adapter_capabilities(&self, adapter_id: u32) -> crate::runtime::RuntimeCapabilities;

    fn create_device(
        &self,
        adapter_id: u32,
        params: super::super::DeviceCreateParams,
    ) -> Result<DeviceHandle>;

    fn destroy_device(&self, device: DeviceHandle);

    fn is_device_valid(&self, device: DeviceHandle) -> bool;

    fn device_wait_idle(&self, device: DeviceHandle) -> Result<()>;

    fn create_context(&self, device: DeviceHandle) -> Result<ContextHandle>;

    fn detach_context_for_destroy(
        &self,
        ctx: ContextHandle,
    ) -> Option<Box<dyn ContextDestroyHandle>>;

    fn destroy_context(&self, ctx: ContextHandle) {
        if let Some(handle) = self.detach_context_for_destroy(ctx) {
            run_context_destroy(handle);
        }
    }

    fn clone_context_deletion_flush(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn ContextDeferredDeletionFlush>>;

    fn clone_context_gpu_progress(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn ContextGpuProgress>>;

    fn clone_context_gpu_timing(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<crate::context::GpuTimingAccumulator>;

    fn clone_context_reclamation_scope(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<dyn ContextReclamationScope>;

    fn is_device_lost(&self, device: DeviceHandle) -> bool;

    fn query_video_memory(&self, device: DeviceHandle) -> Option<VideoMemoryInfo>;

    fn create_buffer(
        &self,
        device: DeviceHandle,
        size: u64,
        access: BufferKind,
        element_stride: Option<u32>,
        flags: BufferFlags,
    ) -> Result<BufferHandle>;

    fn destroy_buffer(&self, buffer: BufferHandle);

    fn write_buffer(&self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()>;

    fn alloc_readback_buffer(&self, device: DeviceHandle, size: u64) -> Result<BufferHandle>;

    fn read_readback_buffer(&self, buffer: BufferHandle, output: &mut [u8]) -> Result<()>;

    fn free_readback_buffer(&self, buffer: BufferHandle);

    fn query_texture_copy_footprint(
        &self,
        device: DeviceHandle,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<TextureCopyFootprint>;

    fn alloc_texture_readback_staging(
        &self,
        device: DeviceHandle,
        layout: TextureCopyFootprint,
    ) -> Result<BufferHandle>;

    fn read_texture_readback_staging(
        &self,
        buffer: BufferHandle,
        layout: TextureCopyFootprint,
        output: &mut [u8],
    ) -> Result<()>;

    fn buffer_bindless_index(&self, buffer: BufferHandle) -> Option<u32>;

    fn buffer_bindless_srv_index(&self, buffer: BufferHandle) -> Option<u32>;

    fn create_shader_with_paths(
        &self,
        device: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
    ) -> Result<ShaderHandle>;

    fn create_shader_with_checks(
        &self,
        device: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
        layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    ) -> Result<ShaderHandle>;

    fn destroy_shader(&self, shader: ShaderHandle);

    fn create_texture(
        &self,
        device: DeviceHandle,
        extent: TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle>;

    fn create_texture_pooled(
        &self,
        device: DeviceHandle,
        extent: TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle>;

    fn write_texture_region(
        &self,
        texture: TextureHandle,
        region: TextureRegion,
        data: &[u8],
    ) -> Result<()>;

    fn destroy_texture(&self, texture: TextureHandle);

    fn import_external_texture(
        &self,
        device: DeviceHandle,
        desc: &crate::external_import::ExternalImportDesc<'_>,
    ) -> Result<Vec<TextureHandle>>;

    fn set_texture_debug_name(&self, handle: TextureHandle, name: &str);

    fn set_buffer_debug_name(&self, handle: BufferHandle, name: &str);

    fn set_sampler_debug_name(&self, handle: SamplerHandle, name: &str);

    fn texture_bindless_index(&self, texture: TextureHandle, mip_level: u32) -> Option<u32>;

    fn texture_bindless_sampled_index(&self, texture: TextureHandle) -> Option<u32>;

    fn create_sampler(&self, device: DeviceHandle, desc: &SamplerDesc<'_>)
    -> Result<SamplerHandle>;

    fn destroy_sampler(&self, sampler: SamplerHandle);

    fn sampler_bindless_index(&self, sampler: SamplerHandle) -> Option<u32>;

    fn create_acceleration_structure(
        &self,
        device: DeviceHandle,
        desc: &GpuAccelCreate,
    ) -> Result<AccelerationStructureHandle>;

    fn destroy_acceleration_structure(&self, accel: AccelerationStructureHandle);

    fn accel_bindless_index(&self, accel: AccelerationStructureHandle) -> Option<u32>;

    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue;

    fn poll_signals(
        &self,
        ctx: ContextHandle,
        progress: crate::timeline::TimelineValue,
    ) -> Vec<crate::signal::QueuedSignal>;

    fn create_compute_pipeline(
        &self,
        device: DeviceHandle,
        compute_shader: ShaderHandle,
        debug_name: Option<&str>,
    ) -> Result<ComputePipelineHandle>;

    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineHandle);

    fn compute_shader_target(&self) -> Option<crate::slang::ShaderTarget>;

    fn seed_compute_stage(
        &self,
        shader: ShaderHandle,
        bytecode: &[u8],
        reflection: crate::slang::ShaderReflection,
    ) -> Result<()>;

    fn unlocked_compute_prepare(&self, shader: ShaderHandle) -> Option<UnlockedComputePrepare>;

    fn seed_compute_pipeline(
        &self,
        shader: ShaderHandle,
        prepared: Box<dyn std::any::Any + Send>,
    ) -> Result<()>;

    fn create_ray_tracing_pipeline(
        &self,
        device: DeviceHandle,
        desc: GpuRayTracingPipelineDesc,
        debug_name: Option<&str>,
    ) -> Result<RayTracingPipelineHandle>;

    fn destroy_ray_tracing_pipeline(&self, pipeline: RayTracingPipelineHandle);

    fn reset_buffer_heaps(&self, device: DeviceHandle);

    fn ensure_buffer_heap_capacity(&self, device: DeviceHandle, min_capacity: u64);

    fn compact_overflow_heaps(&self, device: DeviceHandle);

    fn release_idle_shader_compiler(&self);

    fn available_bindless_slots(
        &self,
        device: DeviceHandle,
        category: crate::types::ResourceCategory,
    ) -> u32;

    fn max_bindless_slots_per_category(
        &self,
        device: DeviceHandle,
        category: crate::types::ResourceCategory,
    ) -> u32;

    fn limit_storage_binding_range(&self, device: DeviceHandle, bytes: u64);

    fn max_submission_contexts(&self, device: DeviceHandle) -> u32;

    fn buffer_page_size(&self, device: DeviceHandle) -> Option<std::num::NonZeroU64>;

    fn deferred_deletion_pending_count(&self, ctx: ContextHandle) -> usize;

    fn device_deferred_deletion_pending_count(&self, device: DeviceHandle) -> usize;

    fn buffer_heap_stats(&self, device: DeviceHandle) -> Option<BufferHeapStats>;

    fn texture_heap_stats(&self, device: DeviceHandle) -> Option<TextureHeapStats>;

    fn in_flight_command_buffer_count(&self, ctx: ContextHandle) -> usize;

    fn retained_pressure(
        &self,
        ctx: ContextHandle,
        device: DeviceHandle,
    ) -> super::super::RetainedPressureRaw;

    /// See `GpuBackendMut::slot_exhaustion_blockers`.
    fn slot_exhaustion_blockers(&self, device: DeviceHandle) -> Vec<(ContextHandle, u64)>;

    fn take_timeline_submission_epoch_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<submission_worker::SubmissionEpochWait>>;

    fn take_timeline_blocking_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<Box<dyn TimelineBlockingWait>>>;

    fn finish_timeline_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()>;

    fn clone_context_submit_session(
        &self,
        ctx: ContextHandle,
    ) -> Result<std::sync::Arc<dyn ContextSubmitSession>>;
}
