//! Thread-safe backend facade: [`GpuBackend`] takes `&self`; [`SerialBackend`] adapts a
//! [`GpuBackendMut`] backend behind one mutex until each backend is natively concurrent.

use super::{
    AccelerationStructureHandle, AdapterInfo, Arc, BackendType, BufferFlags, BufferHandle,
    BufferHeapStats, BufferKind, ComputePipelineHandle, ContextDeferredDeletionFlush,
    ContextDestroyHandle, ContextGpuProgress, ContextHandle, ContextReclamationScope,
    ContextSubmitSession, DeviceHandle, GpuAccelCreate, GpuBackendMut, GpuRayTracingPipelineDesc,
    MutexExt, RayTracingPipelineHandle, Result, SamplerDesc, SamplerHandle, ShaderHandle,
    TextureCopyFootprint, TextureExtent, TextureFlags, TextureFormat, TextureHandle,
    TextureHeapStats, TextureKind, TextureRegion, TimelineBlockingWait, UnlockedComputePrepare,
    VideoMemoryInfo, run_context_destroy, submission_worker,
};
#[cfg(feature = "graphics")]
use super::{
    FrameToken, GpuMeshPipelineDesc, PipelineHandle, PresentFinishState, PresentGpuWork,
    PresentMode, RenderTargetHandle, SurfaceHandle,
};
use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard, TryLockError};

/// Shared backend handle. Callers do not manage the backend mutex directly.
pub type SharedBackend = Arc<dyn GpuBackend>;

/// `&self` backend interface. Implementations own their synchronization.
///
/// Destroy methods must be safe to call from resource `Drop`, including while another
/// backend operation (or a `with_any_mut` callback) holds the backend lock on the same
/// thread. Implementations may therefore defer the concrete destroy until the lock is
/// available; deferred destroys run before the next backend operation and on backend
/// shutdown. The concrete backend remains responsible for GPU retirement deferral.
pub trait GpuBackend: Send + Sync {
    /// Run `f` on the concrete backend (test hook for downcasting).
    #[cfg(test)]
    fn with_any_mut(&self, f: &mut dyn FnMut(&mut dyn std::any::Any));

    fn backend_type(&self) -> BackendType;

    fn validation(&self) -> crate::validation_env::Validation;

    fn enumerate_adapters(&self) -> Vec<AdapterInfo>;

    fn adapter_capabilities(&self, adapter_id: u32) -> crate::runtime::RuntimeCapabilities;

    fn create_device(&self, adapter_id: u32) -> Result<DeviceHandle>;

    fn destroy_device(&self, device: DeviceHandle);

    fn is_device_valid(&self, device: DeviceHandle) -> bool;

    fn device_wait_idle(&self, device: DeviceHandle) -> Result<()>;

    fn create_context(&self, device: DeviceHandle) -> Result<ContextHandle>;

    fn detach_context_for_destroy(
        &self,
        ctx: ContextHandle,
    ) -> Option<Box<dyn ContextDestroyHandle>>;

    /// Destroy a context, deferring if the backend lock is currently held.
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

    #[cfg(feature = "graphics")]
    fn create_pipeline(
        &self,
        device: DeviceHandle,
        vertex_shader: ShaderHandle,
        fragment_shader: ShaderHandle,
        raster: &crate::backend::shared::PipelineDesc<'_>,
    ) -> Result<PipelineHandle>;

    #[cfg(feature = "graphics")]
    fn destroy_pipeline(&self, pipeline: PipelineHandle);

    #[cfg(feature = "graphics")]
    fn create_render_target_with_depth(
        &self,
        device: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle>;

    #[cfg(feature = "graphics")]
    fn render_target_texture(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle>;

    #[cfg(feature = "graphics")]
    fn destroy_render_target(&self, target: RenderTargetHandle);

    fn create_texture(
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
        desc: &crate::types::ExternalTextureDesc<'_>,
    ) -> Result<Vec<TextureHandle>>;

    fn set_texture_debug_name(&self, handle: TextureHandle, name: &str);

    fn texture_bindless_index(&self, texture: TextureHandle, mip_level: u32) -> Option<u32>;

    fn texture_bindless_sampled_index(&self, texture: TextureHandle) -> Option<u32>;

    fn create_sampler(&self, device: DeviceHandle, desc: &SamplerDesc) -> Result<SamplerHandle>;

    fn destroy_sampler(&self, sampler: SamplerHandle);

    fn sampler_bindless_index(&self, sampler: SamplerHandle) -> Option<u32>;

    fn create_acceleration_structure(
        &self,
        device: DeviceHandle,
        desc: &GpuAccelCreate,
    ) -> Result<AccelerationStructureHandle>;

    fn destroy_acceleration_structure(&self, accel: AccelerationStructureHandle);

    fn accel_bindless_index(&self, accel: AccelerationStructureHandle) -> Option<u32>;

    #[cfg(feature = "graphics")]
    fn create_surface(
        &self,
        device: DeviceHandle,
        window: &dyn raw_window_handle::HasWindowHandle,
        display: &dyn raw_window_handle::HasDisplayHandle,
        config: &crate::types::SurfaceConfig,
    ) -> Result<SurfaceHandle>;

    #[cfg(feature = "graphics")]
    fn destroy_surface(&self, surface: SurfaceHandle);

    #[cfg(feature = "graphics")]
    fn surface_resize(&self, surface: SurfaceHandle, width: u32, height: u32) -> Result<()>;

    #[cfg(feature = "graphics")]
    fn surface_size(&self, surface: SurfaceHandle) -> (u32, u32);

    #[cfg(feature = "graphics")]
    fn surface_format(&self, surface: SurfaceHandle) -> TextureFormat;

    #[cfg(feature = "graphics")]
    fn surface_capabilities(
        &self,
        surface: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities>;

    #[cfg(feature = "graphics")]
    fn surface_take_suboptimal(&self, surface: SurfaceHandle) -> bool;

    #[cfg(feature = "graphics")]
    fn surface_set_present_mode(&self, surface: SurfaceHandle, mode: PresentMode) -> Result<()>;

    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue;

    fn poll_signals(
        &self,
        ctx: ContextHandle,
        progress: crate::timeline::TimelineValue,
    ) -> Vec<crate::signal::QueuedSignal>;

    #[cfg(feature = "graphics")]
    fn begin_frame(
        &self,
        surface: SurfaceHandle,
        ctx: ContextHandle,
    ) -> Result<(FrameToken, TextureHandle)>;

    #[cfg(feature = "graphics")]
    fn submit_frame(&self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue>;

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

    #[cfg(feature = "graphics")]
    fn create_mesh_pipeline(
        &self,
        device: DeviceHandle,
        desc: GpuMeshPipelineDesc,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        depth_stencil: Option<&crate::types::DepthStencilState>,
        debug_name: Option<&str>,
    ) -> Result<PipelineHandle>;

    #[cfg(feature = "graphics")]
    fn set_shader_stage_slot_remap(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
        remap: std::collections::HashMap<String, u32>,
    );

    #[cfg(feature = "graphics")]
    fn compile_shader_stage(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Result<()>;

    #[cfg(feature = "graphics")]
    fn shader_stage_interface(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Option<crate::slang::graphics_link::StageInterface>;

    #[cfg(feature = "graphics")]
    fn apply_graphics_resource_contract(
        &self,
        pipeline: PipelineHandle,
        contract: &crate::slang::graphics_link::PipelineResourceContract,
    );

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

    fn deferred_deletion_pending_count(&self, ctx: ContextHandle) -> usize;

    fn device_deferred_deletion_pending_count(&self, device: DeviceHandle) -> usize;

    fn buffer_heap_stats(&self, device: DeviceHandle) -> Option<BufferHeapStats>;

    fn texture_heap_stats(&self, device: DeviceHandle) -> Option<TextureHeapStats>;

    fn in_flight_command_buffer_count(&self, ctx: ContextHandle) -> usize;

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

    #[cfg(feature = "graphics")]
    fn take_present_gpu_work(
        &self,
        frame: FrameToken,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<Box<dyn PresentGpuWork>>;

    #[cfg(feature = "graphics")]
    fn finish_present(
        &self,
        finish: PresentFinishState,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<crate::timeline::TimelineValue>;

    fn clone_context_submit_session(
        &self,
        ctx: ContextHandle,
    ) -> Result<std::sync::Arc<dyn ContextSubmitSession>>;
}

/// A destroy deferred because the backend mutex was held when `Drop` ran.
///
/// The queue lives outside the backend mutex, so enqueueing never waits for a backend
/// operation (or a `with_any_mut` callback) on another thread, and never deadlocks when
/// the current thread already holds that mutex. Items are executed FIFO.
enum DeferredDestroy {
    Device(DeviceHandle),
    Context(ContextHandle),
    Buffer(BufferHandle),
    ReadbackBuffer(BufferHandle),
    Shader(ShaderHandle),
    #[cfg(feature = "graphics")]
    Pipeline(PipelineHandle),
    #[cfg(feature = "graphics")]
    RenderTarget(RenderTargetHandle),
    Texture(TextureHandle),
    Sampler(SamplerHandle),
    AccelerationStructure(AccelerationStructureHandle),
    #[cfg(feature = "graphics")]
    Surface(SurfaceHandle),
    ComputePipeline(ComputePipelineHandle),
    RayTracingPipeline(RayTracingPipelineHandle),
}

/// Serializes a [`GpuBackendMut`] backend behind one mutex.
///
/// Non-destroy operations take the mutex directly. Destroy operations enqueue onto a
/// separate FIFO queue and then try to drain it: if the mutex is free the destroy runs
/// synchronously as before; if it is held (by this thread's `with_any_mut` callback or
/// by another thread) the destroy runs before the next backend operation, after the
/// callback returns, or when this backend is dropped, whichever comes first.
pub struct SerialBackend {
    inner: Arc<Mutex<Box<dyn GpuBackendMut>>>,
    deferred_destroys: Mutex<VecDeque<DeferredDestroy>>,
}

impl SerialBackend {
    /// Wrap `backend` as a [`SharedBackend`].
    #[must_use]
    pub fn shared(backend: Box<dyn GpuBackendMut>) -> SharedBackend {
        Self::from_shared(Arc::new(Mutex::new(backend)))
    }

    /// Wrap an already shared backend as a [`SharedBackend`].
    #[must_use]
    pub fn from_shared(inner: Arc<Mutex<Box<dyn GpuBackendMut>>>) -> SharedBackend {
        Arc::new(Self {
            inner,
            deferred_destroys: Mutex::new(VecDeque::new()),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Box<dyn GpuBackendMut>> {
        self.drain_deferred_destroys(self.inner.lock_unpoisoned())
    }

    fn enqueue_destroy(&self, destroy: DeferredDestroy) {
        self.deferred_destroys.lock_unpoisoned().push_back(destroy);
        self.try_drain_deferred_destroys();
    }

    fn try_drain_deferred_destroys(&self) {
        match self.inner.try_lock() {
            Ok(guard) => drop(self.drain_deferred_destroys(guard)),
            Err(TryLockError::Poisoned(error)) => {
                drop(self.drain_deferred_destroys(error.into_inner()));
            }
            Err(TryLockError::WouldBlock) => {}
        }
    }

    /// Execute queued destroys FIFO, returning the backend guard for the caller's own
    /// operation so no queued destroy is overtaken by a later backend call.
    fn drain_deferred_destroys<'a>(
        &'a self,
        mut guard: MutexGuard<'a, Box<dyn GpuBackendMut>>,
    ) -> MutexGuard<'a, Box<dyn GpuBackendMut>> {
        loop {
            // Pop one at a time without holding the queue lock across backend code:
            // a destroy may drop further resources, whose destroys enqueue (and fail
            // to re-take the backend mutex) and are then picked up by this loop.
            let Some(destroy) = self.deferred_destroys.lock_unpoisoned().pop_front() else {
                return guard;
            };
            match destroy {
                DeferredDestroy::Device(device) => guard.destroy_device(device),
                DeferredDestroy::Context(ctx) => {
                    // Match `destroy_context`: detach under the lock, then wait/finish
                    // without holding it, then re-acquire and keep draining.
                    let handle = guard.detach_context_for_destroy(ctx);
                    drop(guard);
                    if let Some(handle) = handle {
                        run_context_destroy(handle);
                    }
                    guard = self.inner.lock_unpoisoned();
                }
                DeferredDestroy::Buffer(buffer) => guard.destroy_buffer(buffer),
                DeferredDestroy::ReadbackBuffer(buffer) => guard.free_readback_buffer(buffer),
                DeferredDestroy::Shader(shader) => guard.destroy_shader(shader),
                #[cfg(feature = "graphics")]
                DeferredDestroy::Pipeline(pipeline) => guard.destroy_pipeline(pipeline),
                #[cfg(feature = "graphics")]
                DeferredDestroy::RenderTarget(target) => guard.destroy_render_target(target),
                DeferredDestroy::Texture(texture) => guard.destroy_texture(texture),
                DeferredDestroy::Sampler(sampler) => guard.destroy_sampler(sampler),
                DeferredDestroy::AccelerationStructure(accel) => {
                    guard.destroy_acceleration_structure(accel);
                }
                #[cfg(feature = "graphics")]
                DeferredDestroy::Surface(surface) => guard.destroy_surface(surface),
                DeferredDestroy::ComputePipeline(pipeline) => {
                    guard.destroy_compute_pipeline(pipeline);
                }
                DeferredDestroy::RayTracingPipeline(pipeline) => {
                    guard.destroy_ray_tracing_pipeline(pipeline);
                }
            }
        }
    }
}

impl Drop for SerialBackend {
    fn drop(&mut self) {
        // Shutdown must not leak queued destroys. Blocking here is safe: any backend
        // call in progress holds an `Arc` to this backend, so the last reference
        // cannot be dropped from inside such a call in safe code.
        if !self.deferred_destroys.lock_unpoisoned().is_empty() {
            drop(self.drain_deferred_destroys(self.inner.lock_unpoisoned()));
        }
    }
}

impl GpuBackend for SerialBackend {
    #[cfg(test)]
    fn with_any_mut(&self, f: &mut dyn FnMut(&mut dyn std::any::Any)) {
        let mut guard = self.lock();
        f(guard.as_any_mut());
        // Resources dropped by the callback queued their destroys instead of
        // deadlocking on the lock this call holds; run them before returning.
        drop(self.drain_deferred_destroys(guard));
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

    fn create_device(&self, adapter_id: u32) -> Result<DeviceHandle> {
        self.lock().create_device(adapter_id)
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

    #[cfg(feature = "graphics")]
    fn create_pipeline(
        &self,
        device: DeviceHandle,
        vertex_shader: ShaderHandle,
        fragment_shader: ShaderHandle,
        raster: &crate::backend::shared::PipelineDesc<'_>,
    ) -> Result<PipelineHandle> {
        self.lock()
            .create_pipeline(device, vertex_shader, fragment_shader, raster)
    }

    #[cfg(feature = "graphics")]
    fn destroy_pipeline(&self, pipeline: PipelineHandle) {
        self.enqueue_destroy(DeferredDestroy::Pipeline(pipeline));
    }

    #[cfg(feature = "graphics")]
    fn create_render_target_with_depth(
        &self,
        device: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle> {
        self.lock().create_render_target_with_depth(device, spec)
    }

    #[cfg(feature = "graphics")]
    fn render_target_texture(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle> {
        self.lock().render_target_texture(target, index)
    }

    #[cfg(feature = "graphics")]
    fn destroy_render_target(&self, target: RenderTargetHandle) {
        self.enqueue_destroy(DeferredDestroy::RenderTarget(target));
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
        desc: &crate::types::ExternalTextureDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        self.lock().import_external_texture(device, desc)
    }

    fn set_texture_debug_name(&self, handle: TextureHandle, name: &str) {
        self.lock().set_texture_debug_name(handle, name);
    }

    fn texture_bindless_index(&self, texture: TextureHandle, mip_level: u32) -> Option<u32> {
        self.lock().texture_bindless_index(texture, mip_level)
    }

    fn texture_bindless_sampled_index(&self, texture: TextureHandle) -> Option<u32> {
        self.lock().texture_bindless_sampled_index(texture)
    }

    fn create_sampler(&self, device: DeviceHandle, desc: &SamplerDesc) -> Result<SamplerHandle> {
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

    #[cfg(feature = "graphics")]
    fn create_surface(
        &self,
        device: DeviceHandle,
        window: &dyn raw_window_handle::HasWindowHandle,
        display: &dyn raw_window_handle::HasDisplayHandle,
        config: &crate::types::SurfaceConfig,
    ) -> Result<SurfaceHandle> {
        self.lock().create_surface(device, window, display, config)
    }

    #[cfg(feature = "graphics")]
    fn destroy_surface(&self, surface: SurfaceHandle) {
        self.enqueue_destroy(DeferredDestroy::Surface(surface));
    }

    #[cfg(feature = "graphics")]
    fn surface_resize(&self, surface: SurfaceHandle, width: u32, height: u32) -> Result<()> {
        self.lock().surface_resize(surface, width, height)
    }

    #[cfg(feature = "graphics")]
    fn surface_size(&self, surface: SurfaceHandle) -> (u32, u32) {
        self.lock().surface_size(surface)
    }

    #[cfg(feature = "graphics")]
    fn surface_format(&self, surface: SurfaceHandle) -> TextureFormat {
        self.lock().surface_format(surface)
    }

    #[cfg(feature = "graphics")]
    fn surface_capabilities(
        &self,
        surface: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities> {
        self.lock().surface_capabilities(surface)
    }

    #[cfg(feature = "graphics")]
    fn surface_take_suboptimal(&self, surface: SurfaceHandle) -> bool {
        self.lock().surface_take_suboptimal(surface)
    }

    #[cfg(feature = "graphics")]
    fn surface_set_present_mode(&self, surface: SurfaceHandle, mode: PresentMode) -> Result<()> {
        self.lock().surface_set_present_mode(surface, mode)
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

    #[cfg(feature = "graphics")]
    fn begin_frame(
        &self,
        surface: SurfaceHandle,
        ctx: ContextHandle,
    ) -> Result<(FrameToken, TextureHandle)> {
        self.lock().begin_frame(surface, ctx)
    }

    #[cfg(feature = "graphics")]
    fn submit_frame(&self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue> {
        self.lock().submit_frame(frame)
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

    #[cfg(feature = "graphics")]
    fn create_mesh_pipeline(
        &self,
        device: DeviceHandle,
        desc: GpuMeshPipelineDesc,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        depth_stencil: Option<&crate::types::DepthStencilState>,
        debug_name: Option<&str>,
    ) -> Result<PipelineHandle> {
        self.lock()
            .create_mesh_pipeline(device, desc, raster, depth_stencil, debug_name)
    }

    #[cfg(feature = "graphics")]
    fn set_shader_stage_slot_remap(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
        remap: std::collections::HashMap<String, u32>,
    ) {
        self.lock()
            .set_shader_stage_slot_remap(shader, stage, remap);
    }

    #[cfg(feature = "graphics")]
    fn compile_shader_stage(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Result<()> {
        self.lock().compile_shader_stage(shader, stage)
    }

    #[cfg(feature = "graphics")]
    fn shader_stage_interface(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Option<crate::slang::graphics_link::StageInterface> {
        self.lock().shader_stage_interface(shader, stage)
    }

    #[cfg(feature = "graphics")]
    fn apply_graphics_resource_contract(
        &self,
        pipeline: PipelineHandle,
        contract: &crate::slang::graphics_link::PipelineResourceContract,
    ) {
        self.lock()
            .apply_graphics_resource_contract(pipeline, contract);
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

    #[cfg(feature = "graphics")]
    fn take_present_gpu_work(
        &self,
        frame: FrameToken,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<Box<dyn PresentGpuWork>> {
        self.lock().take_present_gpu_work(frame, submit_tv)
    }

    #[cfg(feature = "graphics")]
    fn finish_present(
        &self,
        finish: PresentFinishState,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<crate::timeline::TimelineValue> {
        self.lock().finish_present(finish, submit_tv)
    }

    fn clone_context_submit_session(
        &self,
        ctx: ContextHandle,
    ) -> Result<std::sync::Arc<dyn ContextSubmitSession>> {
        self.lock()
            .clone_context_submit_session(ctx, Arc::clone(&self.inner))
    }
}
