//! The `GpuBackendMut` trait each API (Vulkan, Metal, DX12) implements.

use super::gpu_command::{GpuAccelCreate, GpuCommand, GpuRayTracingPipelineDesc, GraphCommand};
use super::render_command::SubmitSync;
use super::traits::{
    ContextDeferredDeletionFlush, ContextDestroyHandle, ContextGpuProgress,
    ContextReclamationScope, GpuBackendGraphics, GpuBackendGraphicsMut, GpuBackendSubmitSession,
    GpuBackendTimelineWait, NoOpReclamationScope, UnlockedComputePrepare,
};
use super::{
    AccelerationStructureHandle, AdapterInfo, BufferHandle, BufferHeapStats, ComputePipelineHandle,
    ContextHandle, DeviceHandle, RayTracingPipelineHandle, SamplerHandle, ShaderHandle,
    TextureCopyFootprint, TextureExtent, TextureHandle, TextureHeapStats, TextureRegion,
    VideoMemoryInfo,
};
use crate::types::{
    BackendType, BufferFlags, BufferKind, SamplerDesc, TextureFlags, TextureFormat, TextureKind,
};
use anyhow::Result;

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy backend entry points are retained for backend implementations; the public API submits through ContextSubmitSession"
    )
)]
/// Caller-supplied device capacities from `RuntimeDescriptor`,
/// resolved against backend limits at device creation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceCreateParams {
    pub bindless_capacity: Option<std::num::NonZeroU32>,
    pub retained_memory_budget: Option<std::num::NonZeroU64>,
}

impl DeviceCreateParams {
    /// Retained-memory budget every staging/heap pool of the device
    /// trims against; `None` resolves to the single default.
    pub fn retained_budget(self) -> u64 {
        self.retained_memory_budget
            .unwrap_or(crate::runtime::DEFAULT_RETAINED_MEMORY_BUDGET)
            .get()
    }
}

#[expect(private_bounds)]
pub trait GpuBackendMut:
    Send
    + Sync
    + GpuBackendTimelineWait
    + GpuBackendGraphics
    + GpuBackendGraphicsMut
    + GpuBackendSubmitSession
{
    #[cfg(test)]
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;

    fn backend_type(&self) -> BackendType;

    fn validation(&self) -> crate::validation_env::Validation;

    fn enumerate_adapters(&self) -> Vec<AdapterInfo>;

    fn adapter_capabilities(&self, adapter_id: u32) -> crate::runtime::RuntimeCapabilities {
        let _ = adapter_id;
        crate::runtime::RuntimeCapabilities::default()
    }

    fn create_device(
        &mut self,
        adapter_id: u32,
        params: DeviceCreateParams,
    ) -> Result<DeviceHandle>;
    fn destroy_device(&mut self, device: DeviceHandle);
    fn is_device_valid(&self, device: DeviceHandle) -> bool;

    fn device_wait_idle(&mut self, device: DeviceHandle) -> Result<()>;

    fn create_context(&mut self, device: DeviceHandle) -> Result<ContextHandle>;

    /// Detach under a brief lock; release it before wait/finish. Prefer [`destroy_context`] when holding the wrapper.
    #[doc(hidden)]
    fn detach_context_for_destroy(
        &mut self,
        ctx: ContextHandle,
    ) -> Option<Box<dyn ContextDestroyHandle>>;

    #[doc(hidden)]
    fn clone_context_deletion_flush(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn ContextDeferredDeletionFlush>>;

    #[doc(hidden)]
    fn clone_context_gpu_progress(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn ContextGpuProgress>> {
        let _ = ctx;
        None
    }

    #[doc(hidden)]
    fn clone_context_gpu_timing(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<crate::context::GpuTimingAccumulator> {
        let _ = ctx;
        std::sync::Arc::default()
    }

    #[doc(hidden)]
    fn clone_context_reclamation_scope(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<dyn ContextReclamationScope> {
        let _ = ctx;
        std::sync::Arc::new(NoOpReclamationScope)
    }

    /// Set atomically on device loss so the render loop can poll without a lock.
    /// Default `false` for backends that have not wired the flag.
    fn is_device_lost(&self, _device: DeviceHandle) -> bool {
        false
    }

    /// DX12 returns DXGI segment info; other backends default to `None`.
    fn query_video_memory(&self, _device: DeviceHandle) -> Option<VideoMemoryInfo> {
        None
    }

    fn create_buffer(
        &mut self,
        device: DeviceHandle,
        size: u64,
        access: BufferKind,
        element_stride: Option<u32>,
        flags: BufferFlags,
    ) -> Result<BufferHandle>;

    fn destroy_buffer(&mut self, buffer: BufferHandle);
    fn write_buffer(&mut self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()>;
    fn alloc_readback_buffer(&mut self, device: DeviceHandle, size: u64) -> Result<BufferHandle>;
    fn read_readback_buffer(&self, buffer: BufferHandle, output: &mut [u8]) -> Result<()>;
    fn free_readback_buffer(&mut self, buffer: BufferHandle);
    /// Uncompressed formats only in v1.
    fn query_texture_copy_footprint(
        &self,
        device: DeviceHandle,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<TextureCopyFootprint>;
    fn alloc_texture_readback_staging(
        &mut self,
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
    /// SRV (read-only) index for `StructuredBuffer<T>`; DX12 scattered buffers have separate UAV/SRV
    /// descriptors, unified backends fall back to the primary index.
    fn buffer_bindless_srv_index(&self, buffer: BufferHandle) -> Option<u32>;

    fn create_shader_with_paths(
        &mut self,
        device: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
    ) -> Result<ShaderHandle>;

    /// Like [`Self::create_shader_with_paths`], validating structs against reflection on first
    /// compile. Default: non-empty `layout_checks` is an error.
    fn create_shader_with_checks(
        &mut self,
        device: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
        layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    ) -> Result<ShaderHandle> {
        if layout_checks.is_empty() {
            self.create_shader_with_paths(
                device,
                slang_source,
                search_paths,
                defines,
                optimization_level,
            )
        } else {
            anyhow::bail!("Layout validation requires the Vulkan, DX12, or Metal backend")
        }
    }

    fn destroy_shader(&mut self, shader: ShaderHandle);

    /// Backends without multi-level support reject `mip_levels > 1`.
    fn create_texture(
        &mut self,
        device: DeviceHandle,
        extent: TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle>;
    /// For pool-recycled textures; backends may use shared heaps, default is a regular texture.
    fn create_texture_pooled(
        &mut self,
        device: DeviceHandle,
        extent: TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle> {
        self.create_texture(device, extent, format, access, flags)
    }
    /// Data must match `region.width * region.height * bpp`.
    fn write_texture_region(
        &mut self,
        texture: TextureHandle,
        region: TextureRegion,
        data: &[u8],
    ) -> Result<()>;
    fn destroy_texture(&mut self, texture: TextureHandle);
    /// One texture per plane. Default unsupported; gated on `RuntimeFeatures::EXTERNAL_TEXTURE`.
    fn import_external_texture(
        &mut self,
        _device: DeviceHandle,
        _desc: &crate::types::ExternalTextureDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        anyhow::bail!("external texture import is not supported by this backend")
    }
    /// Forwarded to the API's debug naming; default no-op, so callers need no feature gate.
    fn set_texture_debug_name(&mut self, _handle: TextureHandle, _name: &str) {}
    /// Storage: UAV slot of `mip_level`. Sampled-only: SRV slot at level 0. `None` if unregistered
    /// or no slot for the level.
    fn texture_bindless_index(&self, texture: TextureHandle, mip_level: u32) -> Option<u32>;

    /// Sampled-pool (SRV) index covering all mips; `None` without an SRV slot.
    fn texture_bindless_sampled_index(&self, texture: TextureHandle) -> Option<u32>;

    fn create_sampler(&mut self, device: DeviceHandle, desc: &SamplerDesc)
    -> Result<SamplerHandle>;
    fn destroy_sampler(&mut self, sampler: SamplerHandle);
    fn sampler_bindless_index(&self, sampler: SamplerHandle) -> Option<u32>;

    /// Default: unsupported on this backend.
    fn create_acceleration_structure(
        &mut self,
        device: DeviceHandle,
        desc: &GpuAccelCreate,
    ) -> Result<AccelerationStructureHandle> {
        let _ = (device, desc);
        anyhow::bail!("acceleration structures are not supported on this backend")
    }

    fn destroy_acceleration_structure(&mut self, accel: AccelerationStructureHandle) {
        let _ = accel;
    }

    fn accel_bindless_index(&self, accel: AccelerationStructureHandle) -> Option<u32> {
        let _ = accel;
        None
    }

    /// `value` is done when `gpu_progress() >= value`.
    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue;

    /// `progress` is the caller's lock-free value, avoiding a timeline re-query under the mutex.
    fn poll_signals(
        &mut self,
        ctx: ContextHandle,
        progress: crate::timeline::TimelineValue,
    ) -> Vec<crate::signal::QueuedSignal>;

    fn wait_until(
        &mut self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()> {
        if let Some(wait) = self.take_timeline_blocking_wait(ctx, value)? {
            wait.block()?;
        }
        self.finish_timeline_wait(ctx, value)
    }

    /// With `sync`, emits scoped prologue barriers/waits instead of the legacy blanket acquire.
    fn submit_standalone(
        &mut self,
        ctx: ContextHandle,
        commands: Vec<GpuCommand>,
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue>;

    /// Default is correct but stalls on CPU between batches/passes; backends should override to
    /// record one command buffer with GPU barriers (Metal, Vulkan, DX12 do).
    fn submit_graph(
        &mut self,
        ctx: ContextHandle,
        commands: Vec<GraphCommand>,
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        let mut batch: Vec<GpuCommand> = Vec::new();
        let mut last_tv = self.gpu_progress(ctx);
        for cmd in commands {
            match cmd {
                GraphCommand::Compute(c) => batch.push(c),
                GraphCommand::Render {
                    target,
                    colors,
                    commands: render_cmds,
                    ..
                } => {
                    #[cfg(feature = "graphics")]
                    {
                        if !batch.is_empty() {
                            last_tv =
                                self.submit_standalone(ctx, std::mem::take(&mut batch), sync)?;
                            self.wait_until(ctx, last_tv)?;
                        }
                        let device = self.context_device(ctx)?;
                        self.render_to_target(device, target, &colors, &render_cmds)?;
                        last_tv = self.submit_standalone(ctx, Vec::new(), sync)?;
                    }
                    #[cfg(not(feature = "graphics"))]
                    {
                        let _ = (target, colors, render_cmds);
                        anyhow::bail!("render graph commands require the `graphics` feature");
                    }
                }
            }
        }
        if !batch.is_empty() {
            last_tv = self.submit_standalone(ctx, batch, sync)?;
        }
        Ok(last_tv)
    }

    fn context_device(&self, ctx: ContextHandle) -> Result<DeviceHandle>;

    /// `debug_name` labels the PSO (and Metal function); `None` uses a generic fallback.
    fn create_compute_pipeline(
        &mut self,
        device: DeviceHandle,
        compute_shader: ShaderHandle,
        debug_name: Option<&str>,
    ) -> Result<ComputePipelineHandle>;

    fn destroy_compute_pipeline(&mut self, pipeline: ComputePipelineHandle);

    /// `None` (default): the frontend must not compile (mock reports Vulkan but runs no Slang).
    /// Vulkan/DX12 return their target and implement [`Self::seed_compute_stage`].
    fn compute_shader_target(&self) -> Option<crate::slang::ShaderTarget> {
        None
    }

    /// Install frontend-compiled bytecode/reflection so creation hits the cache. Default no-op: recompile under lock.
    fn seed_compute_stage(
        &mut self,
        _shader: ShaderHandle,
        _bytecode: &[u8],
        _reflection: crate::slang::ShaderReflection,
    ) -> Result<()> {
        Ok(())
    }

    /// Prepare work run with the mutex released; output goes to [`Self::seed_compute_pipeline`]
    /// before creation. `None` leaves all work to `create_compute_pipeline`.
    fn unlocked_compute_prepare(&self, _shader: ShaderHandle) -> Option<UnlockedComputePrepare> {
        None
    }

    fn seed_compute_pipeline(
        &mut self,
        _shader: ShaderHandle,
        _prepared: Box<dyn std::any::Any + Send>,
    ) -> Result<()> {
        Ok(())
    }

    fn create_ray_tracing_pipeline(
        &mut self,
        device: DeviceHandle,
        desc: GpuRayTracingPipelineDesc,
        debug_name: Option<&str>,
    ) -> Result<RayTracingPipelineHandle> {
        let _ = (device, desc, debug_name);
        anyhow::bail!("ray tracing pipelines are not supported on this backend")
    }

    fn destroy_ray_tracing_pipeline(&mut self, pipeline: RayTracingPipelineHandle) {
        let _ = pipeline;
    }

    fn reset_buffer_heaps(&mut self, _device: DeviceHandle) {}

    /// Call after `reset_buffer_heaps`, before large allocations. No-op by default.
    fn ensure_buffer_heap_capacity(&mut self, _device: DeviceHandle, _min_capacity: u64) {}

    /// Safe after retired buffers/textures dropped. No-op by default.
    fn compact_overflow_heaps(&mut self, _device: DeviceHandle) {}

    /// Safe once lazy stages are resident; a later compile recreates the compiler. No-op by default.
    fn release_idle_shader_compiler(&mut self) {}

    /// `max - live`; slots pending GPU reclamation count live until recycled.
    /// Default `u32::MAX` (unlimited / untracked).
    fn available_bindless_slots(
        &self,
        _device: DeviceHandle,
        _category: crate::types::ResourceCategory,
    ) -> u32 {
        u32::MAX
    }

    /// Default `u32::MAX` (unlimited / untracked).
    fn max_bindless_slots_per_category(
        &self,
        _device: DeviceHandle,
        _category: crate::types::ResourceCategory,
    ) -> u32 {
        u32::MAX
    }

    /// Backends whose descriptors carry no range ignore it.
    fn limit_storage_binding_range(&mut self, _device: DeviceHandle, _bytes: u64) {}

    /// Contexts are not capped by queue count on any backend (Vulkan
    /// contexts beyond its compute queues share a queue); [`u32::MAX`].
    fn max_submission_contexts(&self, _device: DeviceHandle) -> u32 {
        u32::MAX
    }

    /// Measured sparse/tile buffer page size for this device, when the
    /// backend can only know it after device creation (Vulkan sparse
    /// block size). `None` keeps the adapter-reported
    /// `RuntimeCapabilities::buffer_page_size`.
    fn buffer_page_size(&self, _device: DeviceHandle) -> Option<u64> {
        None
    }

    #[doc(hidden)]
    fn deferred_deletion_pending_count(&self, _ctx: ContextHandle) -> usize {
        0
    }

    #[doc(hidden)]
    fn device_deferred_deletion_pending_count(&self, _device: DeviceHandle) -> usize {
        0
    }

    #[doc(hidden)]
    fn buffer_heap_stats(&self, _device: DeviceHandle) -> Option<BufferHeapStats> {
        None
    }

    #[doc(hidden)]
    fn texture_heap_stats(&self, _device: DeviceHandle) -> Option<TextureHeapStats> {
        None
    }

    #[doc(hidden)]
    fn in_flight_command_buffer_count(&self, _ctx: ContextHandle) -> usize {
        0
    }

    /// Submissions whose retirement may free bindless slots on
    /// `device`: unfulfilled requirements of the slot-reclamation
    /// queue plus the device deletion queue (slots held there reach
    /// the slot queue only when the deletion drains), max seq per
    /// context. Exhaustion-only `O(pending)` scan; over-approximation
    /// is fine, but every pair must name a live context and a seq it
    /// will actually signal, or the frontend wait hangs. Default:
    /// no tracked slots (mock), so exhaustion is immediately final.
    fn slot_exhaustion_blockers(&self, _device: DeviceHandle) -> Vec<(ContextHandle, u64)> {
        Vec::new()
    }

    /// Retained (deferred-deletion) pressure for `ctx` plus its device:
    /// pending entry count, estimated pending bytes, and the oldest
    /// pending epoch on the context deletion queue. The default sums
    /// the existing pending counts and reports no bytes/epoch;
    /// backends with sized deletion queues override it.
    fn retained_pressure(&self, ctx: ContextHandle, device: DeviceHandle) -> RetainedPressureRaw {
        RetainedPressureRaw {
            pending_count: self
                .deferred_deletion_pending_count(ctx)
                .saturating_add(self.device_deferred_deletion_pending_count(device)),
            pending_bytes: 0,
            oldest_epoch: None,
        }
    }
}

/// Backend retained-pressure snapshot; see
/// [`GpuBackendMut::retained_pressure`]. `pending_bytes` is an
/// estimate (resource sizes recorded at destroy time; entries queued
/// without a size count as 0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetainedPressureRaw {
    pub pending_count: usize,
    pub pending_bytes: u64,
    /// Oldest pending epoch on the context deletion queue, on that
    /// context's timeline.
    pub oldest_epoch: Option<u64>,
}
