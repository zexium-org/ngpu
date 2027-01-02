use super::instance::{DEVICE_LIFETIME_LOCK, Dx12Backend};
use super::mut_helpers;
use super::waiters::{
    Dx12ContextDeferredDeletionFlush, Dx12ContextGpuProgress, Dx12ContextReclamationScope,
};
use super::{accel, buffer, compute, context, device, rt_pipeline, sampler, shader, texture};
use crate::backend::{
    AccelerationStructureHandle, BackendType, BufferHandle, BufferKind, ComputePipelineHandle,
    ContextHandle, DeviceHandle, GpuBackendMut, RayTracingPipelineHandle, SamplerHandle,
    ShaderHandle, TextureFlags, TextureFormat, TextureHandle, TextureKind,
};
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};

impl GpuBackendMut for Dx12Backend {
    #[cfg(test)]
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn backend_type(&self) -> BackendType {
        BackendType::Dx12
    }

    fn validation(&self) -> crate::validation_env::Validation {
        self.state.validation
    }

    fn compute_shader_target(&self) -> Option<crate::slang::ShaderTarget> {
        Some(crate::slang::ShaderTarget::Dxil)
    }

    fn seed_compute_stage(
        &mut self,
        shader: ShaderHandle,
        bytecode: &[u8],
        reflection: crate::slang::ShaderReflection,
    ) -> Result<()> {
        shader::seed_compute_stage(&self.state, shader, bytecode, reflection)
    }

    fn enumerate_adapters(&self) -> Vec<crate::backend::AdapterInfo> {
        device::enumerate(&self.state.adapters)
    }

    fn adapter_capabilities(&self, adapter_id: u32) -> crate::runtime::RuntimeCapabilities {
        device::adapter_capabilities(&self.state.adapters, adapter_id)
    }

    fn create_device(
        &mut self,
        adapter_id: u32,
        params: crate::backend::DeviceCreateParams,
    ) -> Result<DeviceHandle> {
        let _lifetime = DEVICE_LIFETIME_LOCK.lock_unpoisoned();
        device::create(&mut self.state, adapter_id, params)
    }

    fn destroy_device(&mut self, device_handle: DeviceHandle) {
        mut_helpers::destroy_device(self, device_handle);
    }

    fn device_wait_idle(&mut self, device_handle: DeviceHandle) -> Result<()> {
        let logical_device = self
            .state
            .devices
            .logical
            .get(&device_handle)
            .context("Invalid device handle")?
            .clone();
        self.wait_for_gpu(device_handle, &logical_device)
    }

    fn create_context(&mut self, device: DeviceHandle) -> Result<ContextHandle> {
        context::create(&mut self.state, device)
    }

    fn detach_context_for_destroy(
        &mut self,
        ctx: ContextHandle,
    ) -> Option<Box<dyn crate::backend::ContextDestroyHandle>> {
        context::detach_for_destroy(&self.state, ctx)
            .map(|work| Box::new(work) as Box<dyn crate::backend::ContextDestroyHandle>)
    }

    fn clone_context_deletion_flush(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn crate::backend::ContextDeferredDeletionFlush>> {
        let device_handle = self.context_device(ctx).ok()?;
        Some(std::sync::Arc::new(Dx12ContextDeferredDeletionFlush {
            ctx,
            sc: std::sync::Arc::clone(self.state.contexts.map.read_unpoisoned().get(&ctx)?),
            ld: std::sync::Arc::clone(self.state.devices.logical.get(&device_handle)?),
            context_fences: std::sync::Arc::clone(&self.state.contexts.fences),
        }))
    }

    fn clone_context_gpu_progress(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn crate::backend::ContextGpuProgress>> {
        self.state.contexts.map.read_unpoisoned().get(&ctx)?;
        Some(std::sync::Arc::new(Dx12ContextGpuProgress {
            ctx,
            context_fences: std::sync::Arc::clone(&self.state.contexts.fences),
        }))
    }

    fn clone_context_reclamation_scope(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<dyn crate::backend::ContextReclamationScope> {
        if let Some(sc) = self.state.contexts.map.read_unpoisoned().get(&ctx) {
            return std::sync::Arc::new(Dx12ContextReclamationScope {
                sc: std::sync::Arc::clone(sc),
            });
        }
        std::sync::Arc::new(crate::backend::NoOpReclamationScope)
    }

    fn context_device(&self, ctx: ContextHandle) -> Result<DeviceHandle> {
        context::context_device(&self.state, ctx)
    }

    fn is_device_valid(&self, device: DeviceHandle) -> bool {
        self.state.devices.logical.contains_key(&device)
    }

    fn is_device_lost(&self, _device: DeviceHandle) -> bool {
        self.state
            .device_removed
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    fn query_video_memory(&self, device: DeviceHandle) -> Option<crate::backend::VideoMemoryInfo> {
        mut_helpers::query_video_memory(self, device)
    }

    fn create_buffer(
        &mut self,
        device_handle: DeviceHandle,
        size: u64,
        access: BufferKind,
        element_stride: Option<u32>,
        flags: crate::types::BufferFlags,
    ) -> Result<BufferHandle> {
        buffer::create(
            &self.state,
            device_handle,
            size,
            size,
            access,
            element_stride,
            flags,
        )
    }

    fn destroy_buffer(&mut self, buffer_handle: BufferHandle) {
        buffer::destroy(&self.state, buffer_handle);
    }

    fn set_buffer_debug_name(&mut self, handle: BufferHandle, name: &str) {
        if let Some(buffer) = self
            .state
            .resources
            .buffers
            .read_unpoisoned()
            .entries
            .get(&handle)
        {
            let name: windows::core::HSTRING = name.into();
            let _ = unsafe { buffer.resource.SetName(&name) };
        }
    }

    fn set_sampler_debug_name(&mut self, _handle: SamplerHandle, _name: &str) {
        // DX12 samplers are bare heap descriptors; there is no
        // sampler object to name. Documented on `SamplerDesc::label`.
    }

    fn write_buffer(
        &mut self,
        buffer_handle: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<()> {
        buffer::write(&self.state, buffer_handle, offset, data)
    }

    fn buffer_bindless_index(&self, buffer_handle: BufferHandle) -> Option<u32> {
        buffer::bindless_index(&self.state, buffer_handle)
    }

    fn buffer_bindless_srv_index(&self, buffer_handle: BufferHandle) -> Option<u32> {
        buffer::bindless_srv_index(&self.state, buffer_handle)
    }

    fn alloc_readback_buffer(&mut self, device: DeviceHandle, size: u64) -> Result<BufferHandle> {
        buffer::alloc_readback_buffer(&self.state, device, size)
    }

    fn read_readback_buffer(&self, buffer: BufferHandle, output: &mut [u8]) -> Result<()> {
        buffer::read_readback_buffer(
            &self.state.resources.buffers.read_unpoisoned().entries,
            buffer,
            output,
        )
    }

    fn free_readback_buffer(&mut self, buffer: BufferHandle) {
        buffer::destroy(&self.state, buffer);
    }

    fn query_texture_copy_footprint(
        &self,
        device: DeviceHandle,
        width: u32,
        height: u32,
        format: crate::types::TextureFormat,
    ) -> Result<crate::backend::TextureCopyFootprint> {
        texture::query_texture_copy_footprint(&self.state, device, width, height, format)
    }

    fn alloc_texture_readback_staging(
        &mut self,
        device: DeviceHandle,
        layout: crate::backend::TextureCopyFootprint,
    ) -> Result<BufferHandle> {
        buffer::alloc_texture_readback_staging(&self.state, device, layout)
    }

    fn read_texture_readback_staging(
        &self,
        buffer: BufferHandle,
        layout: crate::backend::TextureCopyFootprint,
        output: &mut [u8],
    ) -> Result<()> {
        buffer::read_texture_readback_staging(
            &self.state.resources.buffers.read_unpoisoned().entries,
            buffer,
            layout,
            output,
        )
    }

    fn create_shader_with_paths(
        &mut self,
        device_handle: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
    ) -> Result<ShaderHandle> {
        self.create_shader_with_checks(
            device_handle,
            slang_source,
            search_paths,
            defines,
            optimization_level,
            vec![],
        )
    }

    fn create_shader_with_checks(
        &mut self,
        device_handle: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
        layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    ) -> Result<ShaderHandle> {
        shader::create_with_checks(
            &self.state,
            crate::backend::shared::ShaderDesc::new(
                device_handle,
                slang_source,
                search_paths,
                defines,
                optimization_level,
            )
            .with_layout_checks(layout_checks),
        )
    }

    fn destroy_shader(&mut self, shader_handle: ShaderHandle) {
        shader::destroy(&self.state, shader_handle);
    }

    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue {
        self.state
            .contexts
            .fences
            .read_unpoisoned()
            .get(&ctx)
            .map_or(0, |(_, fence, _)| unsafe { fence.GetCompletedValue() })
    }

    fn poll_signals(
        &mut self,
        ctx: ContextHandle,
        progress: crate::timeline::TimelineValue,
    ) -> Vec<crate::signal::QueuedSignal> {
        mut_helpers::poll_signals(self, ctx, progress)
    }

    fn import_external_texture(
        &mut self,
        device_handle: DeviceHandle,
        desc: &crate::external_import::ExternalImportDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        texture::import_external(&self.state, device_handle, desc)
    }

    fn create_texture(
        &mut self,
        device_handle: DeviceHandle,
        extent: crate::backend::TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle> {
        texture::create(&self.state, device_handle, extent, format, access, flags)
    }

    fn write_texture_region(
        &mut self,
        texture_handle: TextureHandle,
        region: crate::backend::TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        texture::write_region(&self.state, texture_handle, region, data)
    }

    fn destroy_texture(&mut self, texture_handle: TextureHandle) {
        texture::destroy(&self.state, texture_handle);
    }

    fn set_texture_debug_name(&mut self, handle: TextureHandle, name: &str) {
        if let Some(texture) = self
            .state
            .resources
            .textures
            .read_unpoisoned()
            .entries
            .get(&handle)
        {
            let name: windows::core::HSTRING = name.into();
            let _ = unsafe { texture.resource.SetName(&name) };
        }
    }

    fn texture_bindless_index(&self, texture_handle: TextureHandle, mip_level: u32) -> Option<u32> {
        texture::bindless_index(&self.state, texture_handle, mip_level)
    }

    fn texture_bindless_sampled_index(&self, texture_handle: TextureHandle) -> Option<u32> {
        texture::bindless_sampled_index(&self.state, texture_handle)
    }

    fn create_sampler(
        &mut self,
        device_handle: DeviceHandle,
        desc: &crate::types::SamplerDesc<'_>,
    ) -> Result<SamplerHandle> {
        sampler::create(&self.state, device_handle, desc)
    }

    fn destroy_sampler(&mut self, sampler_handle: SamplerHandle) {
        sampler::destroy(&self.state, sampler_handle);
    }

    fn sampler_bindless_index(&self, sampler_handle: SamplerHandle) -> Option<u32> {
        sampler::bindless_index(&self.state, sampler_handle)
    }

    fn create_acceleration_structure(
        &mut self,
        device: DeviceHandle,
        desc: &crate::backend::GpuAccelCreate,
    ) -> Result<AccelerationStructureHandle> {
        accel::create(&self.state, device, desc)
    }

    fn destroy_acceleration_structure(&mut self, accel: AccelerationStructureHandle) {
        accel::destroy(&self.state, accel);
    }

    fn accel_bindless_index(&self, accel: AccelerationStructureHandle) -> Option<u32> {
        accel::bindless_index(&self.state, accel)
    }

    fn create_compute_pipeline(
        &mut self,
        device_handle: DeviceHandle,
        compute_shader: ShaderHandle,
        debug_name: Option<&str>,
    ) -> Result<ComputePipelineHandle> {
        mut_helpers::create_compute_pipeline(self, device_handle, compute_shader, debug_name)
    }

    fn destroy_compute_pipeline(&mut self, pipeline_handle: ComputePipelineHandle) {
        compute::destroy(&self.state, pipeline_handle);
    }

    fn create_ray_tracing_pipeline(
        &mut self,
        device_handle: DeviceHandle,
        desc: crate::backend::GpuRayTracingPipelineDesc,
        debug_name: Option<&str>,
    ) -> Result<RayTracingPipelineHandle> {
        mut_helpers::create_ray_tracing_pipeline(self, device_handle, desc, debug_name)
    }

    fn destroy_ray_tracing_pipeline(&mut self, pipeline_handle: RayTracingPipelineHandle) {
        rt_pipeline::destroy(&self.state, pipeline_handle);
    }

    fn reset_buffer_heaps(&mut self, device_handle: DeviceHandle) {
        for sc_arc in self.state.contexts.map.read_unpoisoned().values() {
            let mut sc = sc_arc.lock_unpoisoned();
            if sc.device == device_handle {
                sc.staging_belt.trim();
                sc.texture_staging_pool.trim();
            }
        }
    }

    fn available_bindless_slots(
        &self,
        device_handle: DeviceHandle,
        category: crate::types::ResourceCategory,
    ) -> u32 {
        self.state
            .devices
            .logical
            .get(&device_handle)
            .map_or(0, |ld| ld.resource_registry.available_slots(category))
    }

    fn max_bindless_slots_per_category(
        &self,
        device_handle: DeviceHandle,
        category: crate::types::ResourceCategory,
    ) -> u32 {
        self.state
            .devices
            .logical
            .get(&device_handle)
            .map_or(0, |ld| ld.resource_registry.max_slots(category))
    }

    fn deferred_deletion_pending_count(&self, ctx: ContextHandle) -> usize {
        self.state
            .contexts
            .map
            .read_unpoisoned()
            .get(&ctx)
            .map_or(0, |sc| sc.lock_unpoisoned().deletion_queue.pending_len())
    }

    fn device_deferred_deletion_pending_count(&self, device: DeviceHandle) -> usize {
        self.state
            .devices
            .logical
            .get(&device)
            .map_or(0, |ld| ld.deletion_queue.lock_unpoisoned().pending_len())
    }

    fn slot_exhaustion_blockers(&self, device: DeviceHandle) -> Vec<(ContextHandle, u64)> {
        self.state
            .devices
            .logical
            .get(&device)
            .map_or_else(Vec::new, |ld| {
                ld.slot_exhaustion_blockers(&self.state.contexts.fences)
            })
    }

    fn retained_pressure(
        &self,
        ctx: ContextHandle,
        device: DeviceHandle,
    ) -> crate::backend::RetainedPressureRaw {
        let (ctx_count, ctx_bytes, oldest_epoch) = self
            .state
            .contexts
            .map
            .read_unpoisoned()
            .get(&ctx)
            .map_or((0, 0, None), |sc| {
                let sc = sc.lock_unpoisoned();
                (
                    sc.deletion_queue.pending_len(),
                    sc.deletion_queue.pending_bytes(),
                    sc.deletion_queue.oldest_epoch(),
                )
            });
        let (device_count, device_bytes) =
            self.state
                .devices
                .logical
                .get(&device)
                .map_or((0, 0), |ld| {
                    let queue = ld.deletion_queue.lock_unpoisoned();
                    (queue.pending_len(), queue.pending_bytes())
                });
        crate::backend::RetainedPressureRaw {
            pending_count: ctx_count.saturating_add(device_count),
            pending_bytes: ctx_bytes.saturating_add(device_bytes),
            oldest_epoch,
        }
    }
}
