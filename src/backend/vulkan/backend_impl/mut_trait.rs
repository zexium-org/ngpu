use super::super::{
    AccelerationStructureHandle, AdapterInfo, BackendType, BufferHandle, BufferKind,
    ComputePipelineHandle, Context, ContextHandle, DeviceHandle, GpuBackendMut, GpuCommand,
    GraphCommand, MutexExt, RayTracingPipelineHandle, Result, RwLockExt, SamplerHandle,
    ShaderHandle, SubmitSync, TextureFlags, TextureFormat, TextureHandle, TextureKind, accel,
    buffer, compute, context, debug_utils, device, shader, types,
};
use super::instance::VulkanBackend;
use super::progress::{VulkanContextDeferredDeletionFlush, VulkanContextGpuProgress};

impl GpuBackendMut for VulkanBackend {
    #[cfg(test)]
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn backend_type(&self) -> BackendType {
        BackendType::Vulkan
    }

    fn validation(&self) -> crate::validation_env::Validation {
        self.state.validation
    }

    fn compute_shader_target(&self) -> Option<crate::slang::ShaderTarget> {
        Some(crate::slang::ShaderTarget::Spirv)
    }

    fn seed_compute_stage(
        &mut self,
        shader: ShaderHandle,
        bytecode: &[u8],
        reflection: crate::slang::ShaderReflection,
    ) -> Result<()> {
        shader::seed_compute_stage(
            &self.state.devices.logical,
            &self.state.resources.shaders,
            shader,
            bytecode,
            reflection,
        )
    }

    fn enumerate_adapters(&self) -> Vec<AdapterInfo> {
        device::enumerate(&self.state.physical_devices)
    }

    fn adapter_capabilities(&self, adapter_id: u32) -> crate::runtime::RuntimeCapabilities {
        device::adapter_capabilities(&self.state.physical_devices, adapter_id)
    }

    fn create_device(
        &mut self,
        adapter_id: u32,
        params: crate::backend::DeviceCreateParams,
    ) -> Result<DeviceHandle> {
        let r = device::create(&mut self.state, adapter_id, params);
        debug_utils::combine_validation(self.state.validation_sink.as_ref(), r)
    }

    fn destroy_device(&mut self, device_handle: DeviceHandle) {
        let ctxs: Vec<ContextHandle> = self
            .state
            .contexts
            .map
            .read_unpoisoned()
            .iter()
            .filter(|(_, sc)| {
                let sc = sc.lock_unpoisoned();
                sc.device == device_handle && !sc.is_device_owner
            })
            .map(|(k, _)| *k)
            .collect();
        for ctx in ctxs {
            crate::backend::destroy_context_mut(self, ctx);
        }
        self.state.slang_compiler.flush_disk_cache();
        device::destroy(&mut self.state, device_handle);
    }

    fn device_wait_idle(&mut self, device_handle: DeviceHandle) -> Result<()> {
        let ld = self
            .state
            .devices
            .logical
            .get(&device_handle)
            .context("Invalid device handle")?;
        ld.synchronized_device_wait_idle()
            .map_err(|e| anyhow::anyhow!("device_wait_idle: {e:?}"))?;
        self.with_validation_errors(Ok(()))
    }

    fn create_context(&mut self, device: DeviceHandle) -> Result<ContextHandle> {
        let r = context::create(&mut self.state, device);
        debug_utils::combine_validation(self.state.validation_sink.as_ref(), r)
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
        let sc = std::sync::Arc::clone(self.state.contexts.map.read_unpoisoned().get(&ctx)?);
        let device_handle = {
            let sc_guard = sc.lock_unpoisoned();
            sc_guard.device
        };
        let ld = std::sync::Arc::clone(self.state.devices.logical.get(&device_handle)?);
        Some(std::sync::Arc::new(VulkanContextDeferredDeletionFlush {
            ctx,
            sc,
            ld,
            contexts: std::sync::Arc::clone(&self.state.contexts.map),
            device_handle,
        }))
    }

    fn clone_context_gpu_progress(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn crate::backend::ContextGpuProgress>> {
        let sc = std::sync::Arc::clone(self.state.contexts.map.read_unpoisoned().get(&ctx)?);
        let device_handle = {
            let sc_guard = sc.lock_unpoisoned();
            sc_guard.device
        };
        let ld = std::sync::Arc::clone(self.state.devices.logical.get(&device_handle)?);
        Some(std::sync::Arc::new(VulkanContextGpuProgress { sc, ld }))
    }

    fn context_device(&self, ctx: ContextHandle) -> Result<DeviceHandle> {
        context::context_device(&self.state, ctx)
    }

    fn is_device_valid(&self, device: DeviceHandle) -> bool {
        device::is_valid(&self.state, device)
    }

    fn is_device_lost(&self, device: DeviceHandle) -> bool {
        self.state
            .devices
            .logical
            .get(&device)
            .is_some_and(|ld| ld.is_device_lost())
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
            &self.state.devices.logical,
            &self.state.resources.buffers,
            &self.state.instance,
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

    fn write_buffer(
        &mut self,
        buffer_handle: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<()> {
        buffer::write(
            &self.state.instance,
            &self.state.devices.logical,
            &self.state.resources.buffers,
            buffer_handle,
            offset,
            data,
        )
    }

    fn buffer_bindless_index(&self, buffer_handle: BufferHandle) -> Option<u32> {
        buffer::bindless_index(&self.state.resources.buffers, buffer_handle)
    }

    fn buffer_bindless_srv_index(&self, buffer_handle: BufferHandle) -> Option<u32> {
        buffer::bindless_index(&self.state.resources.buffers, buffer_handle)
    }

    fn alloc_readback_buffer(&mut self, device: DeviceHandle, size: u64) -> Result<BufferHandle> {
        buffer::alloc_readback_buffer(
            &self.state.instance,
            &self.state.devices.logical,
            &self.state.resources.buffers,
            device,
            size,
        )
    }

    fn read_readback_buffer(&self, buffer: BufferHandle, output: &mut [u8]) -> Result<()> {
        buffer::read_readback_buffer(&self.state.resources.buffers, buffer, output)
    }

    fn free_readback_buffer(&mut self, buffer: BufferHandle) {
        buffer::destroy(&self.state, buffer);
    }

    fn query_texture_copy_footprint(
        &self,
        _device: DeviceHandle,
        width: u32,
        height: u32,
        format: crate::types::TextureFormat,
    ) -> Result<crate::backend::TextureCopyFootprint> {
        Ok(buffer::query_texture_copy_footprint(width, height, format))
    }

    fn alloc_texture_readback_staging(
        &mut self,
        device: DeviceHandle,
        layout: crate::backend::TextureCopyFootprint,
    ) -> Result<BufferHandle> {
        buffer::alloc_texture_readback_staging(
            &self.state.instance,
            &self.state.devices.logical,
            &self.state.resources.buffers,
            device,
            layout,
        )
    }

    fn read_texture_readback_staging(
        &self,
        buffer: BufferHandle,
        layout: crate::backend::TextureCopyFootprint,
        output: &mut [u8],
    ) -> Result<()> {
        buffer::read_texture_readback_staging(&self.state.resources.buffers, buffer, layout, output)
    }

    fn create_shader_with_paths(
        &mut self,
        device_handle: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
    ) -> Result<ShaderHandle> {
        self.create_shader_with_paths_impl(
            device_handle,
            slang_source,
            search_paths,
            defines,
            optimization_level,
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
        self.create_shader_with_checks_impl(
            device_handle,
            slang_source,
            search_paths,
            defines,
            optimization_level,
            layout_checks,
        )
    }
    fn destroy_shader(&mut self, shader_handle: ShaderHandle) {
        self.destroy_shader_impl(shader_handle);
    }
    fn create_texture(
        &mut self,
        device_handle: DeviceHandle,
        extent: crate::backend::TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle> {
        self.create_texture_impl(device_handle, extent, format, access, flags)
    }
    fn create_texture_pooled(
        &mut self,
        device_handle: DeviceHandle,
        extent: crate::backend::TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle> {
        self.create_texture_pooled_impl(device_handle, extent, format, access, flags)
    }
    fn import_external_texture(
        &mut self,
        device_handle: DeviceHandle,
        desc: &crate::types::ExternalTextureDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        self.import_external_texture_impl(device_handle, desc)
    }
    fn write_texture_region(
        &mut self,
        texture_handle: TextureHandle,
        region: crate::backend::TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        self.write_texture_region_impl(texture_handle, region, data)
    }
    fn destroy_texture(&mut self, texture_handle: TextureHandle) {
        self.destroy_texture_impl(texture_handle);
    }
    fn set_texture_debug_name(&mut self, handle: TextureHandle, name: &str) {
        self.set_texture_debug_name_impl(handle, name);
    }
    fn texture_bindless_index(&self, texture_handle: TextureHandle, mip_level: u32) -> Option<u32> {
        self.texture_bindless_index_impl(texture_handle, mip_level)
    }
    fn texture_bindless_sampled_index(&self, texture_handle: TextureHandle) -> Option<u32> {
        self.texture_bindless_sampled_index_impl(texture_handle)
    }
    fn create_sampler(
        &mut self,
        device_handle: DeviceHandle,
        desc: &crate::types::SamplerDesc,
    ) -> Result<SamplerHandle> {
        self.create_sampler_impl(device_handle, desc)
    }
    fn destroy_sampler(&mut self, sampler_handle: SamplerHandle) {
        self.destroy_sampler_impl(sampler_handle);
    }
    fn sampler_bindless_index(&self, sampler_handle: SamplerHandle) -> Option<u32> {
        self.sampler_bindless_index_impl(sampler_handle)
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
        self.create_compute_pipeline_impl(device_handle, compute_shader, debug_name)
    }
    fn destroy_compute_pipeline(&mut self, pipeline_handle: ComputePipelineHandle) {
        self.destroy_compute_pipeline_impl(pipeline_handle);
    }
    fn create_ray_tracing_pipeline(
        &mut self,
        device_handle: DeviceHandle,
        desc: crate::backend::GpuRayTracingPipelineDesc,
        debug_name: Option<&str>,
    ) -> Result<RayTracingPipelineHandle> {
        self.create_ray_tracing_pipeline_impl(device_handle, desc, debug_name)
    }
    fn destroy_ray_tracing_pipeline(&mut self, pipeline_handle: RayTracingPipelineHandle) {
        self.destroy_ray_tracing_pipeline_impl(pipeline_handle);
    }
    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue {
        let _tz = crate::tracy_zone!("vk.gpu_progress");
        let Some(sc_arc) = self.state.contexts.map.read_unpoisoned().get(&ctx).cloned() else {
            return 0;
        };
        let sc = sc_arc.lock_unpoisoned();
        let Some(ld) = self.state.devices.logical.get(&sc.device) else {
            return 0;
        };
        unsafe { ld.device.get_semaphore_counter_value(sc.timeline_semaphore) }.unwrap_or(0)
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
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        self.with_validation_errors(compute::submit(&self.state, ctx, commands, sync))
    }

    fn submit_graph(
        &mut self,
        ctx: ContextHandle,
        commands: Vec<GraphCommand>,
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        self.with_validation_errors(compute::submit_graph(&self.state, ctx, &commands, sync))
    }

    fn reset_buffer_heaps(&mut self, device_handle: DeviceHandle) {
        let Some(logical_device) = self.state.devices.logical.get(&device_handle) else {
            return;
        };
        for sc_arc in self.state.contexts.map.read_unpoisoned().values() {
            let mut sc = sc_arc.lock_unpoisoned();
            if sc.device == device_handle {
                unsafe {
                    sc.staging_belt.trim(logical_device);
                    sc.texture_staging_pool.trim(logical_device);
                };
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
        _category: crate::types::ResourceCategory,
    ) -> u32 {
        self.state
            .devices
            .logical
            .get(&device_handle)
            .map_or(0, |ld| ld.resource_registry.capacity())
    }

    fn buffer_page_size(&self, device_handle: DeviceHandle) -> Option<u64> {
        self.state
            .devices
            .logical
            .get(&device_handle)
            .and_then(|ld| ld.sparse_buffer_block_size)
    }

    fn limit_storage_binding_range(&mut self, device_handle: DeviceHandle, bytes: u64) {
        if let Some(device) = self.state.devices.logical.get(&device_handle) {
            device
                .storage_binding_range
                .fetch_min(bytes, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn max_submission_contexts(&self, device_handle: DeviceHandle) -> u32 {
        // Contexts beyond the compute-queue count share a queue.
        if self.state.devices.logical.contains_key(&device_handle) {
            u32::MAX
        } else {
            0
        }
    }

    fn deferred_deletion_pending_count(&self, ctx: ContextHandle) -> usize {
        self.state
            .contexts
            .map
            .read_unpoisoned()
            .get(&ctx)
            .map_or(0, |sc| sc.lock_unpoisoned().deletion_queue.len())
    }

    fn device_deferred_deletion_pending_count(&self, device: DeviceHandle) -> usize {
        self.state
            .devices
            .logical
            .get(&device)
            .map_or(0, |ld| ld.deletion_queue.lock_unpoisoned().pending_len())
    }

    fn slot_exhaustion_blockers(&self, device: DeviceHandle) -> Vec<(ContextHandle, u64)> {
        let Some(ld) = self.state.devices.logical.get(&device) else {
            return Vec::new();
        };
        let completed =
            types::snapshot_context_completed_values(&ld.device, &self.state.contexts.map, device);
        ld.slot_exhaustion_blockers(&completed)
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
                    sc.deletion_queue.len(),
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
