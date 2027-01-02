//! `GpuBackendMut` trait impl; large bodies live in `mut_helpers`.

use super::super::{
    AccelerationStructureHandle, AdapterInfo, BackendType, BufferHandle, BufferKind,
    ComputePipelineHandle, ContextHandle, DeviceHandle, GpuBackendMut, MetalBackend, MutexExt,
    Result, SamplerDesc, SamplerHandle, ShaderHandle, TextureFlags, TextureFormat, TextureHandle,
    TextureKind, accel, buffer, compute, context, device, gpu_progress_of, sampler, shader,
    texture, wait_device_idle,
};
use super::mut_helpers;
use super::waiters::{
    MetalContextDeferredDeletionFlush, MetalContextGpuProgress, MetalContextReclamationScope,
};

impl GpuBackendMut for MetalBackend {
    #[cfg(test)]
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn backend_type(&self) -> BackendType {
        BackendType::Metal
    }

    fn validation(&self) -> crate::validation_env::Validation {
        let state = self.shared.read();
        state.validation
    }

    fn enumerate_adapters(&self) -> Vec<AdapterInfo> {
        let state = self.shared.read();
        device::enumerate(&state.adapters)
    }

    fn adapter_capabilities(&self, adapter_id: u32) -> crate::runtime::RuntimeCapabilities {
        let state = self.shared.read();
        device::adapter_capabilities(&state.adapters, adapter_id)
    }

    fn create_device(
        &mut self,
        adapter_id: u32,
        params: crate::backend::DeviceCreateParams,
    ) -> Result<DeviceHandle> {
        let mut state = self.shared.write();
        device::create(&mut state, adapter_id, params)
    }

    fn destroy_device(&mut self, device: DeviceHandle) {
        mut_helpers::destroy_device(self, device);
    }
    fn device_wait_idle(&mut self, device: DeviceHandle) -> Result<()> {
        let state = self.shared.write();
        wait_device_idle(&state, device)
    }

    fn create_context(&mut self, device: DeviceHandle) -> Result<ContextHandle> {
        let mut state = self.shared.write();
        context::create(&mut state, device)
    }

    fn detach_context_for_destroy(
        &mut self,
        ctx: ContextHandle,
    ) -> Option<Box<dyn crate::backend::ContextDestroyHandle>> {
        let mut state = self.shared.write();
        context::detach_for_destroy(&mut state, ctx)
            .map(|work| Box::new(work) as Box<dyn crate::backend::ContextDestroyHandle>)
    }

    fn clone_context_deletion_flush(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn crate::backend::ContextDeferredDeletionFlush>> {
        let state = self.shared.read();
        let sc = std::sync::Arc::clone(state.contexts.map.get(&ctx)?);
        let device_handle = {
            let sc_guard = sc.lock_unpoisoned();
            sc_guard.device
        };
        Some(std::sync::Arc::new(MetalContextDeferredDeletionFlush {
            sc,
            ld: std::sync::Arc::clone(state.devices.logical.get(&device_handle)?),
        }))
    }

    fn clone_context_gpu_progress(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn crate::backend::ContextGpuProgress>> {
        let state = self.shared.read();
        let sc = std::sync::Arc::clone(state.contexts.map.get(&ctx)?);
        drop(state);
        Some(std::sync::Arc::new(MetalContextGpuProgress { sc }))
    }

    fn clone_context_gpu_timing(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<crate::context::GpuTimingAccumulator> {
        let state = self.shared.read();
        state
            .contexts
            .map
            .get(&ctx)
            .map_or_default(|sc| std::sync::Arc::clone(&sc.lock_unpoisoned().gpu_timing))
    }

    fn clone_context_reclamation_scope(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<dyn crate::backend::ContextReclamationScope> {
        let state = self.shared.read();
        let sc = state.contexts.map.get(&ctx).map(std::sync::Arc::clone);
        drop(state);
        match sc {
            Some(sc) => std::sync::Arc::new(MetalContextReclamationScope { sc }),
            None => std::sync::Arc::new(crate::backend::NoOpReclamationScope),
        }
    }

    fn context_device(&self, ctx: ContextHandle) -> Result<DeviceHandle> {
        let state = self.shared.read();
        context::context_device(&state, ctx)
    }

    fn is_device_valid(&self, device: DeviceHandle) -> bool {
        let state = self.shared.read();
        device::is_valid(&state, device)
    }

    fn is_device_lost(&self, device: DeviceHandle) -> bool {
        let state = self.shared.read();
        state
            .devices
            .logical
            .get(&device)
            .is_some_and(|ld| ld.is_device_lost())
    }

    fn create_buffer(
        &mut self,
        device: DeviceHandle,
        size: u64,
        access: BufferKind,
        element_stride: Option<u32>,
        flags: crate::types::BufferFlags,
    ) -> Result<BufferHandle> {
        let mut state = self.shared.write();
        buffer::create(&mut state, device, size, access, element_stride, flags)
    }

    fn destroy_buffer(&mut self, buffer: BufferHandle) {
        let mut state = self.shared.write();
        buffer::destroy(&mut state, buffer);
    }

    fn set_buffer_debug_name(&mut self, handle: BufferHandle, name: &str) {
        use super::super::mtl::MTLResource as _;
        let state = self.shared.read();
        if let Some(buffer) = state.resources.buffers.get(&handle) {
            buffer
                .buffer
                .setLabel(Some(&super::super::mtl::NSString::from_str(name)));
        }
    }

    fn set_sampler_debug_name(&mut self, _handle: SamplerHandle, _name: &str) {
        // Applied at creation from `SamplerDesc::label` via the
        // sampler descriptor: `MTLSamplerState.label` is read-only,
        // so there is no post-creation rename. The API passes the
        // same label here that creation already applied.
    }

    fn write_buffer(&mut self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        let state = self.shared.write();
        buffer::write(&state, buffer, offset, data)
    }

    fn buffer_bindless_index(&self, buffer: BufferHandle) -> Option<u32> {
        let state = self.shared.read();
        buffer::bindless_index(&state, buffer)
    }

    fn buffer_bindless_srv_index(&self, buffer: BufferHandle) -> Option<u32> {
        let state = self.shared.read();
        buffer::bindless_index(&state, buffer)
    }

    fn alloc_readback_buffer(&mut self, device: DeviceHandle, size: u64) -> Result<BufferHandle> {
        let mut state = self.shared.write();
        buffer::alloc_readback_buffer(&mut state, device, size)
    }

    fn read_readback_buffer(&self, buffer: BufferHandle, output: &mut [u8]) -> Result<()> {
        let state = self.shared.read();
        buffer::read_readback_buffer(&state, buffer, output)
    }

    fn free_readback_buffer(&mut self, buffer: BufferHandle) {
        let mut state = self.shared.write();
        buffer::destroy(&mut state, buffer);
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
        let mut state = self.shared.write();
        buffer::alloc_texture_readback_staging(&mut state, device, layout)
    }

    fn read_texture_readback_staging(
        &self,
        buffer: BufferHandle,
        layout: crate::backend::TextureCopyFootprint,
        output: &mut [u8],
    ) -> Result<()> {
        let state = self.shared.read();
        buffer::read_texture_readback_staging(&state, buffer, layout, output)
    }

    fn create_shader_with_paths(
        &mut self,
        device: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
    ) -> Result<ShaderHandle> {
        self.create_shader_with_checks(
            device,
            slang_source,
            search_paths,
            defines,
            optimization_level,
            vec![],
        )
    }

    fn create_shader_with_checks(
        &mut self,
        device: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
        layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    ) -> Result<ShaderHandle> {
        let mut guard = self.shared.write();
        let state = &mut *guard;
        let result = shader::create(
            &state.devices.logical,
            &mut state.resources.shaders,
            &mut state.resources.next_shader_handle,
            crate::backend::shared::ShaderDesc::new(
                device,
                slang_source,
                search_paths,
                defines,
                optimization_level,
            )
            .with_layout_checks(layout_checks),
        );
        drop(guard);
        result
    }

    fn destroy_shader(&mut self, shader: ShaderHandle) {
        let mut guard = self.shared.write();
        let state = &mut *guard;
        shader::destroy(&state.devices.logical, &mut state.resources.shaders, shader);
        drop(guard);
    }

    fn import_external_texture(
        &mut self,
        device: DeviceHandle,
        desc: &crate::external_import::ExternalImportDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        let mut state = self.shared.write();
        texture::import_external(&mut state, device, desc)
    }

    fn create_texture(
        &mut self,
        device: DeviceHandle,
        extent: crate::backend::TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle> {
        let mut state = self.shared.write();
        texture::create(&mut state, device, extent, format, access, flags)
    }

    fn write_texture_region(
        &mut self,
        texture: TextureHandle,
        region: crate::backend::TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        let mut state = self.shared.write();
        texture::write_region(&mut state, texture, region, data)
    }

    fn destroy_texture(&mut self, texture: TextureHandle) {
        let mut state = self.shared.write();
        texture::destroy(&mut state, texture);
    }

    fn set_texture_debug_name(&mut self, handle: TextureHandle, name: &str) {
        use super::super::mtl::MTLResource as _;
        let state = self.shared.read();
        if let Some(texture) = state.resources.textures.get(&handle) {
            texture
                .texture
                .setLabel(Some(&super::super::mtl::NSString::from_str(name)));
        }
    }

    fn texture_bindless_index(&self, texture: TextureHandle, mip_level: u32) -> Option<u32> {
        let state = self.shared.read();
        texture::bindless_index(&state, texture, mip_level)
    }

    fn texture_bindless_sampled_index(&self, texture: TextureHandle) -> Option<u32> {
        let state = self.shared.read();
        texture::bindless_sampled_index(&state, texture)
    }

    fn create_sampler(
        &mut self,
        device: DeviceHandle,
        desc: &SamplerDesc<'_>,
    ) -> Result<SamplerHandle> {
        let mut state = self.shared.write();
        sampler::create(&mut state, device, desc)
    }

    fn destroy_sampler(&mut self, sampler: SamplerHandle) {
        let mut state = self.shared.write();
        sampler::destroy(&mut state, sampler);
    }

    fn sampler_bindless_index(&self, sampler: SamplerHandle) -> Option<u32> {
        let state = self.shared.read();
        sampler::bindless_index(&state, sampler)
    }

    fn create_acceleration_structure(
        &mut self,
        device: DeviceHandle,
        desc: &crate::backend::GpuAccelCreate,
    ) -> Result<AccelerationStructureHandle> {
        let mut state = self.shared.write();
        accel::create(&mut state, device, desc)
    }

    fn destroy_acceleration_structure(&mut self, accel: AccelerationStructureHandle) {
        let mut state = self.shared.write();
        accel::destroy(&mut state, accel);
    }

    fn accel_bindless_index(&self, accel: AccelerationStructureHandle) -> Option<u32> {
        let state = self.shared.read();
        accel::bindless_index(&state, accel)
    }

    fn create_compute_pipeline(
        &mut self,
        device: DeviceHandle,
        compute_shader: ShaderHandle,
        debug_name: Option<&str>,
    ) -> Result<ComputePipelineHandle> {
        let mut state = self.shared.write();
        compute::create(&mut state, device, compute_shader, debug_name)
    }

    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue {
        gpu_progress_of(&self.shared.read(), ctx)
    }

    fn poll_signals(
        &mut self,
        ctx: ContextHandle,
        progress: crate::timeline::TimelineValue,
    ) -> Vec<crate::signal::QueuedSignal> {
        mut_helpers::poll_signals(self, ctx, progress)
    }

    fn destroy_compute_pipeline(&mut self, pipeline: ComputePipelineHandle) {
        let mut state = self.shared.write();
        compute::destroy(&mut state, pipeline);
    }

    fn available_bindless_slots(
        &self,
        device: DeviceHandle,
        category: crate::types::ResourceCategory,
    ) -> u32 {
        let state = self.shared.read();
        state
            .devices
            .logical
            .get(&device)
            .map_or(0, |ld| ld.resource_registry.available_slots(category))
    }

    fn max_bindless_slots_per_category(
        &self,
        device: DeviceHandle,
        _category: crate::types::ResourceCategory,
    ) -> u32 {
        let state = self.shared.read();
        state
            .devices
            .logical
            .get(&device)
            .map_or(0, |ld| ld.bindless_capacity)
    }

    fn reset_buffer_heaps(&mut self, device: DeviceHandle) {
        mut_helpers::reset_buffer_heaps(self, device);
    }
    fn ensure_buffer_heap_capacity(&mut self, device: DeviceHandle, min_capacity: u64) {
        mut_helpers::ensure_buffer_heap_capacity(self, device, min_capacity);
    }
    fn compact_overflow_heaps(&mut self, device: DeviceHandle) {
        mut_helpers::compact_overflow_heaps(self, device);
    }
    fn release_idle_shader_compiler(&mut self) {
        let mut state = self.shared.write();
        state.slang_compiler = None;
        drop(state);
        tracing::info!("Released Metal Slang compiler session (freed host-side compiler memory)");
    }

    fn deferred_deletion_pending_count(&self, ctx: ContextHandle) -> usize {
        let state = self.shared.read();
        state.contexts.map.get(&ctx).map_or(0, |sc_arc| {
            sc_arc.lock_unpoisoned().deletion_queue.pending_len()
        })
    }

    fn device_deferred_deletion_pending_count(&self, device: DeviceHandle) -> usize {
        let state = self.shared.read();
        state
            .devices
            .logical
            .get(&device)
            .map_or(0, |d| d.deletion_queue.lock_unpoisoned().pending_len())
    }

    fn slot_exhaustion_blockers(&self, device: DeviceHandle) -> Vec<(ContextHandle, u64)> {
        let Some(ld) = self
            .shared
            .read()
            .devices
            .logical
            .get(&device)
            .map(std::sync::Arc::clone)
        else {
            return Vec::new();
        };
        // Waiter values lag GPU progress, so a blocker may already be
        // retired; waiting on it is then a no-op finish, never early.
        let completed: std::collections::HashMap<ContextHandle, u64> = ld
            .context_waiters
            .lock_unpoisoned()
            .iter()
            .map(|(&ctx, waiter)| (ctx, waiter.completed_value()))
            .collect();
        ld.slot_exhaustion_blockers(&completed)
    }

    fn buffer_heap_stats(&self, device: DeviceHandle) -> Option<crate::backend::BufferHeapStats> {
        mut_helpers::buffer_heap_stats(self, device)
    }
    fn texture_heap_stats(&self, device: DeviceHandle) -> Option<crate::backend::TextureHeapStats> {
        mut_helpers::texture_heap_stats(self, device)
    }
    fn retained_pressure(
        &self,
        ctx: ContextHandle,
        device: DeviceHandle,
    ) -> crate::backend::RetainedPressureRaw {
        let state = self.shared.read();
        let (ctx_count, ctx_bytes, oldest_epoch) =
            state.contexts.map.get(&ctx).map_or((0, 0, None), |sc_arc| {
                let sc = sc_arc.lock_unpoisoned();
                (
                    sc.deletion_queue.pending_len(),
                    sc.deletion_queue.pending_bytes(),
                    sc.deletion_queue.oldest_epoch(),
                )
            });
        let (device_count, device_bytes) = state.devices.logical.get(&device).map_or((0, 0), |d| {
            let queue = d.deletion_queue.lock_unpoisoned();
            (queue.pending_len(), queue.pending_bytes())
        });
        drop(state);
        crate::backend::RetainedPressureRaw {
            pending_count: ctx_count.saturating_add(device_count),
            pending_bytes: ctx_bytes.saturating_add(device_bytes),
            oldest_epoch,
        }
    }

    fn in_flight_command_buffer_count(&self, ctx: ContextHandle) -> usize {
        let state = self.shared.read();
        state.contexts.map.get(&ctx).map_or(0, |sc_arc| {
            sc_arc.lock_unpoisoned().in_flight_command_buffers.len()
        })
    }
}
