use super::types_a::{
    MockBackend, MockContextDestroyHandle, MockContextGpuProgress, MockContextState, MockDevice,
};
use super::types_b::{MockBuffer, MockShader};
use super::{
    AdapterInfo, Arc, BackendType, BarrierResource, BufferFlags, BufferHandle, BufferKind,
    CheckedSpan, ContextHandle, DeviceHandle, Mutex, MutexExt, Ordering, Result, ShaderHandle,
    TextureFormat,
};

impl MockBackend {
    #[cfg(test)]
    pub(super) fn as_any_mut_impl(&mut self) -> &mut dyn std::any::Any {
        self
    }

    pub(super) const fn backend_type_impl() -> BackendType {
        BackendType::Vulkan
    }

    pub(super) const fn validation_impl(&self) -> crate::validation_env::Validation {
        self.validation
    }

    pub(super) fn enumerate_adapters_impl(&self) -> Vec<AdapterInfo> {
        self.tables_mut().adapters.clone()
    }

    pub(super) fn adapter_capabilities_impl(
        &self,
        _adapter_id: u32,
    ) -> crate::runtime::RuntimeCapabilities {
        crate::runtime::RuntimeCapabilities {
            features: crate::runtime::RuntimeCapabilities::default().features
                | crate::runtime::RuntimeFeatures::HOST_SIDECAR_ON_SUBMIT_WORKER
                | crate::runtime::RuntimeFeatures::MESH_SHADERS
                | crate::runtime::RuntimeFeatures::AMPLIFICATION_SHADERS
                | crate::runtime::RuntimeFeatures::RAY_QUERY
                | crate::runtime::RuntimeFeatures::RAY_TRACING_PIPELINES
                | crate::runtime::RuntimeFeatures::EXTERNAL_TEXTURE
                | if self.fuse_upload_with_compute_partitions {
                    crate::runtime::RuntimeFeatures::FUSE_UPLOAD_WITH_COMPUTE_PARTITIONS
                } else {
                    crate::runtime::RuntimeFeatures::empty()
                },
            subgroup_width: self.subgroup_width,
            ..crate::runtime::RuntimeCapabilities::default()
        }
    }

    pub(super) fn create_device_impl(
        &self,
        adapter_id: u32,
        bindless_capacity: Option<std::num::NonZeroU32>,
    ) -> Result<DeviceHandle> {
        if adapter_id as usize >= self.tables_mut().adapters.len() {
            anyhow::bail!("Invalid adapter id: {adapter_id}");
        }

        let handle = self.tables_mut().next_device_handle;
        self.tables_mut().next_device_handle += 1;

        self.tables_mut().devices.insert(
            handle,
            MockDevice {
                adapter_id,
                bindless_capacity: bindless_capacity.map_or(
                    crate::runtime::DEFAULT_BINDLESS_CAPACITY.get(),
                    std::num::NonZeroU32::get,
                ),
                timeline_next: Arc::new(std::sync::atomic::AtomicU64::new(1)),
                submission_worker: Arc::new(
                    crate::backend::submission_worker::SubmissionWorker::new()?,
                ),
            },
        );
        self.tables_mut()
            .device_retired_floor
            .insert(handle, Arc::new(std::sync::atomic::AtomicU64::new(0)));
        Ok(handle)
    }

    pub(super) fn destroy_device_impl(&self, device: DeviceHandle) {
        let (worker, forgotten) = {
            let mut tables = self.tables_mut();
            let worker = tables
                .devices
                .remove(&device)
                .map(|dev| Arc::clone(&dev.submission_worker));
            tables
                .contexts
                .retain(|_, c| c.lock_unpoisoned().device != device);
            tables.device_retired_floor.remove(&device);
            let mut forgotten: Vec<BarrierResource> = Vec::new();
            tables.buffers.retain(|handle, b| {
                let keep = b.device_handle != device;
                if !keep {
                    forgotten.push(BarrierResource::Buffer(*handle));
                }
                keep
            });
            tables.shaders.retain(|_, s| s.device_handle != device);
            #[cfg(feature = "graphics")]
            tables.pipelines.retain(|_, p| p.device_handle != device);
            tables
                .compute_pipelines
                .retain(|_, p| p.device_handle != device);
            #[cfg(feature = "graphics")]
            tables
                .render_targets
                .retain(|_, t| t.device_handle != device);
            tables.textures.retain(|handle, t| {
                let keep = t.device_handle != device;
                if !keep {
                    forgotten.push(BarrierResource::Texture(*handle));
                }
                keep
            });
            tables.samplers.retain(|_, s| s.device_handle != device);
            let removed = (worker, forgotten);
            drop(tables);
            removed
        };
        if let Some(worker) = worker {
            let _ = worker.flush();
        }
        for resource in forgotten {
            self.shared.forget_resource(resource);
        }
    }

    pub(super) fn max_bindless_slots_impl(&self, device: DeviceHandle) -> u32 {
        self.tables_mut()
            .devices
            .get(&device)
            .map_or(0, |dev| dev.bindless_capacity)
    }

    /// Capacity minus live resources of `category` on `device`
    /// (mock indices share one namespace, but the per-category cap
    /// and count are what the runtime reports).
    pub(super) fn available_bindless_slots_impl(
        &self,
        device: DeviceHandle,
        category: crate::types::ResourceCategory,
    ) -> u32 {
        use crate::types::ResourceCategory;
        let tables = self.tables_mut();
        let Some(capacity) = tables.devices.get(&device).map(|dev| dev.bindless_capacity) else {
            return 0;
        };
        let live = match category {
            // Mock buffers carry no scattered/broadcast split; count
            // every slotted buffer against both buffer categories.
            ResourceCategory::Scattered | ResourceCategory::Broadcast => tables
                .buffers
                .values()
                .filter(|b| b.device_handle == device && b.bindless_index != 0)
                .count(),
            ResourceCategory::Texture => tables
                .textures
                .values()
                .filter(|t| t.device_handle == device && t.sampled_bindless_index.is_some())
                .count(),
            ResourceCategory::StorageImage => tables
                .textures
                .values()
                .filter(|t| t.device_handle == device)
                .map(|t| t.storage_indices.len())
                .sum(),
            ResourceCategory::Sampler => tables
                .samplers
                .values()
                .filter(|s| s.device_handle == device)
                .count(),
            ResourceCategory::Accel => tables.accels.len(),
        };
        drop(tables);
        capacity.saturating_sub(u32::try_from(live).unwrap_or(u32::MAX))
    }

    pub(super) fn is_device_valid_impl(&self, device: DeviceHandle) -> bool {
        self.tables_mut().devices.contains_key(&device)
    }

    pub(super) fn device_wait_idle_impl(&self, device: DeviceHandle) -> Result<()> {
        self.shared.check_device(device)?;
        let scheduled = self.shared.scheduled_horizon(device);
        if scheduled > 0 {
            let (_, worker) = self.shared.device_parts(device)?;
            worker.flush()?;
            worker.wait_submitted(scheduled)?;
            self.shared
                .complete_device_seq_on_all_contexts(device, scheduled);
        }
        Ok(())
    }

    pub(super) fn create_context_impl(&self, device: DeviceHandle) -> Result<ContextHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let mut tables = self.tables_mut();
        let id = tables.next_context_id;
        tables.next_context_id = tables.next_context_id.saturating_add(1);
        tables.contexts.insert(
            id,
            Arc::new(Mutex::new(MockContextState {
                device,
                completed: 0,
                last_submitted_seq: 0,
                signal_queue: crate::signal::SignalQueue::new(),
            })),
        );
        drop(tables);
        Ok(id)
    }

    pub(super) fn detach_context_for_destroy_impl(
        &self,
        ctx: ContextHandle,
    ) -> Option<Box<dyn crate::backend::ContextDestroyHandle>> {
        let state = self.tables_mut().contexts.remove(&ctx)?;
        let (device, retired_horizon) = {
            let state = state.lock_unpoisoned();
            (state.device, state.completed.max(state.last_submitted_seq))
        };
        if let Some(floor) = self.tables().device_retired_floor.get(&device) {
            floor.fetch_max(retired_horizon, Ordering::Relaxed);
        }
        Some(Box::new(MockContextDestroyHandle) as Box<dyn crate::backend::ContextDestroyHandle>)
    }

    pub(super) fn clone_context_deletion_flush_impl(
        ctx: ContextHandle,
    ) -> std::sync::Arc<dyn crate::backend::ContextDeferredDeletionFlush> {
        let _ = ctx;
        std::sync::Arc::new(crate::backend::NoOpDeferredDeletionFlush)
    }

    pub(super) fn clone_context_gpu_progress_impl(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn crate::backend::ContextGpuProgress>> {
        Some(std::sync::Arc::new(MockContextGpuProgress {
            state: self.shared.context_arc(ctx).ok()?,
        }))
    }

    pub(super) fn context_device_impl(&self, ctx: ContextHandle) -> Result<DeviceHandle> {
        self.shared.context_device(ctx)
    }

    pub(super) fn create_buffer_impl(
        &self,
        device: DeviceHandle,
        size: u64,
        _access: BufferKind,
        _element_stride: Option<u32>,
        flags: BufferFlags,
    ) -> Result<BufferHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.tables_mut().next_buffer_handle;
        self.tables_mut().next_buffer_handle += 1;

        let bindless_index = self.tables_mut().next_bindless_index;
        self.tables_mut().next_bindless_index += 1;

        self.tables_mut().buffers.insert(
            handle,
            MockBuffer {
                device_handle: device,
                size,
                alloc_size: size,
                data: vec![0u8; usize::try_from(size)?],
                bindless_index,
                flags,
                is_withdraw_staging: false,
                texture_copy_footprint: None,
            },
        );

        Ok(handle)
    }

    pub(super) fn destroy_buffer_impl(&self, buffer: BufferHandle) {
        self.tables_mut().buffers.remove(&buffer);
        self.shared.forget_resource(BarrierResource::Buffer(buffer));
    }

    pub(super) fn write_buffer_impl(
        &self,
        buffer: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<()> {
        self.shared.write_buffer(buffer, offset, data)
    }

    pub(super) fn buffer_bindless_index_impl(&self, buffer: BufferHandle) -> Option<u32> {
        self.tables_mut()
            .buffers
            .get(&buffer)
            .map(|b| b.bindless_index)
    }

    pub(super) fn buffer_bindless_srv_index_impl(&self, buffer: BufferHandle) -> Option<u32> {
        self.tables_mut()
            .buffers
            .get(&buffer)
            .map(|b| b.bindless_index)
    }

    pub(super) fn alloc_readback_buffer_impl(
        &self,
        device: DeviceHandle,
        size: u64,
    ) -> Result<BufferHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let handle = self.tables_mut().next_buffer_handle;
        self.tables_mut().next_buffer_handle += 1;
        self.log_mut().readback_alloc_count += 1;
        self.tables_mut().buffers.insert(
            handle,
            MockBuffer {
                device_handle: device,
                size,
                alloc_size: size,
                data: vec![0u8; usize::try_from(size)?],
                bindless_index: 0,
                flags: BufferFlags::empty(),
                is_withdraw_staging: true,
                texture_copy_footprint: None,
            },
        );
        Ok(handle)
    }

    pub(super) fn query_texture_copy_footprint_impl(
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> crate::backend::TextureCopyFootprint {
        let row_pitch = width.saturating_mul(format.bytes_per_pixel());
        let logical_bytes = u64::from(row_pitch) * u64::from(height);
        crate::backend::TextureCopyFootprint {
            width,
            height,
            format,
            logical_bytes,
            staging_bytes: logical_bytes,
            row_pitch,
            footprint_offset: 0,
            mip_level: 0,
        }
    }

    pub(super) fn alloc_texture_readback_staging_impl(
        &self,
        device: DeviceHandle,
        layout: crate::backend::TextureCopyFootprint,
    ) -> Result<BufferHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let handle = self.tables_mut().next_buffer_handle;
        self.tables_mut().next_buffer_handle += 1;
        self.log_mut().readback_alloc_count += 1;
        self.tables_mut().buffers.insert(
            handle,
            MockBuffer {
                device_handle: device,
                size: layout.staging_bytes,
                alloc_size: layout.staging_bytes,
                data: vec![0u8; usize::try_from(layout.staging_bytes)?],
                bindless_index: 0,
                flags: BufferFlags::empty(),
                is_withdraw_staging: true,
                texture_copy_footprint: Some(layout),
            },
        );
        Ok(handle)
    }

    pub(super) fn read_texture_readback_staging_impl(
        &self,
        buffer: BufferHandle,
        layout: crate::backend::TextureCopyFootprint,
        output: &mut [u8],
    ) -> Result<()> {
        if output.len() as u64 != layout.logical_bytes {
            anyhow::bail!(
                "read_texture_readback_staging size mismatch: expected {}, got {}",
                layout.logical_bytes,
                output.len()
            );
        }
        let tables = self.tables();
        let buf = tables
            .buffers
            .get(&buffer)
            .ok_or_else(|| anyhow::anyhow!("Invalid buffer handle"))?;
        if !buf.is_withdraw_staging {
            anyhow::bail!("read_texture_readback_staging requires a withdraw staging buffer");
        }
        let row_bytes = layout.tight_row_bytes() as usize;
        let pitch = layout.row_pitch as usize;
        for row in 0..layout.height as usize {
            let src = row * pitch;
            let dst = row * row_bytes;
            output
                .span_mut(dst..dst + row_bytes)?
                .copy_from_slice(buf.data.span(src..src + row_bytes)?);
        }
        drop(tables);
        Ok(())
    }

    pub(super) fn read_readback_buffer_impl(
        &self,
        buffer: BufferHandle,
        output: &mut [u8],
    ) -> Result<()> {
        let tables = self.tables();
        let buf = tables
            .buffers
            .get(&buffer)
            .ok_or_else(|| anyhow::anyhow!("Invalid buffer handle"))?;
        if !buf.is_withdraw_staging {
            anyhow::bail!("read_readback_buffer requires a withdraw staging buffer");
        }
        let len = output.len().min(buf.data.len());
        output
            .span_mut(..len)?
            .copy_from_slice(buf.data.span(..len)?);
        drop(tables);
        Ok(())
    }

    pub(super) fn free_readback_buffer_impl(&self, buffer: BufferHandle) {
        self.tables_mut().buffers.remove(&buffer);
        self.log_mut().readback_free_count += 1;
        self.shared.forget_resource(BarrierResource::Buffer(buffer));
    }

    pub(super) fn create_shader_with_paths_impl(
        &self,
        device: DeviceHandle,
        slang_source: &str,
        _search_paths: &[&str],
        _defines: &[(&str, &str)],
        _optimization_level: crate::types::OptimizationLevel,
    ) -> Result<ShaderHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.tables_mut().next_shader_handle;
        self.tables_mut().next_shader_handle += 1;

        self.tables_mut().shaders.insert(
            handle,
            MockShader {
                device_handle: device,
                source: slang_source.to_string(),
            },
        );

        Ok(handle)
    }
}
