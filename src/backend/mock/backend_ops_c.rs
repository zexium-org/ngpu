use super::barrier_state::BarrierStreamBuilder;

use super::types_a::MockBackend;
use super::types_b::{MockComputePipeline, MockSampler};
use super::*;

impl MockBackend {
    pub(super) fn write_texture_region_impl(
        &self,
        texture: TextureHandle,
        region: crate::backend::TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        self.shared.write_texture_region(texture, region, data)
    }

    pub(super) fn destroy_texture_impl(&self, texture: TextureHandle) {
        self.tables_mut().textures.remove(&texture);
        self.shared
            .forget_resource(BarrierResource::Texture(texture));
    }

    pub(super) fn import_external_texture_impl(
        &self,
        device: DeviceHandle,
        desc: &crate::external_import::ExternalImportDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        #[cfg(unix)]
        if let crate::types::ExternalHandle::DmaBuf { fds, planes, .. } = desc.handle
            && (planes.len() < desc.planes.len() || planes.iter().any(|p| p.fd_index >= fds.len()))
        {
            anyhow::bail!("dma-buf import needs a valid fd index for every plane layout");
        }
        desc.planes
            .iter()
            .map(|plane| {
                self.create_texture_impl(
                    device,
                    crate::backend::TextureExtent::single_level(
                        plane.width.get(),
                        plane.height.get(),
                    ),
                    plane.format,
                    TextureKind::Interpolated,
                    TextureFlags::empty(),
                )
            })
            .collect()
    }

    pub(super) fn texture_bindless_index_impl(
        &self,
        texture: TextureHandle,
        mip_level: u32,
    ) -> Option<u32> {
        let tables = self.tables();
        let tex = tables.textures.get(&texture)?;
        let storage = usize::try_from(mip_level)
            .ok()
            .and_then(|level| tex.storage_indices.get(level).copied());
        let index = storage.or(if mip_level == 0 {
            tex.sampled_bindless_index
        } else {
            None
        });
        drop(tables);
        index
    }

    pub(super) fn texture_bindless_sampled_index_impl(
        &self,
        texture: TextureHandle,
    ) -> Option<u32> {
        self.tables_mut()
            .textures
            .get(&texture)
            .and_then(|t| t.sampled_bindless_index)
    }

    pub(super) fn create_sampler_impl(
        &self,
        device: DeviceHandle,
        desc: &SamplerDesc,
    ) -> Result<SamplerHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.tables_mut().next_sampler_handle;
        self.tables_mut().next_sampler_handle += 1;

        let bindless_index = self.tables_mut().next_bindless_index;
        self.tables_mut().next_bindless_index += 1;

        self.tables_mut().samplers.insert(
            handle,
            MockSampler {
                device_handle: device,
                desc: desc.clone(),
                bindless_index,
            },
        );

        self.log_mut().samplers_created += 1;
        Ok(handle)
    }

    pub(super) fn destroy_sampler_impl(&self, sampler: SamplerHandle) {
        self.tables_mut().samplers.remove(&sampler);
    }

    pub(super) fn sampler_bindless_index_impl(&self, sampler: SamplerHandle) -> Option<u32> {
        self.tables_mut()
            .samplers
            .get(&sampler)
            .map(|s| s.bindless_index)
    }

    pub(super) fn create_acceleration_structure_impl(
        &self,
        device: DeviceHandle,
        _desc: &GpuAccelCreate,
    ) -> Result<AccelerationStructureHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let handle = self.tables_mut().next_accel_handle;
        self.tables_mut().next_accel_handle += 1;
        let bindless = self.tables_mut().next_bindless_index;
        self.tables_mut().next_bindless_index += 1;
        self.tables_mut().accels.insert(handle, bindless);
        Ok(handle)
    }

    pub(super) fn destroy_acceleration_structure_impl(&self, accel: AccelerationStructureHandle) {
        self.tables_mut().accels.remove(&accel);
    }

    pub(super) fn accel_bindless_index_impl(
        &self,
        accel: AccelerationStructureHandle,
    ) -> Option<u32> {
        self.tables_mut().accels.get(&accel).copied()
    }

    pub(super) fn gpu_progress_impl(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue {
        self.shared.gpu_progress(ctx)
    }

    pub(super) fn poll_signals_impl(
        &self,
        ctx: ContextHandle,
        _progress: crate::timeline::TimelineValue,
    ) -> Vec<crate::signal::QueuedSignal> {
        self.shared.context_arc(ctx).map_or_else(
            |_| Vec::new(),
            |state| crate::signal::drain_all_queued_signals(&state.lock_unpoisoned().signal_queue),
        )
    }

    #[cfg(test)]
    pub(super) fn submit_standalone_impl(
        &self,
        ctx: ContextHandle,
        commands: Vec<GpuCommand>,
        sync: Option<&super::SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        self.sync_barrier_validation();
        self.shared.submit_standalone(ctx, commands, sync)
    }

    #[cfg(test)]
    pub(super) fn submit_graph_impl(
        &self,
        ctx: ContextHandle,
        commands: Vec<GraphCommand>,
        sync: Option<&super::SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        self.sync_barrier_validation();
        self.shared.submit_graph(ctx, commands, sync)
    }

    #[cfg(feature = "graphics")]
    pub(super) fn submit_frame_impl(
        &self,
        frame: &FrameToken,
    ) -> Result<crate::timeline::TimelineValue> {
        self.sync_barrier_validation();
        let (device, pending) = {
            let mut tables = self.tables_mut();
            let surf = tables
                .surfaces
                .get_mut(&frame.surface)
                .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?;
            let frame = (
                surf.device_handle,
                std::mem::take(&mut surf.pending_frame_compute),
            );
            drop(tables);
            frame
        };
        if !pending.is_empty() {
            let mut builder = BarrierStreamBuilder::new(self.shared.barrier_snapshot());
            for command in &pending {
                builder.gpu_command(command);
            }
            self.shared.validate_events(&builder.events)?;
            let mut log = self.log_mut();
            log.recorded_compute_commands.push(pending);
            log.compute_dispatch_count += 1;
        }
        let (timeline_next, _) = self.shared.device_parts(device)?;
        let tv = crate::backend::submission_worker::allocate_timeline_value(&timeline_next);
        {
            let state = self.shared.context_arc(frame.context)?;
            let mut state = state.lock_unpoisoned();
            state.last_submitted_seq = state.last_submitted_seq.max(tv);
        }
        self.shared.enqueue_submit(frame.context, tv)?;
        self.shared.await_submit(frame.context, tv)?;
        Ok(tv)
    }

    pub(super) fn create_compute_pipeline_impl(
        &self,
        device: DeviceHandle,
        _compute_shader: ShaderHandle,
        _debug_name: Option<&str>,
    ) -> Result<ComputePipelineHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = self.tables_mut().next_compute_pipeline_handle;
        self.tables_mut().next_compute_pipeline_handle += 1;

        self.tables_mut().compute_pipelines.insert(
            handle,
            MockComputePipeline {
                device_handle: device,
            },
        );

        Ok(handle)
    }

    pub(super) fn destroy_compute_pipeline_impl(&self, pipeline: ComputePipelineHandle) {
        self.tables_mut().compute_pipelines.remove(&pipeline);
    }
}
