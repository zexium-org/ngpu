use super::super::{
    ComputePipelineHandle, ContextHandle, DeviceHandle, GpuBackendMut, MutexExt,
    RayTracingPipelineHandle, Result, RwLockExt, SamplerHandle, ShaderHandle, TextureFlags,
    TextureFormat, TextureHandle, TextureKind, compute, external, rt_pipeline, sampler, shader,
    texture,
};
use super::instance::VulkanBackend;

impl VulkanBackend {
    pub(super) fn create_shader_with_paths_impl(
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

    pub(super) fn create_shader_with_checks_impl(
        &self,
        device_handle: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
        layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    ) -> Result<ShaderHandle> {
        shader::create(
            &self.state.devices.logical,
            &self.state.resources.shaders,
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

    pub(super) fn destroy_shader_impl(&self, shader_handle: ShaderHandle) {
        shader::destroy(
            &self.state.devices.logical,
            &self.state.resources.shaders,
            shader_handle,
        );
    }

    pub(super) fn create_texture_impl(
        &self,
        device_handle: DeviceHandle,
        extent: crate::backend::TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle> {
        texture::create(
            &self.state.instance,
            &self.state.devices.logical,
            &self.state.resources.textures,
            device_handle,
            extent,
            format,
            access,
            (flags, texture::Placement::Dedicated),
        )
    }

    pub(super) fn create_texture_pooled_impl(
        &self,
        device_handle: DeviceHandle,
        extent: crate::backend::TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle> {
        texture::create(
            &self.state.instance,
            &self.state.devices.logical,
            &self.state.resources.textures,
            device_handle,
            extent,
            format,
            access,
            (flags, texture::Placement::Heap),
        )
    }

    pub(super) fn import_external_texture_impl(
        &self,
        device_handle: DeviceHandle,
        desc: &crate::external_import::ExternalImportDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        external::import(
            &self.state.instance,
            &self.state.devices.logical,
            &self.state.resources.textures,
            device_handle,
            desc,
        )
    }

    pub(super) fn write_texture_region_impl(
        &self,
        texture_handle: TextureHandle,
        region: crate::backend::TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        texture::write_region(
            &self.state.instance,
            &self.state.devices.logical,
            &self.state.resources.textures,
            texture_handle,
            region,
            data,
        )
    }

    pub(super) fn destroy_texture_impl(&self, texture_handle: TextureHandle) {
        texture::destroy(
            &self.state,
            &self.state.devices.logical,
            &self.state.resources.textures,
            texture_handle,
        );
    }

    pub(super) fn set_texture_debug_name_impl(&self, handle: TextureHandle, name: &str) {
        if !self.state.enable_validation {
            return;
        }
        texture::set_debug_name(
            &self.state.instance,
            &self.state.devices.logical,
            &self.state.resources.textures,
            handle,
            name,
        );
    }

    pub(super) fn set_buffer_debug_name_impl(
        &self,
        handle: super::super::BufferHandle,
        name: &str,
    ) {
        if !self.state.enable_validation {
            return;
        }
        let Some((device_handle, buffer)) = self
            .state
            .resources
            .buffers
            .read_unpoisoned()
            .entries
            .get(&handle)
            .map(|bs| (bs.device_handle, bs.buffer))
        else {
            return;
        };
        let Some(ld) = self.state.devices.logical.get(&device_handle) else {
            return;
        };
        super::super::debug_utils::set_object_name(
            &self.state.instance,
            ld,
            crate::backend::vulkan::sys::VkObjectType::OBJECT_TYPE_BUFFER,
            buffer.raw(),
            name,
        );
    }

    pub(super) fn set_sampler_debug_name_impl(&self, handle: SamplerHandle, name: &str) {
        if !self.state.enable_validation {
            return;
        }
        let Some((device_handle, sampler)) = self
            .state
            .resources
            .samplers
            .read_unpoisoned()
            .entries
            .get(&handle)
            .map(|ss| (ss.device_handle, ss.sampler))
        else {
            return;
        };
        let Some(ld) = self.state.devices.logical.get(&device_handle) else {
            return;
        };
        super::super::debug_utils::set_object_name(
            &self.state.instance,
            ld,
            crate::backend::vulkan::sys::VkObjectType::OBJECT_TYPE_SAMPLER,
            sampler.raw(),
            name,
        );
    }

    pub(super) fn texture_bindless_index_impl(
        &self,
        texture_handle: TextureHandle,
        mip_level: u32,
    ) -> Option<u32> {
        texture::bindless_index(&self.state.resources.textures, texture_handle, mip_level)
    }

    pub(super) fn texture_bindless_sampled_index_impl(
        &self,
        texture_handle: TextureHandle,
    ) -> Option<u32> {
        texture::bindless_sampled_index(&self.state.resources.textures, texture_handle)
    }

    pub(super) fn create_sampler_impl(
        &self,
        device_handle: DeviceHandle,
        desc: &crate::types::SamplerDesc<'_>,
    ) -> Result<SamplerHandle> {
        sampler::create(
            &self.state.devices.logical,
            &self.state.resources.samplers,
            device_handle,
            desc,
        )
    }

    pub(super) fn destroy_sampler_impl(&self, sampler_handle: SamplerHandle) {
        sampler::destroy(&self.state, sampler_handle);
    }

    pub(super) fn sampler_bindless_index_impl(&self, sampler_handle: SamplerHandle) -> Option<u32> {
        sampler::bindless_index(&self.state.resources.samplers, sampler_handle)
    }

    pub(super) fn create_compute_pipeline_impl(
        &self,
        device_handle: DeviceHandle,
        compute_shader: ShaderHandle,
        debug_name: Option<&str>,
    ) -> Result<ComputePipelineHandle> {
        let cs_module = {
            let _st =
                crate::shader_timing::scope("vk.ensure_stage_compiled", debug_name.unwrap_or(""));
            self.ensure_shader_stage_compiled(compute_shader, crate::slang::SlangStage::Compute)?
        };

        let (cats, strides) = {
            let shaders = self.state.resources.shaders.read_unpoisoned();
            shaders
                .entries
                .get(&compute_shader)
                .and_then(|s| s.reflection.as_ref())
                .map_or_default(|r| {
                    (
                        r.push_constant_categories.clone(),
                        r.binding_element_strides.clone(),
                    )
                })
        };

        let shader_debug_name =
            debug_name.map_or_else(|| format!("compute_shader#{compute_shader}"), str::to_owned);

        let handle = compute::create(
            &self.state.devices.logical,
            &self.state.resources.compute_pipelines,
            device_handle,
            cs_module,
            shader_debug_name,
        )?;

        if let Some(ps) = self
            .state
            .resources
            .compute_pipelines
            .write_unpoisoned()
            .entries
            .get_mut(&handle)
        {
            ps.push_constant_categories = cats;
            ps.binding_element_strides = strides;
        }
        Ok(handle)
    }

    pub(super) fn destroy_compute_pipeline_impl(&self, pipeline_handle: ComputePipelineHandle) {
        compute::destroy(
            &self.state.devices.logical,
            &self.state.resources.compute_pipelines,
            pipeline_handle,
        );
    }

    pub(super) fn create_ray_tracing_pipeline_impl(
        &self,
        device_handle: DeviceHandle,
        desc: crate::backend::GpuRayTracingPipelineDesc,
        debug_name: Option<&str>,
    ) -> Result<RayTracingPipelineHandle> {
        let rgen = self
            .ensure_shader_stage_compiled(desc.raygen, crate::slang::SlangStage::RayGeneration)?;
        let rmiss = self.ensure_shader_stage_compiled(desc.miss, crate::slang::SlangStage::Miss)?;
        let rchit = self
            .ensure_shader_stage_compiled(desc.closest_hit, crate::slang::SlangStage::ClosestHit)?;
        let (cats, strides) = {
            let shaders = self.state.resources.shaders.read_unpoisoned();
            shaders.entries.get(&desc.raygen).map_or_default(|s| {
                let (cats, strides) = s.reflection.as_ref().map_or_default(|r| {
                    (
                        r.push_constant_categories.clone(),
                        r.binding_element_strides.clone(),
                    )
                });
                if cats.is_empty() {
                    (
                        crate::slang::virtual_main::extract_push_constant_categories(
                            &s.slang_source,
                        ),
                        strides,
                    )
                } else {
                    (cats, strides)
                }
            })
        };
        let shader_debug_name =
            debug_name.map_or_else(|| format!("rt_pipeline#{}", desc.raygen), str::to_owned);
        let handle = rt_pipeline::create(
            &self.state.instance,
            &self.state.devices.logical,
            &self.state.resources.rt_pipelines,
            device_handle,
            rgen,
            rmiss,
            rchit,
            shader_debug_name,
        )?;
        if let Some(ps) = self
            .state
            .resources
            .rt_pipelines
            .write_unpoisoned()
            .entries
            .get_mut(&handle)
        {
            ps.push_constant_categories = cats;
            ps.binding_element_strides = strides;
        }
        Ok(handle)
    }

    pub(super) fn destroy_ray_tracing_pipeline_impl(
        &self,
        pipeline_handle: RayTracingPipelineHandle,
    ) {
        rt_pipeline::destroy(
            &self.state.devices.logical,
            &self.state.resources.rt_pipelines,
            pipeline_handle,
        );
    }

    pub(super) fn poll_signals_impl(
        &mut self,
        ctx: ContextHandle,
        progress: crate::timeline::TimelineValue,
    ) -> Vec<crate::signal::QueuedSignal> {
        let Ok(device_handle) = self.context_device(ctx) else {
            return Vec::new();
        };
        let signal_queue = self
            .state
            .contexts
            .map
            .read_unpoisoned()
            .get(&ctx)
            .map(|sc| std::sync::Arc::clone(&sc.lock_unpoisoned().signal_queue));
        let Some(signal_queue) = signal_queue else {
            return Vec::new();
        };
        for surface in self.state.resources.surfaces.values_mut() {
            if surface.device_handle != device_handle {
                continue;
            }
            surface.pending_swapchain_returns.retain(|&(idx, tv)| {
                if progress >= tv {
                    signal_queue
                        .push(crate::signal::Signal::SwapchainReturned { image_index: idx });
                    surface.pending_acquire_count = surface.pending_acquire_count.saturating_sub(1);
                    false
                } else {
                    true
                }
            });
        }
        crate::signal::drain_all_queued_signals(&signal_queue)
    }
}
