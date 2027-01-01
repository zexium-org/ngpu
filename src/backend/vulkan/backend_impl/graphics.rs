use super::super::{
    Context, ContextHandle, DeviceHandle, FrameToken, GpuBackendGraphicsMut, PipelineHandle,
    RenderCommand, RenderTargetHandle, Result, RwLockExt, ShaderHandle, SurfaceHandle,
    TextureFormat, TextureHandle, debug_utils, frame_table, pipeline, render_commands,
    render_target, surface, types,
};
use super::instance::{VulkanBackend, render_reflection_data};

impl GpuBackendGraphicsMut for VulkanBackend {
    fn create_pipeline(
        &mut self,
        device_handle: DeviceHandle,
        vertex_shader: ShaderHandle,
        fragment_shader: ShaderHandle,
        raster: &crate::backend::shared::PipelineDesc<'_>,
    ) -> Result<PipelineHandle> {
        let vs_module =
            self.ensure_shader_stage_compiled(vertex_shader, crate::slang::SlangStage::Vertex)?;
        let fs_module =
            self.ensure_shader_stage_compiled(fragment_shader, crate::slang::SlangStage::Fragment)?;

        let (cats, strides) = render_reflection_data(
            &self.state.resources.shaders.read_unpoisoned().entries,
            vertex_shader,
            fragment_shader,
        );
        let shader_debug_name = format!("shader(vs=#{vertex_shader}, fs=#{fragment_shader})");

        let bundle = pipeline::VulkanGraphicsPipelineCreateBundle {
            devices: &self.state.devices.logical,
            pipelines: &self.state.resources.pipelines,
            device_handle,
            vs_module,
            fs_module,
            raster,
            shader_debug_name,
        };
        let handle = if raster.depth_stencil.is_some() {
            pipeline::create_with_depth(bundle)?
        } else {
            pipeline::create(bundle)?
        };

        if let Some(ps) = self
            .state
            .resources
            .pipelines
            .write_unpoisoned()
            .entries
            .get_mut(&handle)
        {
            ps.push_constant_categories = cats;
            ps.binding_element_strides = strides;
        }
        Ok(handle)
    }
    fn destroy_pipeline(&mut self, pipeline_handle: PipelineHandle) {
        pipeline::destroy(
            &self.state.devices.logical,
            &self.state.resources.pipelines,
            pipeline_handle,
        );
    }
    fn create_render_target_with_depth(
        &mut self,
        device_handle: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle> {
        self.drain_slots_before_create(device_handle);
        render_target::create_with_depth(&self.state, device_handle, spec)
    }
    fn render_target_texture(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle> {
        render_target::color_texture(&self.state.resources.render_targets, target, index)
    }
    fn destroy_render_target(&mut self, target: RenderTargetHandle) {
        render_target::destroy(&self.state, target);
    }
    fn render_to_target(
        &mut self,
        device_handle: DeviceHandle,
        target: RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        commands: &[RenderCommand],
    ) -> Result<()> {
        let instance = self.state.instance.clone();
        let frame_table =
            frame_table::ensure_legacy_frame_table(&self.state, &instance, device_handle)?;
        let render_resources = render_target::RenderToResources {
            devices: &self.state.devices.logical,
            textures: &self.state.resources.textures,
            frame_table: &frame_table,
            buffers: &self.state.resources.buffers,
            pipelines: &self.state.resources.pipelines,
            validation: self.state.validation,
        };
        render_target::render_to(
            render_resources,
            &self.state.resources.render_targets,
            device_handle,
            target,
            colors,
            commands,
            |cmd, cmds, logical_device, current_pipeline, depth_format| {
                let pipelines_read = self.state.resources.pipelines.read_unpoisoned();
                let buffers_read = self.state.resources.buffers.read_unpoisoned();
                render_commands::record(
                    cmd,
                    cmds,
                    logical_device,
                    &pipelines_read.entries,
                    &buffers_read.entries,
                    current_pipeline,
                    (frame_table.selector_slot, frame_table.table_slot),
                    depth_format,
                )
            },
        )
    }
    fn create_surface(
        &mut self,
        device_handle: DeviceHandle,
        window: &dyn raw_window_handle::HasWindowHandle,
        display: &dyn raw_window_handle::HasDisplayHandle,
        config: &crate::types::SurfaceConfig,
    ) -> Result<SurfaceHandle> {
        if !self.state.surface_extensions {
            anyhow::bail!(
                "this Vulkan instance has no surface extension; presentation is unavailable"
            );
        }
        let device = self
            .state
            .devices
            .logical
            .get(&device_handle)
            .context("Invalid device handle")?;
        if !device
            .enabled_extensions
            .contains(types::EnabledDeviceExtensions::SWAPCHAIN)
        {
            anyhow::bail!(
                "this Vulkan device has no VK_KHR_swapchain; presentation is unavailable"
            );
        }
        self.drain_slots_before_create(device_handle);
        surface::create(
            &self.state.instance,
            &self.state.devices.logical,
            &mut self.state.resources.surfaces,
            &self.state.resources.textures,
            &mut self.state.resources.next_surface_handle,
            device_handle,
            window,
            display,
            config,
        )
    }
    fn destroy_surface(&mut self, surface_handle: SurfaceHandle) {
        surface::destroy(&mut self.state, surface_handle);
    }
    fn surface_resize(
        &mut self,
        surface_handle: SurfaceHandle,
        width: u32,
        height: u32,
    ) -> Result<()> {
        surface::resize(
            &self.state.instance,
            &self.state.devices.logical,
            &mut self.state.resources.surfaces,
            &self.state.resources.textures,
            surface_handle,
            width,
            height,
            None,
        )
    }
    fn surface_size(&self, surface_handle: SurfaceHandle) -> (u32, u32) {
        surface::size(&self.state.resources.surfaces, surface_handle)
    }
    fn surface_format(&self, surface_handle: SurfaceHandle) -> TextureFormat {
        surface::format(&self.state.resources.surfaces, surface_handle)
    }
    fn surface_capabilities(
        &self,
        surface_handle: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities> {
        surface::capabilities(&self.state, surface_handle)
    }
    fn surface_take_suboptimal(&mut self, surface_handle: SurfaceHandle) -> bool {
        surface::take_suboptimal(&mut self.state.resources.surfaces, surface_handle)
    }
    fn surface_set_present_mode(
        &mut self,
        surface_handle: SurfaceHandle,
        mode: crate::types::PresentMode,
    ) -> Result<()> {
        surface::set_present_mode(&mut self.state, surface_handle, mode)
    }
    fn begin_frame(
        &mut self,
        surface_handle: SurfaceHandle,
        ctx: ContextHandle,
    ) -> Result<(FrameToken, TextureHandle)> {
        let (image, present_slot) = surface::acquire(&mut self.state, surface_handle, ctx)?;
        let tex = surface::frame_texture(&self.state.resources.surfaces, surface_handle)
            .context("begin_frame: surface frame texture unavailable")?;
        Ok((
            FrameToken {
                surface: surface_handle,
                image,
                context: ctx,
                frame_slot: present_slot,
                present_slot,
            },
            tex,
        ))
    }
    fn submit_frame(&mut self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue> {
        let r = surface::submit_frame(&mut self.state, frame);
        debug_utils::combine_validation(self.state.validation_sink.as_ref(), r)
    }
    fn abandon_frame(&mut self, surface_handle: SurfaceHandle, ctx: ContextHandle) -> Result<()> {
        surface::abandon_frame(&mut self.state, surface_handle, ctx)
    }
    fn create_mesh_pipeline(
        &mut self,
        device_handle: DeviceHandle,
        desc: crate::backend::GpuMeshPipelineDesc,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        depth_stencil: Option<&crate::types::DepthStencilState>,
        debug_name: Option<&str>,
    ) -> Result<PipelineHandle> {
        let mesh_module =
            self.ensure_shader_stage_compiled(desc.mesh, crate::slang::SlangStage::Mesh)?;
        let fs_module =
            self.ensure_shader_stage_compiled(desc.fragment, crate::slang::SlangStage::Fragment)?;
        let task_module = match desc.amplification {
            Some(h) => {
                Some(self.ensure_shader_stage_compiled(h, crate::slang::SlangStage::Amplification)?)
            }
            None => None,
        };
        let (cats, strides) = render_reflection_data(
            &self.state.resources.shaders.read_unpoisoned().entries,
            desc.mesh,
            desc.fragment,
        );
        let shader_debug_name =
            debug_name.map_or_else(|| format!("mesh_pipeline#{}", desc.mesh), str::to_owned);
        let handle = pipeline::create_mesh(
            &self.state.devices.logical,
            &self.state.resources.pipelines,
            device_handle,
            mesh_module,
            fs_module,
            task_module,
            raster,
            depth_stencil,
            shader_debug_name,
        )?;
        if let Some(ps) = self
            .state
            .resources
            .pipelines
            .write_unpoisoned()
            .entries
            .get_mut(&handle)
        {
            ps.push_constant_categories = cats;
            ps.binding_element_strides = strides;
        }
        Ok(handle)
    }
    fn set_shader_stage_slot_remap(
        &mut self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
        remap: std::collections::HashMap<String, u32>,
    ) {
        if let Some(s) = self
            .state
            .resources
            .shaders
            .write_unpoisoned()
            .entries
            .get_mut(&shader)
        {
            s.stage_slot_remaps.insert(stage, remap);
        }
    }
    fn compile_shader_stage(
        &mut self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Result<()> {
        let _ = self.ensure_shader_stage_compiled(shader, stage)?;
        Ok(())
    }
    fn shader_stage_interface(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Option<crate::slang::graphics_link::StageInterface> {
        let want = match stage {
            crate::slang::SlangStage::Vertex => "vertex",
            crate::slang::SlangStage::Fragment => "fragment",
            crate::slang::SlangStage::Mesh => "mesh",
            crate::slang::SlangStage::Amplification => "amplification",
            _ => return None,
        };
        let shaders = self.state.resources.shaders.read_unpoisoned();
        let found = shaders
            .entries
            .get(&shader)?
            .reflection
            .as_ref()?
            .stage_interfaces
            .iter()
            .find(|s| s.stage == want)
            .cloned();
        drop(shaders);
        found
    }
    fn apply_graphics_resource_contract(
        &mut self,
        pipeline: PipelineHandle,
        contract: &crate::slang::graphics_link::PipelineResourceContract,
    ) {
        if let Some(ps) = self
            .state
            .resources
            .pipelines
            .write_unpoisoned()
            .entries
            .get_mut(&pipeline)
        {
            ps.push_constant_categories = contract.categories();
            if ps.binding_element_strides.len() != contract.resources.len() {
                ps.binding_element_strides = vec![None; contract.resources.len()];
            }
        }
    }
}
