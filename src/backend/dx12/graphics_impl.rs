use super::instance::Dx12Backend;
use super::{pipeline, render_target, shader, submit_session, surface};
use crate::backend::{
    ContextHandle, DeviceHandle, FrameToken, GpuBackendGraphicsMut, PipelineHandle, RenderCommand,
    RenderTargetHandle, ShaderHandle, SurfaceHandle, TextureFormat, TextureHandle,
};
use crate::sync::RwLockExt;
use anyhow::{Context, Result};

impl GpuBackendGraphicsMut for Dx12Backend {
    fn create_pipeline(
        &mut self,
        device_handle: DeviceHandle,
        vertex_shader: ShaderHandle,
        fragment_shader: ShaderHandle,
        raster: &crate::backend::shared::PipelineDesc<'_>,
    ) -> Result<PipelineHandle> {
        let desc = crate::backend::shared::GraphicsPipelineCreateDesc {
            device_handle,
            vertex_shader,
            fragment_shader,
            raster,
        };
        if raster.depth_stencil.is_some() {
            pipeline::create_with_depth(&self.state, &desc)
        } else {
            pipeline::create(&self.state, &desc)
        }
    }
    fn destroy_pipeline(&mut self, pipeline_handle: PipelineHandle) {
        pipeline::destroy(&self.state, pipeline_handle);
    }
    fn create_render_target_with_depth(
        &mut self,
        device_handle: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle> {
        render_target::create_with_depth(&self.state, device_handle, spec)
    }
    fn render_target_texture(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle> {
        let index = usize::try_from(index).ok()?;
        self.state
            .resources
            .render_targets
            .read_unpoisoned()
            .entries
            .get(&target)?
            .colors
            .get(index)
            .copied()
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
        render_target::render(&self.state, device_handle, target, colors, commands)
    }
    fn create_surface(
        &mut self,
        device_handle: DeviceHandle,
        window: &dyn raw_window_handle::HasWindowHandle,
        display: &dyn raw_window_handle::HasDisplayHandle,
        config: &crate::types::SurfaceConfig,
    ) -> Result<SurfaceHandle> {
        surface::create(&mut self.state, device_handle, window, display, config)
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
        surface::resize(&mut self.state, surface_handle, width, height)
    }
    fn surface_size(&self, surface_handle: SurfaceHandle) -> (u32, u32) {
        surface::size(&self.state, surface_handle)
    }
    fn surface_format(&self, surface_handle: SurfaceHandle) -> TextureFormat {
        surface::format(&self.state, surface_handle)
    }
    fn surface_capabilities(
        &self,
        surface_handle: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities> {
        surface::capabilities(&self.state, surface_handle)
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
        let tex = surface::frame_texture(&self.state, surface_handle)
            .context("begin_frame: surface frame texture unavailable")?;
        Ok((
            FrameToken {
                surface: surface_handle,
                image,
                context: ctx,
                frame_slot: u32::try_from(image)?,
                present_slot,
            },
            tex,
        ))
    }
    fn submit_frame(&mut self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue> {
        surface::submit_frame(&mut self.state, frame)
    }
    fn abandon_frame(&mut self, surface_handle: SurfaceHandle, ctx: ContextHandle) -> Result<()> {
        surface::abandon_frame(&mut self.state, surface_handle, ctx);
        Ok(())
    }
    fn create_mesh_pipeline(
        &mut self,
        device_handle: DeviceHandle,
        desc: crate::backend::GpuMeshPipelineDesc,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        depth_stencil: Option<&crate::types::DepthStencilState>,
        debug_name: Option<&str>,
    ) -> Result<PipelineHandle> {
        pipeline::create_mesh(
            &self.state,
            device_handle,
            desc.mesh,
            desc.fragment,
            desc.amplification,
            raster,
            depth_stencil,
            debug_name,
        )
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
        let _ = shader::ensure_stage_compiled(&self.state, shader, stage)?;
        Ok(())
    }
    fn shader_stage_interface(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Option<crate::slang::graphics_link::StageInterface> {
        let shaders = self.state.resources.shaders.read_unpoisoned();
        let reflection = shaders.entries.get(&shader)?.reflection.as_ref()?;
        let want = match stage {
            crate::slang::SlangStage::Vertex => "vertex",
            crate::slang::SlangStage::Fragment => "fragment",
            crate::slang::SlangStage::Mesh => "mesh",
            crate::slang::SlangStage::Amplification => "amplification",
            _ => return None,
        };
        let owned = reflection
            .stage_interfaces
            .iter()
            .find(|s| s.stage == want)
            .cloned();
        drop(shaders);
        owned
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
            ps.push_constant_categories = contract.categories().into();
            ps.push_constant_slot_kinds = contract
                .resources
                .iter()
                .map(crate::slang::graphics_link::PipelineResource::slot_kind)
                .collect();
            if ps.binding_element_strides.len() != contract.resources.len() {
                ps.binding_element_strides = vec![None; contract.resources.len()];
            }
        }
    }
}

impl crate::backend::GpuBackendSubmitSession for Dx12Backend {
    fn clone_context_submit_session(
        &self,
        ctx: ContextHandle,
        _backend: std::sync::Arc<std::sync::Mutex<Box<dyn crate::backend::GpuBackendMut>>>,
    ) -> anyhow::Result<std::sync::Arc<dyn crate::backend::ContextSubmitSession>> {
        let session = submit_session::Dx12SubmitSession::clone_from_state(&self.state, ctx)?;
        Ok(session)
    }
}
