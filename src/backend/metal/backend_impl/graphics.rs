//! `GpuBackendGraphicsMut` trait impl.

use super::super::{
    Context, ContextHandle, DeviceHandle, FrameToken, GpuBackendGraphicsMut, MetalBackend,
    PipelineHandle, RenderCommand, RenderTargetHandle, Result, ShaderHandle, SurfaceHandle,
    TextureFormat, TextureHandle, pipeline, render_target, shader, surface,
};

impl GpuBackendGraphicsMut for MetalBackend {
    fn create_pipeline(
        &mut self,
        device_handle: DeviceHandle,
        vertex_shader: ShaderHandle,
        fragment_shader: ShaderHandle,
        raster: &crate::backend::shared::PipelineDesc<'_>,
    ) -> Result<PipelineHandle> {
        let mut state = self.shared.write();
        let desc = crate::backend::shared::GraphicsPipelineCreateDesc {
            device_handle,
            vertex_shader,
            fragment_shader,
            raster,
        };
        pipeline::create_with_depth(&mut state, &desc)
    }
    fn destroy_pipeline(&mut self, pipeline: PipelineHandle) {
        let mut state = self.shared.write();
        pipeline::destroy(&mut state, pipeline);
    }
    fn create_render_target_with_depth(
        &mut self,
        device: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle> {
        let mut state = self.shared.write();
        render_target::create_with_depth(&mut state, device, spec)
    }
    fn render_target_texture(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle> {
        let state = self.shared.read();
        let index = usize::try_from(index).ok()?;
        state
            .resources
            .render_targets
            .get(&target)?
            .colors
            .get(index)
            .copied()
    }
    fn destroy_render_target(&mut self, target: RenderTargetHandle) {
        let mut state = self.shared.write();
        render_target::destroy(&mut state, target);
    }
    fn render_to_target(
        &mut self,
        device: DeviceHandle,
        target: RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        commands: &[RenderCommand],
    ) -> Result<()> {
        let state = self.shared.write();
        render_target::render_to(&state, device, target, colors, commands)
    }
    fn create_surface(
        &mut self,
        device: DeviceHandle,
        window: &dyn raw_window_handle::HasWindowHandle,
        display: &dyn raw_window_handle::HasDisplayHandle,
        config: &crate::types::SurfaceConfig,
    ) -> Result<SurfaceHandle> {
        let mut state = self.shared.write();
        surface::create(&mut state, device, window, display, config)
    }
    fn destroy_surface(&mut self, surface: SurfaceHandle) {
        let mut state = self.shared.write();
        surface::destroy(&mut state, surface);
    }
    fn surface_resize(&mut self, surface: SurfaceHandle, width: u32, height: u32) -> Result<()> {
        let mut state = self.shared.write();
        surface::resize(&mut state, surface, width, height)
    }
    fn surface_size(&self, surface: SurfaceHandle) -> (u32, u32) {
        let state = self.shared.read();
        surface::size(&state, surface)
    }
    fn surface_format(&self, surface: SurfaceHandle) -> TextureFormat {
        let state = self.shared.read();
        surface::format(&state, surface)
    }
    fn surface_capabilities(
        &self,
        surface: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities> {
        let state = self.shared.read();
        surface::capabilities(&state, surface)
    }
    fn surface_set_present_mode(
        &mut self,
        surface: SurfaceHandle,
        mode: crate::types::PresentMode,
    ) -> Result<()> {
        let mut state = self.shared.write();
        surface::set_present_mode(&mut state, surface, mode)
    }
    fn begin_frame(
        &mut self,
        surface: SurfaceHandle,
        ctx: ContextHandle,
    ) -> Result<(FrameToken, TextureHandle)> {
        let mut state = self.shared.write();
        let (image, present_slot) = surface::acquire(&mut state, surface, ctx)?;
        let frame_slot = u32::try_from(image)?;
        let tex = surface::frame_texture(&state, surface)
            .context("begin_frame: surface frame texture unavailable")?;
        drop(state);
        Ok((
            FrameToken {
                surface,
                image,
                context: ctx,
                frame_slot,
                present_slot,
            },
            tex,
        ))
    }
    fn submit_frame(&mut self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue> {
        let mut state = self.shared.write();
        surface::submit_frame(&mut state, frame)
    }
    fn abandon_frame(&mut self, surface: SurfaceHandle, ctx: ContextHandle) -> Result<()> {
        let mut state = self.shared.write();
        surface::abandon_frame(&mut state, surface, ctx)
    }
    fn create_mesh_pipeline(
        &mut self,
        device: DeviceHandle,
        desc: crate::backend::GpuMeshPipelineDesc,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        depth_stencil: Option<&crate::types::DepthStencilState>,
        debug_name: Option<&str>,
    ) -> Result<PipelineHandle> {
        let mut state = self.shared.write();
        let shader_debug_name =
            debug_name.map_or_else(|| format!("mesh_pipeline#{}", desc.mesh), str::to_owned);
        pipeline::create_mesh(
            &mut state,
            device,
            desc,
            raster,
            depth_stencil,
            shader_debug_name,
        )
    }
    fn set_shader_stage_slot_remap(
        &mut self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
        remap: std::collections::HashMap<String, u32>,
    ) {
        let mut shared = self.shared.write();
        if let Some(s) = shared.resources.shaders.get_mut(&shader) {
            s.stage_slot_remaps.insert(stage, remap);
        }
    }
    fn compile_shader_stage(
        &mut self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Result<()> {
        let mut shared = self.shared.write();
        shader::ensure_stage_compiled(&mut shared, shader, stage)
    }
    fn shader_stage_interface(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Option<crate::slang::graphics_link::StageInterface> {
        let shared = self.shared.read();
        let stage_interfaces = shared
            .resources
            .shaders
            .get(&shader)?
            .reflection
            .as_ref()?
            .stage_interfaces
            .clone();
        drop(shared);
        let want = match stage {
            crate::slang::SlangStage::Vertex => "vertex",
            crate::slang::SlangStage::Fragment => "fragment",
            crate::slang::SlangStage::Mesh => "mesh",
            crate::slang::SlangStage::Amplification => "amplification",
            _ => return None,
        };
        stage_interfaces.iter().find(|s| s.stage == want).cloned()
    }
    fn apply_graphics_resource_contract(
        &mut self,
        pipeline: PipelineHandle,
        contract: &crate::slang::graphics_link::PipelineResourceContract,
    ) {
        let mut state = self.shared.write();
        if let Some(ps) = state.resources.pipelines.get_mut(&pipeline) {
            ps.push_constant_categories = contract.categories();
            if ps.binding_element_strides.len() != contract.resources.len() {
                ps.binding_element_strides = vec![None; contract.resources.len()];
            }
        }
    }
}
