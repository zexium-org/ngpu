//! Graphics facet of [`GpuBackend`]: pipelines, render targets, surfaces, and frames.
//! Split out so the compute/device trait stays reviewable, mirroring
//! `GpuBackendGraphicsMut` on the `&mut self` side.
//!
//! [`GpuBackend`]: super::GpuBackend

#[cfg(feature = "graphics")]
use super::super::{
    ContextHandle, DeviceHandle, FrameToken, GpuMeshPipelineDesc, PipelineHandle,
    PresentFinishState, PresentGpuWork, PresentMode, RenderTargetHandle, Result, ShaderHandle,
    SurfaceHandle, TextureFormat, TextureHandle,
};
#[cfg(feature = "graphics")]
use super::backend::DeferredDestroy;
use super::backend::SerialBackend;

/// `&self` graphics interface; see [`GpuBackend`] for the synchronization contract.
///
/// [`GpuBackend`]: super::GpuBackend
pub trait GpuBackendGraphicsShared {
    #[cfg(feature = "graphics")]
    fn create_pipeline(
        &self,
        device: DeviceHandle,
        vertex_shader: ShaderHandle,
        fragment_shader: ShaderHandle,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        debug_name: Option<&str>,
    ) -> Result<PipelineHandle>;

    #[cfg(feature = "graphics")]
    fn destroy_pipeline(&self, pipeline: PipelineHandle);

    #[cfg(feature = "graphics")]
    fn create_render_target_with_depth(
        &self,
        device: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle>;

    #[cfg(feature = "graphics")]
    fn render_target_texture(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle>;

    #[cfg(feature = "graphics")]
    fn destroy_render_target(&self, target: RenderTargetHandle);

    #[cfg(feature = "graphics")]
    fn create_surface(
        &self,
        device: DeviceHandle,
        window: &dyn raw_window_handle::HasWindowHandle,
        display: &dyn raw_window_handle::HasDisplayHandle,
        config: &crate::types::SurfaceDesc<'_>,
    ) -> Result<SurfaceHandle>;

    #[cfg(feature = "graphics")]
    fn set_surface_debug_name(&self, surface: SurfaceHandle, name: &str);

    #[cfg(feature = "graphics")]
    fn destroy_surface(&self, surface: SurfaceHandle);

    #[cfg(feature = "graphics")]
    fn surface_resize(&self, surface: SurfaceHandle, width: u32, height: u32) -> Result<()>;

    #[cfg(feature = "graphics")]
    fn surface_size(&self, surface: SurfaceHandle) -> (u32, u32);

    #[cfg(feature = "graphics")]
    fn surface_format(&self, surface: SurfaceHandle) -> TextureFormat;

    #[cfg(feature = "graphics")]
    fn surface_capabilities(
        &self,
        surface: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities>;

    #[cfg(feature = "graphics")]
    fn surface_take_suboptimal(&self, surface: SurfaceHandle) -> bool;

    #[cfg(feature = "graphics")]
    fn surface_set_present_mode(&self, surface: SurfaceHandle, mode: PresentMode) -> Result<()>;

    #[cfg(feature = "graphics")]
    fn begin_frame(
        &self,
        surface: SurfaceHandle,
        ctx: ContextHandle,
    ) -> Result<(FrameToken, TextureHandle)>;

    #[cfg(feature = "graphics")]
    fn submit_frame(&self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue>;

    #[cfg(feature = "graphics")]
    fn abandon_frame(&self, surface: SurfaceHandle, ctx: ContextHandle) -> Result<()>;

    #[cfg(feature = "graphics")]
    fn create_mesh_pipeline(
        &self,
        device: DeviceHandle,
        desc: GpuMeshPipelineDesc,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        depth_stencil: Option<&crate::types::DepthStencilState>,
        debug_name: Option<&str>,
    ) -> Result<PipelineHandle>;

    #[cfg(feature = "graphics")]
    fn set_shader_stage_slot_remap(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
        remap: std::collections::HashMap<String, u32>,
    );

    #[cfg(feature = "graphics")]
    fn compile_shader_stage(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Result<()>;

    #[cfg(feature = "graphics")]
    fn shader_stage_interface(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Option<crate::slang::graphics_link::StageInterface>;

    #[cfg(feature = "graphics")]
    fn apply_graphics_resource_contract(
        &self,
        pipeline: PipelineHandle,
        contract: &crate::slang::graphics_link::PipelineResourceContract,
    );

    #[cfg(feature = "graphics")]
    fn take_present_gpu_work(
        &self,
        frame: FrameToken,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<Box<dyn PresentGpuWork>>;

    #[cfg(feature = "graphics")]
    fn finish_present(
        &self,
        finish: PresentFinishState,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<crate::timeline::TimelineValue>;
}

impl GpuBackendGraphicsShared for SerialBackend {
    #[cfg(feature = "graphics")]
    fn create_pipeline(
        &self,
        device: DeviceHandle,
        vertex_shader: ShaderHandle,
        fragment_shader: ShaderHandle,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        debug_name: Option<&str>,
    ) -> Result<PipelineHandle> {
        self.lock()
            .create_pipeline(device, vertex_shader, fragment_shader, raster, debug_name)
    }

    #[cfg(feature = "graphics")]
    fn destroy_pipeline(&self, pipeline: PipelineHandle) {
        self.enqueue_destroy(DeferredDestroy::Pipeline(pipeline));
    }

    #[cfg(feature = "graphics")]
    fn create_render_target_with_depth(
        &self,
        device: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle> {
        self.lock().create_render_target_with_depth(device, spec)
    }

    #[cfg(feature = "graphics")]
    fn render_target_texture(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle> {
        self.lock().render_target_texture(target, index)
    }

    #[cfg(feature = "graphics")]
    fn destroy_render_target(&self, target: RenderTargetHandle) {
        self.enqueue_destroy(DeferredDestroy::RenderTarget(target));
    }

    #[cfg(feature = "graphics")]
    fn create_surface(
        &self,
        device: DeviceHandle,
        window: &dyn raw_window_handle::HasWindowHandle,
        display: &dyn raw_window_handle::HasDisplayHandle,
        config: &crate::types::SurfaceDesc<'_>,
    ) -> Result<SurfaceHandle> {
        self.lock().create_surface(device, window, display, config)
    }

    #[cfg(feature = "graphics")]
    fn set_surface_debug_name(&self, surface: SurfaceHandle, name: &str) {
        self.lock().set_surface_debug_name(surface, name);
    }

    #[cfg(feature = "graphics")]
    fn destroy_surface(&self, surface: SurfaceHandle) {
        self.enqueue_destroy(DeferredDestroy::Surface(surface));
    }

    #[cfg(feature = "graphics")]
    fn surface_resize(&self, surface: SurfaceHandle, width: u32, height: u32) -> Result<()> {
        self.lock().surface_resize(surface, width, height)
    }

    #[cfg(feature = "graphics")]
    fn surface_size(&self, surface: SurfaceHandle) -> (u32, u32) {
        self.lock().surface_size(surface)
    }

    #[cfg(feature = "graphics")]
    fn surface_format(&self, surface: SurfaceHandle) -> TextureFormat {
        self.lock().surface_format(surface)
    }

    #[cfg(feature = "graphics")]
    fn surface_capabilities(
        &self,
        surface: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities> {
        self.lock().surface_capabilities(surface)
    }

    #[cfg(feature = "graphics")]
    fn surface_take_suboptimal(&self, surface: SurfaceHandle) -> bool {
        self.lock().surface_take_suboptimal(surface)
    }

    #[cfg(feature = "graphics")]
    fn surface_set_present_mode(&self, surface: SurfaceHandle, mode: PresentMode) -> Result<()> {
        self.lock().surface_set_present_mode(surface, mode)
    }

    #[cfg(feature = "graphics")]
    fn begin_frame(
        &self,
        surface: SurfaceHandle,
        ctx: ContextHandle,
    ) -> Result<(FrameToken, TextureHandle)> {
        self.lock().begin_frame(surface, ctx)
    }

    #[cfg(feature = "graphics")]
    fn submit_frame(&self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue> {
        self.lock().submit_frame(frame)
    }

    #[cfg(feature = "graphics")]
    fn abandon_frame(&self, surface: SurfaceHandle, ctx: ContextHandle) -> Result<()> {
        self.lock().abandon_frame(surface, ctx)
    }

    #[cfg(feature = "graphics")]
    fn create_mesh_pipeline(
        &self,
        device: DeviceHandle,
        desc: GpuMeshPipelineDesc,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        depth_stencil: Option<&crate::types::DepthStencilState>,
        debug_name: Option<&str>,
    ) -> Result<PipelineHandle> {
        self.lock()
            .create_mesh_pipeline(device, desc, raster, depth_stencil, debug_name)
    }

    #[cfg(feature = "graphics")]
    fn set_shader_stage_slot_remap(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
        remap: std::collections::HashMap<String, u32>,
    ) {
        self.lock()
            .set_shader_stage_slot_remap(shader, stage, remap);
    }

    #[cfg(feature = "graphics")]
    fn compile_shader_stage(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Result<()> {
        self.lock().compile_shader_stage(shader, stage)
    }

    #[cfg(feature = "graphics")]
    fn shader_stage_interface(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Option<crate::slang::graphics_link::StageInterface> {
        self.lock().shader_stage_interface(shader, stage)
    }

    #[cfg(feature = "graphics")]
    fn apply_graphics_resource_contract(
        &self,
        pipeline: PipelineHandle,
        contract: &crate::slang::graphics_link::PipelineResourceContract,
    ) {
        self.lock()
            .apply_graphics_resource_contract(pipeline, contract);
    }

    #[cfg(feature = "graphics")]
    fn take_present_gpu_work(
        &self,
        frame: FrameToken,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<Box<dyn PresentGpuWork>> {
        self.lock().take_present_gpu_work(frame, submit_tv)
    }

    #[cfg(feature = "graphics")]
    fn finish_present(
        &self,
        finish: PresentFinishState,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<crate::timeline::TimelineValue> {
        self.lock().finish_present(finish, submit_tv)
    }
}
