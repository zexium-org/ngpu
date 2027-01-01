//! Context, submit-session, present, timeline, and graphics backend traits.

use super::backend_trait::GpuBackendMut;
use super::gpu_command::{GpuMeshPipelineDesc, GraphCommand};
use super::render_command::{RenderCommand, SubmitSync};
use super::{ContextHandle, submission_worker};
#[cfg(feature = "graphics")]
use super::{
    DeviceHandle, FrameToken, PipelineHandle, RenderTargetHandle, ShaderHandle, SurfaceHandle,
    TextureHandle,
};
#[cfg(feature = "graphics")]
use crate::types::{PresentMode, TextureFormat};
use anyhow::Result;

/// Cloned out under the global lock so [`TimelineBlockingWait::block`] runs without it.
pub trait TimelineBlockingWait: Send {
    fn block(self: Box<Self>) -> Result<()>;
}

/// Teardown detached from lookup tables; wait/finish run without the global backend mutex.
#[doc(hidden)]
pub trait ContextDestroyHandle: Send {
    fn wait(&self) -> Result<()>;
    fn finish(self: Box<Self>) -> Result<()>;
}

pub fn run_context_destroy(handle: Box<dyn ContextDestroyHandle>) {
    if let Err(e) = handle.wait() {
        tracing::error!("context destroy wait failed: {e:#}");
    }
    if let Err(e) = handle.finish() {
        tracing::error!("context destroy finish failed: {e:#}");
    }
}

#[cfg(any(test, feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
pub fn destroy_context_mut(backend: &mut dyn GpuBackendMut, ctx: ContextHandle) {
    if let Some(handle) = backend.detach_context_for_destroy(ctx) {
        run_context_destroy(handle);
    }
}
/// Cloned out so `boundary_crossed` needs no global mutex; implementations compute their own timeline value.
#[doc(hidden)]
pub trait ContextDeferredDeletionFlush: Send + Sync {
    fn flush(&self);
}

#[doc(hidden)]
pub trait ContextGpuProgress: Send + Sync {
    fn gpu_progress(&self) -> crate::timeline::TimelineValue;
}

#[doc(hidden)]
pub trait ContextReclamationScope: Send + Sync {
    fn set_epoch(&self, epoch: Option<crate::timeline::TimelineValue>);
}

pub struct NoOpReclamationScope;

impl ContextReclamationScope for NoOpReclamationScope {
    fn set_epoch(&self, _epoch: Option<crate::timeline::TimelineValue>) {}
}

#[cfg_attr(
    not(any(test, feature = "mock")),
    expect(dead_code, reason = "used by the mock backend")
)]
pub struct NoOpDeferredDeletionFlush;

impl ContextDeferredDeletionFlush for NoOpDeferredDeletionFlush {
    fn flush(&self) {}
}

#[cfg(feature = "graphics")]
#[cfg_attr(not(windows), expect(dead_code))]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent present outcome flags reported by the WSI"
)]
pub struct PresentFinishState {
    pub frame: FrameToken,
    /// Fence/timeline guarding swapchain image return (0 = immediate).
    pub return_fence: crate::timeline::TimelineValue,
    pub scratch_texture: Option<TextureHandle>,
    pub scratch_layout_updated: bool,
    pub present_timeline: crate::timeline::TimelineValue,
    pub copy_timeline: Option<crate::timeline::TimelineValue>,
    pub frame_compute_timeline: Option<crate::timeline::TimelineValue>,
    pub signal_timeline: Option<crate::timeline::TimelineValue>,
    pub render_pass_submitted: bool,
    pub present_ok: bool,
    /// Present reported the swapchain suboptimal; recreate before reuse.
    pub suboptimal: bool,
    /// Present reported the swapchain out of date; recreate before reuse.
    pub outdated: bool,
}

/// Cloned out under the global lock so present can drop it during execution.
#[cfg(feature = "graphics")]
pub trait PresentGpuWork: Send {
    fn run(self: Box<Self>) -> Result<PresentFinishState>;
}

/// Lock-free submit surface cloned at context creation: IR lowering, recording, and submit run
/// without the global backend mutex. Create/destroy still take it; on Metal they also take
/// the shared tables' write guard, waiting out in-flight session recordings.
pub trait ContextSubmitSession: Send + Sync {
    /// Commands are owned: backends may move them into recording/log
    /// structures instead of cloning the stream.
    fn submit_graph(
        &self,
        ctx: ContextHandle,
        commands: Vec<GraphCommand>,
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue>;
}

/// Every backend returns a lock-free session; none may reacquire the global mutex in `submit_graph`.
pub trait GpuBackendSubmitSession {
    fn clone_context_submit_session(
        &self,
        ctx: ContextHandle,
        backend: std::sync::Arc<std::sync::Mutex<Box<dyn GpuBackendMut>>>,
    ) -> Result<std::sync::Arc<dyn ContextSubmitSession>>;
}

#[cfg(feature = "graphics")]
pub trait GpuBackendPresentSplit {
    fn take_present_gpu_work(
        &mut self,
        frame: FrameToken,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<Box<dyn PresentGpuWork>>;

    fn finish_present(
        &mut self,
        finish: PresentFinishState,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<crate::timeline::TimelineValue>;
}

#[cfg(feature = "graphics")]
pub(super) trait GpuBackendGraphics: GpuBackendPresentSplit {}

#[cfg(feature = "graphics")]
impl<T: GpuBackendPresentSplit + ?Sized> GpuBackendGraphics for T {}

#[cfg(not(feature = "graphics"))]
pub(super) trait GpuBackendGraphics {}

#[cfg(not(feature = "graphics"))]
impl<T: ?Sized> GpuBackendGraphics for T {}

pub trait GpuBackendTimelineWait {
    /// Run the wait without holding the backend mutex, or parallel submits can deadlock with `wait_until`.
    fn take_timeline_submission_epoch_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<submission_worker::SubmissionEpochWait>>;

    fn take_timeline_blocking_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<Box<dyn TimelineBlockingWait>>>;

    fn finish_timeline_wait(
        &mut self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()>;
}

pub type UnlockedComputePrepare = Box<dyn FnOnce() -> Result<Box<dyn std::any::Any + Send>> + Send>;

/// Graphics facet of [`GpuBackendMut`]: pipelines, render targets, surfaces, and frames.
/// Split out so the compute/device trait stays reviewable; every backend implements both.
#[cfg_attr(
    all(
        not(test),
        not(any(
            feature = "mock",
            feature = "vulkan",
            all(feature = "dx12", target_os = "windows"),
            all(feature = "metal", any(target_os = "macos", target_os = "ios"))
        ))
    ),
    expect(
        dead_code,
        reason = "legacy backend entry points are retained for backend implementations; the public API submits through ContextSubmitSession"
    )
)]
pub trait GpuBackendGraphicsMut {
    #[cfg(feature = "graphics")]
    fn create_pipeline(
        &mut self,
        device: DeviceHandle,
        vertex_shader: ShaderHandle,
        fragment_shader: ShaderHandle,
        raster: &crate::backend::shared::PipelineDesc<'_>,
    ) -> Result<PipelineHandle>;
    #[cfg(feature = "graphics")]
    fn destroy_pipeline(&mut self, pipeline: PipelineHandle);
    /// Each color attachment is a backend texture owned by the target; see [`Self::render_target_texture`].
    #[cfg(feature = "graphics")]
    fn create_render_target_with_depth(
        &mut self,
        device: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle>;
    /// Texture backing attachment `index` (`None` out of range), owned by the target: do not destroy.
    /// After a pass it rests sampled, bindable as a bindless texture.
    #[cfg(feature = "graphics")]
    fn render_target_texture(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle>;
    /// Must free GPU resources and recycle descriptor slots; omitting this leaks until the heap overflows.
    #[cfg(feature = "graphics")]
    fn destroy_render_target(&mut self, target: RenderTargetHandle);
    #[cfg(feature = "graphics")]
    fn render_to_target(
        &mut self,
        device: DeviceHandle,
        target: RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        commands: &[RenderCommand],
    ) -> Result<()>;
    /// Window handle is platform-specific (HWND, `wl_surface`, `NSView`). `format_preference` falls
    /// back to the backend default; an unsupported explicit `alpha_mode` is an error.
    #[cfg(feature = "graphics")]
    fn create_surface(
        &mut self,
        device: DeviceHandle,
        window: &dyn raw_window_handle::HasWindowHandle,
        display: &dyn raw_window_handle::HasDisplayHandle,
        config: &crate::types::SurfaceConfig,
    ) -> Result<SurfaceHandle>;
    #[cfg(feature = "graphics")]
    fn destroy_surface(&mut self, surface: SurfaceHandle);
    #[cfg(feature = "graphics")]
    fn surface_resize(&mut self, surface: SurfaceHandle, width: u32, height: u32) -> Result<()>;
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
    fn surface_take_suboptimal(&mut self, _surface: SurfaceHandle) -> bool {
        false
    }
    #[cfg(feature = "graphics")]
    fn surface_set_present_mode(
        &mut self,
        _surface: SurfaceHandle,
        _mode: PresentMode,
    ) -> Result<()> {
        Ok(())
    }
    /// `ctx` owns this surface's timeline; frame submit/present and signals route through it.
    /// Recoverable failures carry a [`crate::SurfaceError`].
    #[cfg(feature = "graphics")]
    fn begin_frame(
        &mut self,
        surface: SurfaceHandle,
        ctx: ContextHandle,
    ) -> Result<(FrameToken, TextureHandle)>;
    /// Does not present. Returns the signaled timeline value; with no recorded work, the latest
    /// completed or scheduled value for the backend.
    #[cfg(feature = "graphics")]
    fn submit_frame(&mut self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue>;
    /// Return the acquired image without presenting its contents, settling
    /// its bookkeeping (`SwapchainReturned` routes to `ctx`) exactly once.
    /// Idempotent: no acquired image is a no-op, including after a present
    /// that already returned it.
    #[cfg(feature = "graphics")]
    fn abandon_frame(&mut self, surface: SurfaceHandle, ctx: ContextHandle) -> Result<()>;
    #[cfg(feature = "graphics")]
    fn create_mesh_pipeline(
        &mut self,
        device: DeviceHandle,
        desc: GpuMeshPipelineDesc,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        depth_stencil: Option<&crate::types::DepthStencilState>,
        debug_name: Option<&str>,
    ) -> Result<PipelineHandle> {
        let _ = (device, desc, raster, depth_stencil, debug_name);
        anyhow::bail!("mesh pipelines are not supported on this backend")
    }
    #[cfg(feature = "graphics")]
    fn set_shader_stage_slot_remap(
        &mut self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
        remap: std::collections::HashMap<String, u32>,
    ) {
        let _ = (shader, stage, remap);
    }
    #[cfg(feature = "graphics")]
    fn compile_shader_stage(
        &mut self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Result<()> {
        let _ = (shader, stage);
        Ok(())
    }
    #[cfg(feature = "graphics")]
    fn shader_stage_interface(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Option<crate::slang::graphics_link::StageInterface> {
        let _ = (shader, stage);
        None
    }
    #[cfg(feature = "graphics")]
    fn apply_graphics_resource_contract(
        &mut self,
        pipeline: PipelineHandle,
        contract: &crate::slang::graphics_link::PipelineResourceContract,
    ) {
        let _ = (pipeline, contract);
    }
}
