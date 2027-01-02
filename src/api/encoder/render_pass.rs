//! Render-pass recording; drop finalizes the pass as one draw segment.

#[path = "render_pass/begin.rs"]
mod begin;
#[path = "render_pass/finalize.rs"]
mod finalize;
#[path = "render_pass/methods.rs"]
mod methods;
#[cfg(test)]
#[path = "render_pass/tests.rs"]
mod tests;

use super::super::encoder::FrameCommandEncoder;
use crate::api::pipeline::{PassProof, RenderTarget};
use crate::backend::{BarrierResource, DeclaredUse, RenderCommand};
use crate::handles::{RenderTargetHandle, TextureHandle};
use crate::types::{
    Color, ColorPassOps, DepthFormat, LoadOp, ResourceAccess, ResourceCategory, SampleCount,
    StoreOp, TextureFormat,
};
use std::marker::PhantomData;

/// One color output; `colors[i]` is pass slot `i` (pipeline
/// `targets[i]`). The target's compile-time count `N` matches the
/// pass descriptor's.
pub struct ColorAttachment<'d, 'a, const N: usize> {
    /// Destination; all attachments must share one render target.
    pub target: &'a RenderTarget<'d, N>,
    /// Attachment index in the render target.
    pub index: u32,
    /// Load operation at pass begin.
    pub load: LoadOp<Color>,
    /// Store operation at pass end.
    pub store: StoreOp,
}

/// Render pass descriptor with compile-time color count `N`
/// (1 to [`crate::types::MAX_COLOR_TARGETS`]).
pub struct RenderPassDesc<'d, 'a, const N: usize> {
    /// Optional label.
    pub label: Option<&'a str>,
    /// Color outputs, in pass-slot order.
    pub colors: &'a [ColorAttachment<'d, 'a, N>; N],
    /// Depth clear value; `None` does not clear.
    pub depth_clear: Option<f32>,
    /// Attachment-compatibility proof minted by
    /// `RenderTarget::prove_pipeline`. When present,
    /// `set_pipeline` validates only proof identity and skips
    /// the format/sample/depth scan; `None` scans at bind time.
    /// There is no separate proven entry point.
    pub proof: Option<PassProof<'d, N>>,
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub(super) struct RenderPassState: u8 {
        /// Target has depth; recorded as implicit depth-attachment use.
        const HAS_DEPTH = 1 << 0;
        /// Depth is cleared (`depth_clear` is `Some`); clearing is a write.
        const DEPTH_CLEAR = 1 << 1;
        /// A depth-writing pipeline was bound.
        const DEPTH_WRITE = 1 << 2;
        const VALID = 1 << 3;
    }
}

/// Render pass; finalized on drop.
///
/// `S` is the pipeline state: `NoPipeline` until `set_pipeline`/`set_mesh_pipeline` consumes
/// it and returns `BoundDraw<Raster, Sig>`/`BoundDraw<Mesh, Sig>`, so draws before a
/// pipeline and raster/mesh draw mixing are compile errors.
#[must_use = "bind the pass to a variable and keep it alive while recording"]
pub struct FrameRenderPass<'d, 'f, 'a, S, const N: usize> {
    pub(super) inner: RenderPassInner<'d, 'f, 'a>,
    pub(super) marker: PhantomData<S>,
}

/// Ordinary render pass: no frame borrow.
pub type RenderPass<'d, 'a, S, const N: usize> = FrameRenderPass<'d, 'static, 'a, S, N>;

impl<'d, 'f, 'a, S, const N: usize> FrameRenderPass<'d, 'f, 'a, S, N> {
    /// Move the recording state into a pass of state `T` without
    /// finalizing: the inner state is transferred, not dropped.
    pub(super) fn transition<T>(self) -> FrameRenderPass<'d, 'f, 'a, T, N> {
        let this = std::mem::ManuallyDrop::new(self);
        // SAFETY: `this` is never dropped, so reading `inner` out
        // moves it exactly once into the returned pass, which owns
        // finalization from here. The marker is zero-sized.
        let inner = unsafe { std::ptr::read(&raw const this.inner) };
        FrameRenderPass {
            inner,
            marker: PhantomData,
        }
    }
}

/// Recording state shared by every render-pass typestate;
/// finalized on drop.
pub(super) struct RenderPassInner<'d, 'f, 'a> {
    pub(super) encoder: &'a mut FrameCommandEncoder<'d, 'f>,
    /// `None` only for an invalid pass (no shared target); never recorded.
    pub(super) target: Option<RenderTargetHandle>,
    pub(super) colors: Vec<ColorPassOps>,
    /// Color attachment handles in `colors` order, recorded as attachment
    /// writes for barrier derivation.
    pub(super) attachments: Vec<TextureHandle>,
    pub(super) state: RenderPassState,
    pub(super) slot_formats: Vec<TextureFormat>,
    pub(super) depth_format: Option<DepthFormat>,
    pub(super) sample_count: SampleCount,
    pub(super) commands: Vec<RenderCommand>,
    /// Declared uses consumed by the next draw.
    pub(super) staged_uses: Vec<DeclaredUse>,
    /// Consumed declared uses, emitted as a pre-pass marker on drop.
    pub(super) declared_uses: Vec<DeclaredUse>,
    /// Expected kind per slot of the current pipeline.
    pub(super) expected: Vec<Option<(ResourceCategory, ResourceAccess)>>,
    /// Attachment proof from the descriptor, if any: pipeline raw
    /// handle it was minted for.
    pub(super) proof_pipeline: Option<crate::handles::PipelineHandle>,
    /// Latest binding set, for declare-miss validation; empty unless enabled.
    pub(super) bound_resources: Vec<BarrierResource>,
    /// Vertex buffer, for declare-miss validation.
    pub(super) vertex_buffer: Option<BarrierResource>,
    /// Index buffer, for declare-miss validation.
    pub(super) index_buffer: Option<BarrierResource>,
    /// Union of resources bound by any draw, for declare-miss validation.
    /// Declarations hoist before the pass and union, so the check at pass
    /// end compares unions, not per-draw sets.
    pub(super) bound_union: Vec<BarrierResource>,
}

/// Which fixed-function buffers a draw reads, for declare-miss validation.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DrawKind {
    /// Mesh dispatch: no vertex/index fetch.
    Mesh,
    Draw,
    Indexed,
}
