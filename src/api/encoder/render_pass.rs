//! Render-pass recording; drop finalizes the pass as one draw segment.

mod begin;
mod finalize;
mod methods;
#[cfg(test)]
mod tests;

use super::CommandEncoder;
use crate::api::RenderTarget;
use crate::backend::{BarrierResource, DeclaredUse, RenderCommand};
use crate::types::{
    Color, ColorPassOps, DepthFormat, LoadOp, ResourceAccess, ResourceCategory, SampleCount,
    StoreOp, TextureFormat,
};

/// One color output; `colors[i]` is pass slot `i` (pipeline `targets[i]`).
pub struct ColorAttachment<'a> {
    /// Destination; all attachments must share one render target.
    pub target: &'a RenderTarget,
    /// Attachment index in the render target.
    pub index: u32,
    pub load: LoadOp<Color>,
    pub store: StoreOp,
}

pub struct RenderPassDesc<'a> {
    pub label: Option<&'a str>,
    /// Color outputs (1 to [`crate::types::MAX_COLOR_TARGETS`]).
    pub colors: &'a [ColorAttachment<'a>],
    /// Depth clear value; `None` does not clear.
    pub depth_clear: Option<f32>,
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
        const PIPELINE_BOUND = 1 << 3;
        const VALID = 1 << 4;
    }
}

/// Render pass; finalized on drop.
#[must_use = "bind the pass to a variable and keep it alive while recording"]
pub struct RenderPass<'a> {
    pub(super) encoder: &'a mut CommandEncoder,
    pub(super) target: u64,
    /// Size of the attachments in pixels.
    pub(super) extent: [u32; 2],
    pub(super) colors: Vec<ColorPassOps>,
    /// Color attachment handles in `colors` order, recorded as attachment
    /// writes for barrier derivation.
    pub(super) attachments: Vec<u64>,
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
