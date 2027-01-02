//! Order-preserving command recording; no analysis, hashing, or barrier
//! inference. The first invalid recording is kept and returned by
//! [`CommandEncoder::finish`].

use super::brand::Brand;
use super::pipeline::AnySignature;
use super::pipeline::ComputePipeline;
use super::resource::{AnyBufferKind, AnyTextureKind, BufferKindMarker, TextureKindMarker};
use super::resource::{Buffer, Texture};
use crate::backend::{BarrierResource, DeclaredUse, GraphCommand};
pub use crate::barrier::{Access, Stage, Usage};
pub use crate::barrier::{BufferUse, TextureUse};
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::use_stamp::StampGuard;
use std::any::Any;
use std::sync::{Arc, OnceLock};

#[path = "encoder/accel.rs"]
mod accel;
#[path = "encoder/barrier.rs"]
mod barrier;
#[path = "encoder/command.rs"]
mod command;
#[path = "encoder/copy.rs"]
mod copy;
#[path = "encoder/passes.rs"]
mod passes;
#[cfg(feature = "graphics")]
#[path = "encoder/render_pass.rs"]
mod render_pass;
#[cfg(test)]
#[path = "encoder/tests.rs"]
mod tests;

pub use accel::BlasGeometry;
pub use passes::{
    BoundDraw, BoundSignature, ComputePass, ComputePassDesc, FrameComputePass, FrameRayTracingPass,
    Mesh, NoPipeline, Raster, RayTracingPass, RayTracingPassDesc,
};
#[cfg(feature = "graphics")]
pub use render_pass::{ColorAttachment, FrameRenderPass, RenderPass, RenderPassDesc};

/// Keeps resources referenced by recorded commands alive until submission.
pub type Keepalive = Arc<dyn Any + Send + Sync>;

/// Explicit resource barrier. Surface images use
/// `FrameCommandEncoder::barrier_surface`, whose frame borrow
/// proves the recording cannot outlive the frame unsubmitted.
///
/// `K`/`L` are the buffer/texture kinds of the referenced
/// resources. They default to the erased kinds so a barrier list
/// naming only one resource kind still has a nameable type; the
/// default is never a proof, it only fills the unused parameter.
pub enum ResourceBarrier<
    'd,
    'a,
    K: BufferKindMarker = AnyBufferKind,
    L: TextureKindMarker = AnyTextureKind,
> {
    /// Barrier on a buffer.
    Buffer {
        /// The buffer.
        buffer: &'a Buffer<'d, K>,
        /// Use before the barrier.
        before: BufferUse,
        /// Use after the barrier.
        after: BufferUse,
    },
    /// Barrier on a texture.
    Texture {
        /// The texture.
        texture: &'a Texture<'d, L>,
        /// Use before the barrier.
        before: TextureUse,
        /// Use after the barrier.
        after: TextureUse,
    },
}

/// Declared resource use of a dispatch/trace/draw.
///
/// Via `declare_uses`, the queue derives barriers at submit (before
/// render-pass begin). The declared use names direction and kind (e.g.
/// [`TextureUse::FRAGMENT_SAMPLED_READ`]); its stage is replaced by the
/// declaring pass's stage.
///
/// With `NGPU_VALIDATION=declare` (or `all`), a dispatch/trace/draw that
/// declares some but not all bound resources is a validation error: barriers
/// derive only for declared resources, so the rest would race unsynchronized.
/// The bound set is the latest `set_bindings` (plus vertex/index/indirect
/// buffers); render passes check the union over the pass, matching how their
/// declarations hoist. Declaring nothing stays legal (explicit-barrier
/// style), as do samplers and acceleration structures, which cannot be
/// declared. Off, the check costs one flag test per bind/dispatch and
/// tracks nothing.
/// Kind parameters default to the erased kinds for the same
/// reason as [`ResourceBarrier`]: a use list naming only one
/// resource kind still has a nameable type.
pub enum ResourceUse<
    'd,
    'a,
    K: BufferKindMarker = AnyBufferKind,
    L: TextureKindMarker = AnyTextureKind,
> {
    /// Declared use of a buffer.
    Buffer {
        /// The buffer.
        buffer: &'a Buffer<'d, K>,
        /// Declared direction and kind; stage comes from the pass.
        usage: BufferUse,
    },
    /// Declared use of a texture.
    Texture {
        /// The texture.
        texture: &'a Texture<'d, L>,
        /// Declared direction and kind; stage comes from the pass.
        usage: TextureUse,
    },
}

// The constructors pin the unused kind parameter to the erased
// kind, so a single-kind use list infers without annotation. A
// mixed buffer+texture list with both kinds typed is written with
// the enum variants directly (or one side erased); the pin is a
// nameability device, not a proof.
impl<'d, 'a, K: BufferKindMarker> ResourceUse<'d, 'a, K, AnyTextureKind> {
    /// Declared buffer use.
    #[must_use]
    pub const fn buffer(buffer: &'a Buffer<'d, K>, usage: BufferUse) -> Self {
        Self::Buffer { buffer, usage }
    }
}

impl<'d, 'a, L: TextureKindMarker> ResourceUse<'d, 'a, AnyBufferKind, L> {
    /// Declared texture use.
    #[must_use]
    pub const fn texture(texture: &'a Texture<'d, L>, usage: TextureUse) -> Self {
        Self::Texture { texture, usage }
    }
}

/// Rectangle for texture-to-texture copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureCopyRegion {
    /// Source x.
    pub src_x: u32,
    /// Source y.
    pub src_y: u32,
    /// Destination x.
    pub dst_x: u32,
    /// Destination y.
    pub dst_y: u32,
    /// Copy width.
    pub width: u32,
    /// Copy height.
    pub height: u32,
}

/// Command encoder; [`Self::finish`] yields a [`CommandBuffer`].
///
/// `'d` is the device brand. `'f` is a surface-frame borrow
/// (`'static` for ordinary encoders from
/// [`Device::create_command_encoder`](super::device::Device::create_command_encoder);
/// a frame borrow for encoders from
/// `SurfaceFrame::create_encoder`). Only a frame-borrowed encoder
/// can record surface-image work, and its command buffer must be
/// submitted before the frame presents: presenting moves the
/// frame while the borrow is live. This replaces lease expiry
/// checks with the borrow checker.
#[must_use = "recorded work is lost if the encoder is dropped without finish"]
pub struct FrameCommandEncoder<'d, 'f> {
    runtime: Runtime,
    commands: Vec<GraphCommand>,
    keepalive: Vec<Keepalive>,
    stamps: Vec<StampGuard>,
    /// Stamp identities already in `stamps`, for O(1) dedup when a
    /// recording references many pooled resources.
    stamp_seen: std::collections::HashSet<usize>,
    error: Option<NgpuError>,
    mip_pipeline: Arc<OnceLock<ComputePipeline<'d, AnySignature>>>,
    /// Declared uses consumed by the next dispatch/trace.
    declared_uses: Vec<DeclaredUse>,
    /// `Validation::DECLARE` at creation; gates all bound-resource tracking.
    validate_declares: bool,
    /// Resources of the latest non-empty `set_bindings`, for declare-miss
    /// validation. Empty unless `validate_declares`.
    bound_resources: Vec<BarrierResource>,
    pub(super) _brand: Brand<'d>,
    pub(super) _frame: std::marker::PhantomData<&'f ()>,
}

/// Ordinary command encoder: no frame borrow, cannot record
/// surface-image work.
pub type CommandEncoder<'d> = FrameCommandEncoder<'d, 'static>;

/// First bound resource absent from `declared`, if any. No declarations at
/// all is explicit-barrier style, not a miss.
fn declare_miss(bound: &[BarrierResource], declared: &[DeclaredUse]) -> Option<BarrierResource> {
    if declared.is_empty() {
        return None;
    }
    bound
        .iter()
        .find(|resource| !declared.iter().any(|use_| use_.resource == **resource))
        .copied()
}

fn declare_miss_message(resource: BarrierResource, operation: &str) -> String {
    let (kind, handle) = match resource {
        BarrierResource::Buffer(handle) => ("buffer", handle.raw()),
        BarrierResource::Texture(handle) => ("texture", handle.raw()),
        BarrierResource::DepthAttachment(handle) => ("depth attachment", handle.raw()),
    };
    format!(
        "bound {kind} {handle} was not declared via declare_uses for this {operation}; \
         barriers are derived only for declared resources"
    )
}

/// Recording-vector sizes of a [`CommandEncoder`]: lengths when read as
/// usage, capacities when read as reservation. The encoder pool records
/// peak usage at `finish` and reserves it on the next acquire, so a
/// steady-state frame records without reallocating these vectors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct EncoderCapacity {
    pub(super) commands: usize,
    pub(super) keepalive: usize,
    pub(super) stamps: usize,
    pub(super) declared_uses: usize,
    pub(super) bound_resources: usize,
}

impl EncoderCapacity {
    /// Element-wise maximum: the reservation covering both recordings.
    pub(super) fn peak(self, other: Self) -> Self {
        Self {
            commands: self.commands.max(other.commands),
            keepalive: self.keepalive.max(other.keepalive),
            stamps: self.stamps.max(other.stamps),
            declared_uses: self.declared_uses.max(other.declared_uses),
            bound_resources: self.bound_resources.max(other.bound_resources),
        }
    }

    /// Clamp every field to `max_entries` (the pool's retained budget).
    pub(super) fn capped(self, max_entries: usize) -> Self {
        Self {
            commands: self.commands.min(max_entries),
            keepalive: self.keepalive.min(max_entries),
            stamps: self.stamps.min(max_entries),
            declared_uses: self.declared_uses.min(max_entries),
            bound_resources: self.bound_resources.min(max_entries),
        }
    }
}

/// Recorded commands ready to submit. `'f` is the surface-frame
/// borrow of the recording encoder; a frame-borrowed buffer must
/// be submitted before that frame can present.
#[must_use = "recorded work never runs unless the buffer is submitted"]
pub struct FrameCommandBuffer<'d, 'f> {
    pub(super) _brand: Brand<'d>,
    pub(super) _frame: std::marker::PhantomData<&'f ()>,
    pub(super) commands: Vec<GraphCommand>,
    pub(super) stamps: Vec<StampGuard>,
    /// Retained by `Queue::submit` until derivation and submission finish,
    /// so a dropped resource is not destroy-requested (tracker-forgotten)
    /// before the referencing submission is derived.
    pub(super) keepalive: Vec<Keepalive>,
}

/// Ordinary command buffer: no frame borrow.
pub type CommandBuffer<'d> = FrameCommandBuffer<'d, 'static>;
