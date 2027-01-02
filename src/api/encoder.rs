//! Order-preserving command recording; no analysis, hashing, or barrier
//! inference. The first invalid recording is kept and returned by
//! [`CommandEncoder::finish`].

use super::brand::Brand;
use super::pipeline::ComputePipeline;
use super::resource::{Buffer, Texture, TextureLease};
use crate::backend::{BarrierResource, DeclaredUse, GraphCommand};
pub use crate::barrier::{Access, Stage, Usage};
pub use crate::barrier::{BufferUse, TextureUse};
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::use_stamp::StampGuard;
use std::any::Any;
use std::sync::{Arc, OnceLock};

mod accel;
mod barrier;
mod command;
mod copy;
mod passes;
#[cfg(feature = "graphics")]
mod render_pass;
#[cfg(test)]
mod tests;

pub use accel::{AccelBuild, BlasGeometry};
pub use passes::{Bound, BoundPipeline, ComputePass, Mesh, NoPipeline, Raster, RayTracingPass};
#[cfg(feature = "graphics")]
pub use render_pass::{ColorAttachment, RenderPass, RenderPassDesc};

/// Keeps resources referenced by recorded commands alive until submission.
pub(super) type Keepalive = Arc<dyn Any + Send + Sync>;

/// Explicit resource barrier.
pub enum ResourceBarrier<'a, 'd> {
    Buffer {
        buffer: &'a Buffer<'d>,
        /// Use before the barrier.
        before: BufferUse,
        /// Use after the barrier.
        after: BufferUse,
    },
    Texture {
        texture: &'a Texture<'d>,
        /// Use before the barrier.
        before: TextureUse,
        /// Use after the barrier.
        after: TextureUse,
    },
    /// Surface image barrier; the lease is held into the recording
    /// and revalidated at submit (the frame may present first).
    #[cfg(feature = "graphics")]
    SurfaceTexture {
        texture: &'a super::SurfaceTexture<'a, 'd>,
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
pub enum ResourceUse<'a, 'd> {
    Buffer {
        buffer: &'a Buffer<'d>,
        /// Declared direction and kind; stage comes from the pass.
        usage: BufferUse,
    },
    Texture {
        texture: &'a Texture<'d>,
        /// Declared direction and kind; stage comes from the pass.
        usage: TextureUse,
    },
    /// Surface image use; lease held and revalidated as in
    /// [`ResourceBarrier::SurfaceTexture`].
    #[cfg(feature = "graphics")]
    SurfaceTexture {
        texture: &'a super::SurfaceTexture<'a, 'd>,
        /// Declared direction and kind; stage comes from the pass.
        usage: TextureUse,
    },
}

impl<'a, 'd> ResourceUse<'a, 'd> {
    #[must_use]
    pub const fn buffer(buffer: &'a Buffer<'d>, usage: BufferUse) -> Self {
        Self::Buffer { buffer, usage }
    }

    #[must_use]
    pub const fn texture(texture: &'a Texture<'d>, usage: TextureUse) -> Self {
        Self::Texture { texture, usage }
    }

    #[cfg(feature = "graphics")]
    #[must_use]
    pub const fn surface_texture(
        texture: &'a super::SurfaceTexture<'a, 'd>,
        usage: TextureUse,
    ) -> Self {
        Self::SurfaceTexture { texture, usage }
    }
}

/// Rectangle for texture-to-texture copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureCopyRegion {
    pub src_x: u32,
    pub src_y: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub width: u32,
    pub height: u32,
}

/// Command encoder; [`Self::finish`] yields a [`CommandBuffer`].
#[must_use = "recorded work is lost if the encoder is dropped without finish"]
pub struct CommandEncoder<'d> {
    runtime: Runtime,
    commands: Vec<GraphCommand>,
    keepalive: Vec<Keepalive>,
    leases: Vec<Arc<TextureLease>>,
    stamps: Vec<StampGuard>,
    /// Stamp identities already in `stamps`, for O(1) dedup when a
    /// recording references many pooled resources.
    stamp_seen: std::collections::HashSet<usize>,
    error: Option<NgpuError>,
    mip_pipeline: Arc<OnceLock<ComputePipeline<'d>>>,
    /// Declared uses consumed by the next dispatch/trace.
    declared_uses: Vec<DeclaredUse>,
    /// `Validation::DECLARE` at creation; gates all bound-resource tracking.
    validate_declares: bool,
    /// Resources of the latest non-empty `set_bindings`, for declare-miss
    /// validation. Empty unless `validate_declares`.
    bound_resources: Vec<BarrierResource>,
    pub(super) _brand: Brand<'d>,
}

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
    pub(super) leases: usize,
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
            leases: self.leases.max(other.leases),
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
            leases: self.leases.min(max_entries),
            stamps: self.stamps.min(max_entries),
            declared_uses: self.declared_uses.min(max_entries),
            bound_resources: self.bound_resources.min(max_entries),
        }
    }
}

/// Recorded commands ready to submit.
#[must_use = "recorded work never runs unless the buffer is submitted"]
pub struct CommandBuffer<'d> {
    pub(super) runtime: Runtime,
    pub(super) _brand: Brand<'d>,
    pub(super) commands: Vec<GraphCommand>,
    pub(super) leases: Vec<Arc<TextureLease>>,
    pub(super) stamps: Vec<StampGuard>,
    /// Retained by `Queue::submit` until derivation and submission finish,
    /// so a dropped resource is not destroy-requested (tracker-forgotten)
    /// before the referencing submission is derived.
    pub(super) keepalive: Vec<Keepalive>,
}
