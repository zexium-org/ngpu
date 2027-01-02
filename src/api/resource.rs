//! Reference-counted GPU resources; backend resource destroyed at last reference.

#[path = "resource/buffer.rs"]
mod buffer;
#[path = "resource/common.rs"]
mod common;
#[path = "resource/kind.rs"]
mod kind;
#[path = "resource/sampler.rs"]
mod sampler;
#[cfg(test)]
#[path = "resource/tests.rs"]
mod tests;
#[path = "resource/texture.rs"]
mod texture;

pub use buffer::{Buffer, BufferDesc, BufferInitDesc};
pub use common::{BindlessId, FrameBindlessId, backend_of};
pub use kind::{
    AccelCategory, AccessMarker, AnyAccess, AnyBufferKind, AnyCategory, AnyTextureKind,
    BroadcastCategory, BroadcastKind, BufferKindMarker, CategoryMarker, DirectInterpolatedKind,
    DirectKind, InterpolatedKind, ReadAccess, ReadWriteAccess, SamplerCategory, ScatteredCategory,
    ScatteredKind, StorageImageCategory, TextureCategory, TextureKindMarker, WriteAccess,
};
pub use sampler::Sampler;
pub(super) use sampler::{SamplerKey, WeakSampler};
pub use texture::{Texture, TextureDataLayout, TextureDesc};
