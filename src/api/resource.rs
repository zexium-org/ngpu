//! Reference-counted GPU resources; backend resource destroyed at last reference.

mod buffer;
mod common;
mod kind;
mod sampler;
#[cfg(test)]
mod tests;
mod texture;

pub use buffer::{Buffer, BufferDesc, BufferInitDesc};
pub use common::{BindlessId, backend_of};
pub(super) use common::{TextureLease, check_same_runtime};
pub use kind::{
    AccelCategory, AccessMarker, AnyAccess, AnyBufferKind, AnyCategory, AnyTextureKind,
    BroadcastCategory, BroadcastKind, BufferKindMarker, CategoryMarker, DirectInterpolatedKind,
    DirectKind, InterpolatedKind, ReadAccess, ReadWriteAccess, SamplerCategory, ScatteredCategory,
    ScatteredKind, StorageImageCategory, TextureCategory, TextureKindMarker, WriteAccess,
};
pub use sampler::{Sampler, ShaderDesc};
pub(super) use sampler::{SamplerKey, WeakSampler};
pub use texture::{Texture, TextureDataLayout, TextureDesc};
