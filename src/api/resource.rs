//! Reference-counted GPU resources; backend resource destroyed at last reference.

mod buffer;
mod common;
mod sampler;
#[cfg(test)]
mod tests;
mod texture;

pub use buffer::{Buffer, BufferDesc, BufferInitDesc};
pub use common::{BindlessId, backend_of};
pub(super) use common::{TextureLease, check_same_runtime};
pub use sampler::{Sampler, ShaderDesc};
pub use texture::{Texture, TextureDataLayout, TextureDesc};
