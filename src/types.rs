//! Common types used throughout Ngpu.
//!
//! Placement rule: one submodule per subject, named for the
//! subject, never for the file a type happened to be added in —
//! `adapter` (backend/device identity), `external` (imported
//! images and fences), `pipeline_state` (blend/depth/sampler
//! state), `render` (formats, extents, pass ops), `resource`
//! (buffer/texture kinds, usage, push words), `shader`
//! (compilation options), `surface` (swapchain), `vertex`
//! (vertex layouts and topology). A type that fits none of these
//! gets a new subject module; it does not go into the nearest
//! file. Everything is re-exported flat here, and the public
//! path is `api::...` (see `api` module docs).

mod adapter;
mod external;
mod pipeline_state;
mod render;
mod resource;
mod shader;
#[cfg(feature = "graphics")]
mod surface;
#[cfg(test)]
mod tests;
mod vertex;

pub use adapter::{BackendType, DeviceType};
pub use external::{
    DmaBufPlane, ExternalFence, ExternalFenceHandle, ExternalHandle, ExternalPlane,
    ExternalTextureDesc, NativeHandle,
};
pub use pipeline_state::{
    AddressMode, Anisotropy, Blend, BlendComponent, BlendFactor, BlendOp, BlendState,
    ColorTargetState, ColorWrites, CompareFunction, DepthFormat, DepthStencilState, DepthWrite,
    FilterMode, LodRange, SamplerDesc, TextureFlags,
};
pub use render::{
    Color, ColorPassOps, DEPTH_ROW_ALIGNMENT, DrawRange, Extent2D, LoadOp, MAX_COLOR_TARGETS,
    MipLevels, RenderFormat, RenderTargetSpec, SampleCount, SampleCounts, SampleSupport,
    SampledFormat, ScissorRect, StorageFormat, StoreOp, TextureFormat, depth_row_bytes,
};
#[cfg(all(feature = "dx12", target_os = "windows"))]
pub use resource::BindlessSlotKind;
pub use resource::push_sealed;
pub use resource::{
    BroadcastPlacement, BufferFlags, BufferKind, BufferKindDesc, BufferResizeCost, BufferUsage,
    DispatchShape, MAX_PUSH_WORDS, MemoryPlacement, PushWord, PushWords, ResourceAccess,
    ResourceCategory, ResourceHandle, TextureKind, TextureKindDesc, WorkgroupCount,
    WorkgroupCountTooLarge, nonzero_u32, nonzero_u64, stride_of,
};
pub use shader::OptimizationLevel;
#[cfg(feature = "graphics")]
pub use surface::{
    PresentMode, SurfaceAlphaMode, SurfaceCapabilities, SurfaceDesc, SurfaceFormatPreference,
};
pub use vertex::{
    IndexFormat, PrimitiveTopology, Vertex2D, Vertex2DUv, VertexAttribute, VertexBufferLayout,
    VertexFormat,
};
