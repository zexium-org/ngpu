//! Common types used throughout Ngpu.

mod external;
mod pipeline_state;
mod render;
mod resource;
#[cfg(feature = "graphics")]
mod surface;
#[cfg(test)]
mod tests;
mod vertex;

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
#[cfg(feature = "graphics")]
pub use surface::{
    PresentMode, SurfaceAlphaMode, SurfaceCapabilities, SurfaceConfig, SurfaceFormatPreference,
};
pub use vertex::{
    BackendType, DeviceType, IndexFormat, OptimizationLevel, PrimitiveTopology, Vertex2D,
    Vertex2DUv, VertexAttribute, VertexBufferLayout, VertexFormat,
};
