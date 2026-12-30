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
    AddressMode, BlendComponent, BlendFactor, BlendOp, BlendState, ColorTargetState, ColorWrites,
    CompareFunction, DepthFormat, DepthStencilState, FilterMode, SamplerDesc, TextureFlags,
};
pub use render::{
    Color, ColorPassOps, DEPTH_ROW_ALIGNMENT, LoadOp, MAX_COLOR_TARGETS, RenderTargetSpec,
    SampleCount, SampleCounts, SampleSupport, StoreOp, TextureFormat, depth_row_bytes,
};
#[cfg(all(feature = "dx12", target_os = "windows"))]
pub use resource::BindlessSlotKind;
pub use resource::{
    BufferFlags, BufferKind, BufferResizeCost, DispatchShape, ResourceAccess, ResourceCategory,
    ResourceHandle, TextureKind,
};
#[cfg(feature = "graphics")]
pub use surface::{
    PresentMode, SurfaceAlphaMode, SurfaceCapabilities, SurfaceConfig, SurfaceFormatPreference,
};
pub use vertex::{
    BackendType, DeviceType, IndexFormat, OptimizationLevel, PrimitiveTopology, Vertex2D,
    Vertex2DUv, VertexAttribute, VertexBufferLayout, VertexFormat,
};
