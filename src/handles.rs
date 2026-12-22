//! Opaque backend resource handles.

pub type TextureHandle = u64;

pub type SamplerHandle = u64;

/// Opaque BLAS/TLAS handle.
pub type AccelerationStructureHandle = u64;

pub type DeviceHandle = u64;
pub type ContextHandle = u64;
pub type BufferHandle = u64;
pub type ShaderHandle = u64;
pub type PipelineHandle = u64;
pub type ComputePipelineHandle = u64;
pub type RayTracingPipelineHandle = u64;
pub type RenderTargetHandle = u64;
#[cfg(feature = "graphics")]
pub type SurfaceHandle = u64;
#[cfg(feature = "graphics")]
pub type SwapchainImageHandle = u64;
