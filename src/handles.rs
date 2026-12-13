//! Opaque backend resource handles.

/// Opaque handle for a GPU texture object.
pub type TextureHandle = u64;

/// Opaque handle for a GPU sampler object.
pub type SamplerHandle = u64;

/// Opaque handle for a ray-tracing acceleration structure (BLAS or TLAS).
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
