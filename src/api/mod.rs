//! The sole public ngpu API: a thin, explicit, `wgpu`-style layer.
//!
//! Recording preserves order with no DAG analysis or barrier inference.
//! [`BindlessId`]s bind via `set_bindings`, which validates kind;
//! device identity and surface-frame lifetime are proven by the
//! brand and borrow, never checked at runtime. No raw slot
//! escape exists: push constants take a [`BindlessId`] itself as
//! a typed [`crate::types::PushWord`].

pub mod brand;
mod capacity;
mod device;
mod encoder;
mod encoder_pool;
mod frame;
mod pipeline;
mod pipeline_cache;
mod pool;
mod queue;
mod range;
mod resource;
mod signature;
#[cfg(feature = "graphics")]
mod surface;

/// Structured instrumentation macros and logger installation.
#[path = "../instrumentation/mod.rs"]
pub mod instrumentation;
/// Texture readback ring.
#[path = "../readback.rs"]
pub mod readback;
/// Shader bytecode disk cache.
#[path = "../shader_cache.rs"]
pub mod shader_cache;
/// Built-in Slang shader sources.
#[path = "../shaders.rs"]
pub mod shaders;
/// Slang compiler, reflection, and GPU-layout types.
#[path = "../slang/mod.rs"]
pub mod slang;
/// Tracy profiler integration.
#[path = "../tracy.rs"]
pub mod tracy;
/// Planar video-frame upload and external-image import.
#[path = "../video.rs"]
pub mod video;

pub use crate::accel::{
    AccelInstance, AccelKind, AccelerationStructure, Blas, InstanceCustomIndex, Recorded, Tlas,
    TypedAccelInstance, Unbuilt,
};
pub use crate::buffer::StructuredBufferElement;
pub use crate::context::ContextGpuTiming;
pub use crate::error::{BackendErrorSource, NgpuError, SlotCategory, SlotExhausted, SurfaceError};
pub use crate::rt_pipeline::RayTracingPipelineDesc;
pub use crate::runtime::{
    Adapter, AdapterInfo, AdapterSelection, BufferHeapStats, ComputePartitionSplit,
    DEFAULT_BINDLESS_CAPACITY, Instance, PowerPreference, RequestAdapterOptions, Runtime,
    RuntimeCapabilities, RuntimeDescriptor, RuntimeFeatures, TextureHeapStats, VideoMemoryInfo,
};
pub use crate::shader::{
    AmplificationStage, ClosestHitStage, ComputeStage, FragmentStage, MeshStage, MissStage,
    RayGenStage, ShaderModule, ShaderStage, Unstaged, VertexStage, builtins,
};
pub use crate::shader_library::ShaderLibrary;
pub use crate::shader_timing::{dump_totals, reset_totals};
pub use crate::signal::{
    OversubscribedReason, Signal, SignalQueue, drain_all_signals, push_sync_signal,
};
pub use crate::slang::{
    GpuField, GpuFieldKind, GpuFieldType, GpuType, GraphicsPipelineInterface, InterpolationMode,
    LayoutCheck, PackedGpuField, PackedGpuLayout, PipelineResource, PipelineResourceContract,
    StageInterface, StageIoField, StructFieldLayout, StructLayout,
};
pub use crate::texture::TextureCopyFootprint;
pub use crate::types::*;
pub use crate::validation_env::Validation;

pub use brand::{
    AccelCap, AmplificationCap, ExternalTextureCap, MeshShadersCap, RayQueryCap,
    RayTracingPipelinesCap,
};
pub use capacity::{
    BufferPool, BufferPoolStats, CapacityBuffer, CapacityBufferDesc, GrowthPolicy, PooledBuffer,
};
pub use device::{Device, UploadBatch};
pub(crate) use encoder::Keepalive;
pub use encoder::{
    AccelBuild, BlasGeometry, Bound, BoundPipeline, BufferUse, CommandBuffer, CommandEncoder,
    ComputePass, FrameCommandBuffer, FrameCommandEncoder, FrameComputePass, FrameRayTracingPass,
    Mesh, NoPipeline, Raster, RayTracingPass, ResourceBarrier, ResourceUse, TextureCopyRegion,
    TextureUse,
};
#[cfg(feature = "graphics")]
pub use encoder::{ColorAttachment, FrameRenderPass, RenderPass, RenderPassDesc};
pub use encoder_pool::{
    BindingSet, EncoderPool, EncoderPoolBudget, EncoderPoolStats, PooledEncoder,
};
pub use frame::{ArenaUsage, FrameArena, FrameArenaDesc, FrameScope, FrameSlice};
#[cfg(feature = "graphics")]
pub use pipeline::{
    AttachmentSpec, MeshPipeline, MeshPipelineDesc, PassProof, ProvenScissor, RenderPipeline,
    RenderPipelineDesc, RenderPipelineDescN, RenderPipelineN, RenderTarget, RenderTargetDesc,
    RenderTargetDescN, RenderTargetN,
};
pub use pipeline::{ComputePipeline, ComputePipelineDesc, RayTracingPipeline};
pub use pipeline_cache::{PipelineCache, PipelineCacheStats};
pub use pool::{PooledTexture, TexturePool, TexturePoolStats};
pub use queue::{
    InFlightBudget, Maintain, Queue, RetainedBudget, RetainedPressure, SubmissionIndex,
    TrySubmitError,
};
pub use range::{AlignedOffset, BufferSlice, MipLevel, TextureRegion};
pub(crate) use resource::backend_of;
pub use resource::{
    AccelCategory, AccessMarker, AnyAccess, AnyBufferKind, AnyCategory, AnyTextureKind, BindlessId,
    BroadcastCategory, BroadcastKind, Buffer, BufferDesc, BufferInitDesc, BufferKindMarker,
    CategoryMarker, DirectInterpolatedKind, DirectKind, FrameBindlessId, InterpolatedKind,
    ReadAccess, ReadWriteAccess, Sampler, SamplerCategory, ScatteredCategory, ScatteredKind,
    ShaderDesc, StorageImageCategory, Texture, TextureCategory, TextureDataLayout, TextureDesc,
    TextureKindMarker, WriteAccess,
};
pub use signature::{AnySignature, PipelineSignature};
#[cfg(feature = "graphics")]
pub use surface::{Surface, SurfaceFrame, SurfaceTexture};

#[cfg(feature = "graphics")]
pub use raw_window_handle;

#[cfg(all(feature = "dx12", target_os = "windows"))]
pub use crate::backend::dx12::WARP_ADAPTER_ID;

/// Whether the DX12 backend is running with the D3D12 debug layer enabled.
#[cfg(all(feature = "dx12", target_os = "windows"))]
#[must_use]
pub fn dx12_debug_mode() -> bool {
    crate::backend::dx12::is_debug_mode()
}

/// Whether the DX12 backend is running with the D3D12 debug layer enabled.
#[cfg(not(all(feature = "dx12", target_os = "windows")))]
#[must_use]
pub const fn dx12_debug_mode() -> bool {
    false
}

/// Public API result type.
pub type Result<T> = std::result::Result<T, NgpuError>;
