//! The sole public ngpu API: a thin, explicit, `wgpu`-style layer.
//!
//! Recording preserves order with no DAG analysis or barrier inference.
//! [`BindlessId`]s bind via `set_bindings`, which validates kind;
//! device identity and surface-frame lifetime are proven by the
//! brand and borrow, never checked at runtime. No raw slot
//! escape exists: push constants take a [`BindlessId`] itself as
//! a typed [`crate::types::PushWord`].
//!
//! Canonical paths: every public type has exactly one path, this
//! module, unless it lives in a specialized submodule below
//! (`readback`, `video`, `shader_cache`, `shaders`, `builtins`,
//! `instrumentation`, `tracy`). In particular the capability tokens
//! and the Slang GPU-layout/reflection types are `api::...` only:
//! the `brand` and `slang` modules are crate-internal and are not
//! re-exported, so no `api::brand::...` or `api::slang::...` alias
//! exists.
//!
//! Module placement rule: `api` is the sole public facade.
//! Implementation modules under `src/` (`accel`, `backend`,
//! `compute`, `pipeline`, `rt_pipeline`, `runtime`, `shader`,
//! `slang`, `types`, ...) are crate-private; their public types
//! are re-exported flat at `api::...`, never through a submodule
//! path that mirrors the implementation tree. The only public
//! submodules are the specialized ones named above, whose names
//! are part of the API's vocabulary rather than its file layout,
//! plus `builtins` (raw shader sources, re-exported from
//! `shader`). A new public type goes flat here unless it belongs
//! to one of those vocabularies; a new implementation module
//! never becomes a public path.

/// Branding and capability tokens; the tokens' canonical public
/// path is this module's re-export below, not `api::brand::...`.
pub(crate) mod brand;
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
/// Slang compiler internals; only the GPU-layout/reflection types
/// re-exported below are public, at `api::...`.
#[path = "../slang/mod.rs"]
pub(crate) mod slang;
/// Tracy profiler integration.
#[path = "../tracy.rs"]
pub mod tracy;
/// Planar video-frame upload and external-image import.
#[path = "../video.rs"]
pub mod video;

pub use crate::accel::{
    AccelInstance, AccelKind, AccelRecorded, AnyAccelerationStructure, Blas, BlasDesc,
    InstanceCustomIndex, Tlas, TlasDesc, Unbuilt,
};
pub use crate::buffer::StructuredBufferElement;
pub use crate::context::ContextGpuTiming;
pub use crate::error::{BackendErrorSource, NgpuError, SlotCategory, SlotExhausted, SurfaceError};
pub use crate::rt_pipeline::RayTracingPipelineDesc;
pub use crate::runtime::{
    Adapter, AdapterInfo, AdapterRequestDesc, AdapterSelection, BufferHeapStats,
    ComputePartitionSplit, DEFAULT_BINDLESS_CAPACITY, Instance, PowerPreference, Runtime,
    RuntimeCapabilities, RuntimeDesc, RuntimeFeatures, TextureHeapStats, VideoMemoryInfo,
};
pub use crate::shader::{
    AmplificationStage, ClosestHitStage, ComputeStage, FragmentStage, MeshStage, MissStage,
    RayGenStage, ShaderDesc, ShaderModule, ShaderStage, Unstaged, VertexStage, builtins,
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
pub use crate::types::{
    AddressMode, Anisotropy, BackendType, Blend, BlendComponent, BlendFactor, BlendOp, BlendState,
    BroadcastPlacement, BufferFlags, BufferKind, BufferKindDesc, BufferResizeCost, BufferUsage,
    Color, ColorPassOps, ColorTargetState, ColorWrites, CompareFunction, DEPTH_ROW_ALIGNMENT,
    DepthFormat, DepthStencilState, DepthWrite, DeviceType, DispatchShape, DmaBufPlane, DrawRange,
    Extent2D, ExternalFence, ExternalFenceHandle, ExternalHandle, ExternalPlane,
    ExternalTextureDesc, FilterMode, IndexFormat, LoadOp, LodRange, MAX_COLOR_TARGETS,
    MAX_PUSH_WORDS, MemoryPlacement, MipLevels, NativeHandle, OptimizationLevel, PrimitiveTopology,
    PushWord, PushWords, RenderFormat, RenderTargetSpec, ResourceAccess, ResourceCategory,
    ResourceHandle, SampleCount, SampleCounts, SampleSupport, SampledFormat, SamplerDesc,
    ScissorRect, StorageFormat, StoreOp, TextureFlags, TextureFormat, TextureKind, TextureKindDesc,
    Vertex2D, Vertex2DUv, VertexAttribute, VertexBufferLayout, VertexFormat, WorkgroupCount,
    WorkgroupCountTooLarge, depth_row_bytes, nonzero_u32, nonzero_u64, stride_of,
};
#[cfg(feature = "graphics")]
pub use crate::types::{
    PresentMode, SurfaceAlphaMode, SurfaceCapabilities, SurfaceDesc, SurfaceFormatPreference,
};
pub use crate::validation_env::Validation;

pub use brand::{
    AccelCap, AmplificationCap, ExternalTextureCap, MeshShadersCap, RayQueryCap, RayQueryProof,
    RayTracingPipelinesCap,
};
pub use capacity::{
    BufferPool, BufferPoolStats, CapacityBuffer, CapacityBufferDesc, GrowthPolicy, PooledBuffer,
};
pub use device::{CommandEncoderDesc, Device, SlotPolicy, UploadBatch, UploadBatchDesc};
pub(crate) use encoder::Keepalive;
pub use encoder::{
    BlasGeometry, BoundDraw, BoundSignature, BufferUse, CommandBuffer, CommandEncoder, ComputePass,
    ComputePassDesc, FrameCommandBuffer, FrameCommandEncoder, FrameComputePass,
    FrameRayTracingPass, Mesh, NoPipeline, Raster, RayTracingPass, RayTracingPassDesc,
    ResourceBarrier, ResourceUse, TextureCopyRegion, TextureUse,
};
#[cfg(feature = "graphics")]
pub use encoder::{ColorAttachment, FrameRenderPass, RenderPass, RenderPassDesc};
pub use encoder_pool::{
    BindingSet, EncoderPool, EncoderPoolBudget, EncoderPoolStats, PooledEncoder,
};
pub use frame::{ArenaUsage, FrameArena, FrameArenaDesc, FrameScope, FrameSlice};
#[cfg(feature = "graphics")]
pub use pipeline::{
    AmplificationOption, AnyRenderPipeline, AnyRenderTarget, AttachmentDesc, MeshPipeline,
    MeshPipelineDesc, NoAmplification, PassProof, ProvenScissor, RenderPipeline,
    RenderPipelineDesc, RenderTarget, RenderTargetDesc, WithAmplification,
};
pub use pipeline::{ComputePipeline, ComputePipelineDesc, RayTracingPipeline};
pub use pipeline_cache::{PipelineCache, PipelineCacheStats};
pub use pool::{PooledTexture, TexturePool, TexturePoolFit, TexturePoolStats};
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
    StorageImageCategory, Texture, TextureCategory, TextureDataLayout, TextureDesc,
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
