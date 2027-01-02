//! The sole public ngpu API: a thin, explicit, `wgpu`-style layer.
//!
//! Recording preserves order with no DAG analysis or barrier inference.
//! [`resource::BindlessId`]s bind via `set_bindings`, which validates kind;
//! device identity and surface-frame lifetime are proven by the
//! brand and borrow, never checked at runtime. No raw slot
//! escape exists: push constants take a [`resource::BindlessId`] itself as
//! a typed [`encoder::PushWord`].
//!
//! Canonical paths: every public type has exactly one path, one
//! level below this module, grouped by purpose: [`device`],
//! [`resource`], [`encoder`], [`pipeline`], [`shader`], [`accel`],
//! [`surface`], [`pool`], [`reflection`], [`error`], [`signal`],
//! plus the specialized [`readback`], [`video`], [`shader_cache`],
//! [`shaders`], [`instrumentation`], and [`tracy`]. Nothing is
//! re-exported flat at `api::...`. In particular the capability
//! tokens live with the feature they unlock (`accel::RayQueryCap`,
//! `pipeline::MeshShadersCap`, `resource::ExternalTextureCap`, ...)
//! and the Slang GPU-layout/reflection types are `reflection::...`
//! only: the `brand` and `slang` modules are crate-internal and are
//! not re-exported, so no `api::brand::...` or `api::slang::...`
//! alias exists.
//!
//! Module placement rule: `api` is the sole public facade, and its
//! public submodules are the purpose groups above, never a mirror
//! of the implementation tree. Implementation modules under `src/`
//! (`accel`, `backend`, `compute`, `pipeline`, `rt_pipeline`,
//! `runtime`, `shader`, `slang`, `types`, ...) and the `*_impl`
//! modules below are crate-private; their public types are
//! re-exported once, into exactly one purpose group. A new public
//! type goes into the group matching its purpose; a new
//! implementation module never becomes a public path.

/// Branding and capability tokens; the tokens' canonical public
/// paths are the purpose-group re-exports below, not `api::brand::...`.
pub(crate) mod brand;
mod capacity;
#[path = "device.rs"]
mod device_impl;
#[path = "encoder.rs"]
mod encoder_impl;
mod encoder_pool;
mod frame;
mod pipeline_cache;
#[path = "pipeline.rs"]
mod pipeline_impl;
#[path = "pool.rs"]
mod pool_impl;
mod queue;
mod range;
#[path = "resource.rs"]
mod resource_impl;
mod signature;

pub(crate) use encoder_impl::Keepalive;
#[cfg(feature = "graphics")]
#[path = "surface.rs"]
mod surface_impl;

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
/// re-exported under [`reflection`] are public.
#[path = "../slang/mod.rs"]
pub(crate) mod slang;
/// Tracy profiler integration.
#[path = "../tracy.rs"]
pub mod tracy;
/// Planar video-frame upload and external-image import.
#[path = "../video.rs"]
pub mod video;

/// Device, queue, runtime and adapter selection, submission budgets, and capability-token acquisition points.
pub mod device {
    pub use super::device_impl::{Device, SlotPolicy, UploadBatch, UploadBatchDesc};
    pub use super::queue::{
        InFlightBudget, Maintain, Queue, RetainedBudget, RetainedPressure, SubmissionIndex,
        TrySubmitError,
    };
    pub use crate::context::ContextGpuTiming;
    pub use crate::runtime::{
        Adapter, AdapterInfo, AdapterRequestDesc, AdapterSelection, BufferHeapStats,
        ComputePartitionSplit, DEFAULT_BINDLESS_CAPACITY, Instance, PowerPreference, Runtime,
        RuntimeCapabilities, RuntimeDesc, RuntimeFeatures, TextureHeapStats, VideoMemoryInfo,
    };
    pub use crate::types::{BackendType, DeviceType};
    pub use crate::validation_env::Validation;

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
}

/// Buffers, textures, samplers, bindless ids, resource kinds and categories, formats, and range proofs.
pub mod resource {
    pub use super::brand::ExternalTextureCap;
    pub use super::range::{AlignedOffset, BufferSlice, MipLevel, TextureRegion};
    pub use super::resource_impl::{
        AccelCategory, AccessMarker, AnyAccess, AnyBufferKind, AnyCategory, AnyTextureKind,
        BindlessId, BroadcastCategory, BroadcastKind, Buffer, BufferDesc, BufferInitDesc,
        BufferKindMarker, CategoryMarker, DirectInterpolatedKind, DirectKind, FrameBindlessId,
        InterpolatedKind, ReadAccess, ReadWriteAccess, Sampler, SamplerCategory, ScatteredCategory,
        ScatteredKind, StorageImageCategory, Texture, TextureCategory, TextureDataLayout,
        TextureDesc, TextureKindMarker, WriteAccess,
    };
    pub use crate::buffer::StructuredBufferElement;
    pub use crate::texture::TextureCopyFootprint;
    pub use crate::types::{
        AddressMode, Anisotropy, BroadcastPlacement, BufferFlags, BufferKind, BufferKindDesc,
        BufferResizeCost, BufferUsage, CompareFunction, DEPTH_ROW_ALIGNMENT, DepthFormat,
        DmaBufPlane, Extent2D, ExternalFence, ExternalFenceHandle, ExternalHandle, ExternalPlane,
        ExternalTextureDesc, FilterMode, LodRange, MemoryPlacement, MipLevels, NativeHandle,
        RenderFormat, ResourceAccess, ResourceCategory, ResourceHandle, SampledFormat, SamplerDesc,
        StorageFormat, TextureFlags, TextureFormat, TextureKind, TextureKindDesc, depth_row_bytes,
        nonzero_u32, nonzero_u64, stride_of,
    };
}

/// Command recording: encoders, passes, barriers and declared uses, push constants, and binding sets.
pub mod encoder {
    pub use super::device_impl::CommandEncoderDesc;
    pub use super::encoder_impl::{
        BlasGeometry, BoundDraw, BoundSignature, BufferUse, CommandBuffer, CommandEncoder,
        ComputePass, ComputePassDesc, FrameCommandBuffer, FrameCommandEncoder, FrameComputePass,
        FrameRayTracingPass, Mesh, NoPipeline, Raster, RayTracingPass, RayTracingPassDesc,
        ResourceBarrier, ResourceUse, TextureCopyRegion, TextureUse,
    };
    #[cfg(feature = "graphics")]
    pub use super::encoder_impl::{ColorAttachment, FrameRenderPass, RenderPass, RenderPassDesc};
    pub use super::encoder_pool::BindingSet;
    pub use crate::types::{
        Color, ColorPassOps, DispatchShape, DrawRange, LoadOp, MAX_PUSH_WORDS, PushWord, PushWords,
        ScissorRect, StoreOp, WorkgroupCount, WorkgroupCountTooLarge,
    };
}

/// Compute, render, mesh, and ray-tracing pipelines, render targets, pipeline state, signatures, and the pipeline cache.
pub mod pipeline {
    pub use super::brand::{AmplificationCap, MeshShadersCap, RayTracingPipelinesCap};
    pub use super::pipeline_cache::{PipelineCache, PipelineCacheStats};
    #[cfg(feature = "graphics")]
    pub use super::pipeline_impl::{
        AmplificationOption, AnyRenderPipeline, AnyRenderTarget, AttachmentDesc, MeshPipeline,
        MeshPipelineDesc, NoAmplification, PassProof, ProvenScissor, RenderPipeline,
        RenderPipelineDesc, RenderTarget, RenderTargetDesc, WithAmplification,
    };
    pub use super::pipeline_impl::{ComputePipeline, ComputePipelineDesc, RayTracingPipeline};
    pub use super::signature::{AnySignature, PipelineSignature};
    pub use crate::rt_pipeline::RayTracingPipelineDesc;
    pub use crate::types::{
        Blend, BlendComponent, BlendFactor, BlendOp, BlendState, ColorTargetState, ColorWrites,
        DepthStencilState, DepthWrite, IndexFormat, MAX_COLOR_TARGETS, PrimitiveTopology,
        RenderTargetSpec, SampleCount, SampleCounts, SampleSupport, Vertex2D, Vertex2DUv,
        VertexAttribute, VertexBufferLayout, VertexFormat,
    };
}

/// Shader modules, descriptors, libraries, and stage markers.
pub mod shader {
    pub use crate::shader::{
        AmplificationStage, ClosestHitStage, ComputeStage, FragmentStage, MeshStage, MissStage,
        RayGenStage, ShaderDesc, ShaderModule, ShaderStage, Unstaged, VertexStage,
    };
    pub use crate::shader_library::ShaderLibrary;
    pub use crate::types::OptimizationLevel;
}

/// Acceleration structures and ray-query capability tokens.
pub mod accel {
    pub use super::brand::{AccelCap, RayQueryCap, RayQueryProof};
    pub use crate::accel::{
        AccelInstance, AccelKind, AccelRecorded, AnyAccelerationStructure, Blas, BlasDesc,
        InstanceCustomIndex, Tlas, TlasDesc, Unbuilt,
    };
}

#[cfg(feature = "graphics")]
/// Window surfaces, acquired frames, and presentation.
pub mod surface {
    #[cfg(feature = "graphics")]
    pub use super::surface_impl::{Surface, SurfaceFrame, SurfaceTexture};
    #[cfg(feature = "graphics")]
    pub use crate::types::{
        PresentMode, SurfaceAlphaMode, SurfaceCapabilities, SurfaceDesc, SurfaceFormatPreference,
    };

    pub use raw_window_handle;
}

/// Reusable capacity: buffer, texture, and encoder pools, capacity buffers, and the frame arena.
pub mod pool {
    pub use super::capacity::{
        BufferPool, BufferPoolStats, CapacityBuffer, CapacityBufferDesc, GrowthPolicy, PooledBuffer,
    };
    pub use super::encoder_pool::{
        EncoderPool, EncoderPoolBudget, EncoderPoolStats, PooledEncoder,
    };
    pub use super::frame::{ArenaUsage, FrameArena, FrameArenaDesc, FrameScope, FrameSlice};
    pub use super::pool_impl::{PooledTexture, TexturePool, TexturePoolFit, TexturePoolStats};
}

/// Slang GPU-layout and reflection types.
pub mod reflection {
    pub use crate::slang::{
        GpuField, GpuFieldKind, GpuFieldType, GpuType, GraphicsPipelineInterface,
        InterpolationMode, LayoutCheck, PackedGpuField, PackedGpuLayout, PipelineResource,
        PipelineResourceContract, StageInterface, StageIoField, StructFieldLayout, StructLayout,
    };
}

/// The public error type and result alias.
pub mod error {
    pub use crate::error::{
        BackendErrorSource, NgpuError, SlotCategory, SlotExhausted, SurfaceError,
    };
    /// Public API result type.
    pub type Result<T> = std::result::Result<T, NgpuError>;
}

/// Out-of-band signals from the submission machinery.
pub mod signal {
    pub use crate::signal::{
        OversubscribedReason, Signal, SignalQueue, drain_all_signals, push_sync_signal,
    };
}
