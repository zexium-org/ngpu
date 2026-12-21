//! The sole public ngpu API.
//!
//! This is a thin, explicit, `wgpu`-style layer over the crate-private
//! backends. Recording preserves order; it performs no DAG analysis, hashing,
//! or barrier inference. Resources are bound by [`BindlessId`] values through
//! `set_bindings`, which validates the id's kind, device, and (for surface
//! textures) lease generation; [`BindlessId::get`] is the explicit raw
//! escape for push-constant user words.
//!
//! Entry points and canonical value types live directly in this module.
//! Specialized functionality is grouped under [`readback`], [`video`],
//! [`slang`], [`shader_cache`], [`instrumentation`], and [`tracy`].

mod device;
mod encoder;
mod frame;
mod pipeline;
mod pool;
mod queue;
mod resource;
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

pub use crate::accel::{AccelInstance, AccelKind, AccelerationStructure};
pub use crate::buffer::StructuredBufferElement;
pub use crate::context::ContextGpuTiming;
pub use crate::error::{BackendErrorSource, NgpuError, SurfaceError};
pub use crate::rt_pipeline::{MAX_RAY_PAYLOAD_BYTES, RayTracingPipelineDesc};
pub use crate::runtime::{
    Adapter, AdapterInfo, BufferHeapStats, ComputePartitionSplit, Instance, PowerPreference,
    RequestAdapterOptions, Runtime, RuntimeCapabilities, RuntimeDescriptor, RuntimeFeatures,
    TextureHeapStats, VideoMemoryInfo,
};
pub use crate::shader::{ShaderModule, builtins};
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

pub use device::Device;
pub use encoder::{
    AccelBuild, Access, CommandBuffer, CommandEncoder, ComputePass, RayTracingPass,
    ResourceBarrier, ResourceUse, Stage, TextureCopyRegion, Usage,
};
#[cfg(feature = "graphics")]
pub use encoder::{ColorAttachment, RenderPass, RenderPassDesc};
pub use frame::{ArenaUsage, FrameArena, FrameArenaDesc, FrameScope, FrameSlice};
pub use pipeline::{ComputePipeline, ComputePipelineDesc, RayTracingPipeline};
#[cfg(feature = "graphics")]
pub use pipeline::{
    MeshPipeline, MeshPipelineDesc, RenderPipeline, RenderPipelineDesc, RenderTarget,
    RenderTargetDesc,
};
pub use pool::{PooledTexture, TexturePool, TexturePoolStats};
pub use queue::{Maintain, Queue, SubmissionIndex};
pub(crate) use resource::backend_of;
pub use resource::{
    BindlessId, Buffer, BufferDesc, BufferInitDesc, Sampler, ShaderDesc, Texture,
    TextureDataLayout, TextureDesc,
};
#[cfg(feature = "graphics")]
pub use surface::{Surface, SurfaceFrame};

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
