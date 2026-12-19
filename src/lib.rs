//! # Ngpu
//!
//! A GPU library targeting Vulkan 1.4+, DX12, and Metal.
//!
//! ## Quick Start
//!
//! ```rust,no_run
//! use ngpu::{Instance, DeviceType};
//!
//! let instance = Instance::new().unwrap();
//! let adapter = instance.request_adapter(&Default::default()).unwrap();
//! let runtime = adapter.request_runtime(&Default::default()).unwrap();
//! ```

extern crate self as ngpu;

pub mod accel;
pub mod api;
pub(crate) mod backend;
pub(crate) mod barrier;
pub mod buffer;
pub mod compute;
pub mod context;
pub mod error;
pub(crate) mod frame_table;
pub(crate) mod handles;
pub(crate) mod observer;
#[cfg(feature = "graphics")]
pub mod pipeline;
pub mod readback;
#[cfg(feature = "graphics")]
pub(crate) mod render_target;
pub mod runtime;
pub mod shader;
pub mod shader_library;
pub mod shaders;
pub mod texture;
pub mod types;

mod checked;
mod handle_map;
pub mod shader_cache;
pub(crate) mod shader_timing;
pub mod slang;
mod sync;
pub mod validation_env;
pub mod video;

pub(crate) mod gpu_profiler;
pub(crate) mod instrumentation;
pub mod tracy;

#[cfg(feature = "tracy")]
#[doc(hidden)]
pub use tracy_client as _tracy_client;
pub mod rt_pipeline;
pub mod signal;
pub(crate) mod timeline;
pub use context::ContextGpuTiming;
pub use error::{BackendErrorSource, NgpuError, Result, SurfaceError};
pub use shader_timing::{dump_totals, reset_totals};

pub use accel::{AccelInstance, AccelKind, AccelerationStructure};
pub use buffer::StructuredBufferElement;
pub use compute::ComputePipeline;
pub use context::Context;
pub use runtime::{
    Adapter, AdapterInfo, BufferHeapStats, ComputePartitionSplit, Instance, PowerPreference,
    RequestAdapterOptions, Runtime, RuntimeCapabilities, RuntimeDescriptor, RuntimeFeatures,
    TextureHeapStats, VideoMemoryInfo,
};

#[doc(hidden)]
pub mod __private {
    pub use bytemuck::{Pod, Zeroable};
}
#[cfg(feature = "graphics")]
pub use pipeline::{
    MeshPipeline, MeshPipelineBuilder, MeshPipelineDesc, RenderPipeline, RenderPipelineBuilder,
    RenderPipelineDesc,
};
pub use rt_pipeline::{MAX_RAY_PAYLOAD_BYTES, RayTracingPipeline, RayTracingPipelineDesc};
pub use shader::{ShaderModule, builtins};
pub use shader_library::ShaderLibrary;
pub use signal::{OversubscribedReason, Signal};
pub use slang::{
    GpuField, GpuFieldKind, GpuFieldType, GpuType, GraphicsPipelineInterface, InterpolationMode,
    LayoutCheck, PackedGpuField, PackedGpuLayout, PipelineResource, PipelineResourceContract,
    StageInterface, StageIoField, StructFieldLayout, StructLayout,
};
pub use texture::TextureCopyFootprint;
pub use validation_env::Validation;

pub use handles::{SamplerHandle, TextureHandle};
pub use types::*;
#[cfg(feature = "graphics")]
pub use types::{PresentMode, SampleCount, SampleCounts, SurfaceConfig};

#[cfg(feature = "graphics")]
pub use raw_window_handle;

#[cfg(all(feature = "dx12", target_os = "windows"))]
pub use backend::dx12::WARP_ADAPTER_ID;

/// Whether the DX12 backend is running with the D3D12 debug layer enabled.
#[cfg(all(feature = "dx12", target_os = "windows"))]
#[must_use]
pub fn dx12_debug_mode() -> bool {
    backend::dx12::is_debug_mode()
}

/// Whether the DX12 backend is running with the D3D12 debug layer enabled.
#[cfg(not(all(feature = "dx12", target_os = "windows")))]
#[must_use]
pub const fn dx12_debug_mode() -> bool {
    false
}

/// Mock-backed runtime for unit tests.
#[cfg(test)]
pub(crate) mod test_support {
    use crate::Runtime;
    use crate::backend::mock::MockBackend;
    use std::sync::Arc;

    pub fn mock_runtime() -> Arc<Runtime> {
        Arc::new(Runtime::from_backend(Box::new(MockBackend::new())).expect("mock device"))
    }
}
