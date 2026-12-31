//! DirectX 12 backend (Feature Level 12.0+, Slang to DXIL SM 6.6).
//!
//! `NGPU_DX12_TRACE=1` enables the debug layer plus barrier/dispatch stage
//! markers and info-queue drains (debug builds drain the info queue after
//! command-list close, execute, and fence waits even without it, printing
//! only actual debug-layer messages and device-removed reasons);
//! `NGPU_DX12_FORCE_WARP=1` forces the WARP software rasterizer (headless CI);
//! `NGPU_DX12_DISABLE_RESERVED_BUFFERS=1` uses committed resources instead of
//! reserved/tiled buffers. Contexts own COMPUTE queues; graphics and present run
//! on the device DIRECT queue.

mod api_log;
mod barriers;
mod buffer;
mod cast;
mod compute;
mod context;
mod diagnostic;
mod tiles;
pub use diagnostic::log_warp_module_path_once;
mod accel;
mod device;
use types::Dx12State;

use super::{
    AccelerationStructureHandle, BufferHandle, ComputePipelineHandle, ContextHandle, DeviceHandle,
    GpuBackendMut, GraphCommand, PipelineHandle, RayTracingPipelineHandle, RenderCommand,
    RenderTargetHandle, SamplerHandle, ShaderHandle, SubmitSync, SurfaceHandle,
    SwapchainImageHandle, TextureHandle,
};

mod env;
mod frame_table;
mod graphics_impl;
mod host_wait;
mod instance;
mod mut_helpers;
mod mut_trait;
mod pending_submit;
mod pipeline;
mod process_shared;
mod pso_cache;
mod render_commands;
mod render_target;
mod rt_pipeline;
mod sampler;
mod shader;
mod staging;
mod submit_session;
mod surface;
mod texture;
mod texture_heap;
mod timeline_impl;
mod types;
mod utils;
mod waiters;

pub use env::{
    WARP_ADAPTER_ID, env_disable_reserved_buffers, env_enable_dred, env_force_warp, is_debug_mode,
    shader_resource_layout, storage_uav_layout, texture_layout_for_command_list,
};
pub(super) use env::{
    device_diag_attempt, device_diag_created, device_diag_dropped, device_diag_failed,
    dx12_trace_enabled, env_allow_warp, gbv_enabled, install_debug_layer_exception_handler,
    rt_trace_enabled, teardown_diag,
};
pub(super) use instance::DEVICE_LIFETIME_LOCK;
pub use instance::{Dx12Backend, shared_backend};
