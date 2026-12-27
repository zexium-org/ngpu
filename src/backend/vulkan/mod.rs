//! Vulkan 1.4+ backend with dynamic rendering. Surface extensions are enabled
//! only when advertised; a headless loader still creates an instance, and
//! surface creation then errors.

#![allow(clippy::unnecessary_cast)]

mod accel;
mod api_log;
mod backend_impl;
mod buffer;
mod compute;
mod context;
mod debug_utils;
mod device;
mod external;
mod frame_table;
mod image_heap;
mod pending_submit;
mod pipeline;
mod present_split;
mod render_commands;
mod render_target;
mod rt_pipeline;
mod sampler;
mod shader;
mod sparse;
mod staging;
mod submit_session;
mod surface;
mod sys;
mod texture;
mod types;
mod utils;

pub use backend_impl::VulkanBackend;

use crate::checked::sat_u32;
use crate::handle_map::HandleMapExt;
use crate::sync::{MutexExt, RwLockExt};
use types::{
    AccelTable, BufferTable, ComputePipelineTable, ContextState, DeviceState, PhysicalDeviceInfo,
    PipelineTable, RayTracingPipelineTable, RenderTargetTable, ResourceTables, SamplerTable,
    ShaderState, ShaderTable, StagingState, TextureTable, VulkanState,
};

use super::{
    AccelerationStructureHandle, AdapterInfo, BackendType, BufferHandle, BufferKind,
    ComputePipelineHandle, ContextHandle, DeviceHandle, FrameToken, GpuBackendGraphicsMut,
    GpuBackendMut, GpuCommand, GraphCommand, PipelineHandle, RayTracingPipelineHandle,
    RenderCommand, RenderTargetHandle, SamplerHandle, ShaderHandle, SubmitSync, SurfaceHandle,
    SwapchainImageHandle, TextureFlags, TextureFormat, TextureHandle, TextureKind,
};
use anyhow::{Context, Result};

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char};
use std::sync::{Arc, Mutex, RwLock};
