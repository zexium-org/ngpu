//! Mock backend: validates command sequences without GPU hardware, for CI unit tests.

pub(super) use super::{
    AccelBuildCommand, AccelerationStructureHandle, AdapterInfo, BarrierResource, BufferHandle,
    ComputePipelineHandle, ContextDestroyHandle, ContextHandle, DeviceHandle, GpuAccelCreate,
    GpuBackendGraphicsMut, GpuBackendMut, GpuCommand, GraphCommand, RenderCommand, SamplerHandle,
    ShaderHandle, SubmitSync, TextureHandle,
};
#[cfg(feature = "graphics")]
pub(super) use super::{
    FrameToken, PipelineHandle, RenderTargetHandle, SurfaceHandle, SwapchainImageHandle,
};
pub(super) use crate::barrier::{
    Access, BarrierViolation, BarrierViolationKind, Stage, Usage, UsageTracker,
};
pub(super) use crate::checked::CheckedSpan;
#[cfg(feature = "graphics")]
pub(super) use crate::checked::unorm8;
pub(super) use crate::sync::{MutexExt, SharedState};
#[cfg(feature = "graphics")]
pub(super) use crate::types::DepthStencilState;
pub(super) use crate::types::{
    BackendType, BufferFlags, BufferKind, DepthFormat, DeviceType, SamplerDesc, TextureFlags,
    TextureFormat, TextureKind,
};
pub(super) use anyhow::{Context as _, Result};
pub(super) use std::collections::{BTreeSet, HashMap};
pub(super) use std::sync::atomic::{AtomicBool, Ordering};
pub(super) use std::sync::{
    Arc, Barrier as ThreadBarrier, Mutex, MutexGuard, RwLockReadGuard, RwLockWriteGuard,
};

mod backend_impl;
mod backend_ops_a;
mod backend_ops_b;
mod backend_ops_c;
mod backend_trait;
mod barrier_state;
mod barrier_stream_a;
mod barrier_stream_b;
mod session;
mod shared_a;
mod shared_b;
mod types_a;
mod types_b;

#[cfg(test)]
mod tests_a;
#[cfg(test)]
mod tests_b;
#[cfg(test)]
mod tests_c;
#[cfg(test)]
mod tests_common;
#[cfg(test)]
mod tests_d;
#[cfg(test)]
mod tests_e;

pub use types_a::MockBackend;
