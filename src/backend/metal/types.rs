//! Bindless via Argument Buffers Tier 2: resources in `MTLHeap`s (Shared on
//! Apple-family, Private on Intel/discrete where Shared heaps abort), GPU IDs in
//! a global argument buffer, residency via `useHeap()`. Split into submodules
//! under 500 lines each; this root re-exports the original surface.

mod deletion;
mod descriptor;
mod device;
mod heap;
mod registry;
mod states;
mod tables;
#[cfg(test)]
mod tests;

pub(super) use super::super::shared::SlotAllocator;
pub(super) use super::super::{
    AccelerationStructureHandle, BufferHandle, ComputePipelineHandle, DeviceHandle, PipelineHandle,
    RenderTargetHandle, SamplerHandle, ShaderHandle, SurfaceHandle, TextureHandle,
};
pub(super) use super::mtl;
pub(super) use crate::backend::BufferKind;
pub(super) use crate::sync::MutexExt;
pub(super) use crate::timeline::TimelineValue;
pub(super) use crate::types::{DepthFormat, TextureFormat};
pub(super) use mtl::{
    CommandQueue, Heap, Library, MTLPrimitiveType, MTLResourceOptions, RenderPipelineState,
    SamplerState, SharedEvent, SyncArgumentEncoder,
};
pub(super) use mtl::{
    MTLComputeCommandEncoder as _, MTLDevice as _, MTLHeap as _, MTLRenderCommandEncoder as _,
};
pub(super) use std::collections::{HashMap, VecDeque};
pub(super) use std::sync::atomic::{AtomicU64, Ordering};
pub(super) use std::sync::{Arc, Condvar, Mutex};

pub use deletion::{DeletionQueue, PendingDeletion, TimelineWaiter};
pub use descriptor::DescriptorRegistry;
pub use device::{
    LogicalDevice, MetalSlotKey, MetalSubmissionContext, MetalTextureSlots, PendingSlotReclamation,
};
pub use heap::{HeapAllocator, TextureHeapAllocator};
pub(in crate::backend::metal) use heap::{MAX_HEAP_SIZE, new_tracked_heap};
pub use registry::ResourceRegistry;
pub use states::{
    AccelState, BufferState, ComputePipelineState, MAX_FRAMES_IN_FLIGHT, MetalAdapterInfo,
    PipelineState, RenderTargetState, SamplerState_, ShaderState, SharedLogicalDevice,
    SharedMetalSubmissionContext, SurfaceState, TextureState,
};
pub(in crate::backend::metal) use tables::{
    ContextState, DeviceState, MetalShared, MetalState, ResourceTables,
};

/// Per-category cap; must match `NGPU_MAX_RESOURCES` in `bindless_resources.slang`.
pub const MAX_RESOURCES_PER_CATEGORY: u32 = 16_384;

pub const ARGUMENT_BUFFER_SIZE: u64 =
    6 * MAX_RESOURCES_PER_CATEGORY as u64 * std::mem::size_of::<u64>() as u64;

/// Slang: entry-point params at `[[buffer(1)]]`, `gNgpu` block at `[[buffer(0)]]`.
pub const RESOURCE_SLOT_BUFFER: u64 = 1;

/// Slots 0-1 reserved (argument buffer, resource slots); vertex data above.
pub const VERTEX_BUFFER_START_SLOT: u64 = 2;

pub use super::super::shared::PushLayout;
