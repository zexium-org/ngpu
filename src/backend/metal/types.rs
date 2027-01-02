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

#[cfg(test)]
pub(super) use super::super::ContextHandle;
pub(super) use super::super::shared::SlotAllocator;
pub(super) use super::super::{
    AccelerationStructureHandle, BarrierResource, BufferHandle, ComputePipelineHandle,
    DeviceHandle, PipelineHandle, RenderTargetHandle, SamplerHandle, ShaderHandle, SurfaceHandle,
    TextureHandle,
};
pub(super) use super::mtl;
pub(super) use crate::backend::BufferKind;
pub(super) use crate::sync::MutexExt;
pub(super) use crate::timeline::TimelineValue;
pub(super) use crate::types::TextureFormat;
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

pub use deletion::{DeletionQueue, PendingDeletion, TimelineWaiter, WAIT_SLICE, wait_until_sliced};
pub use descriptor::DescriptorRegistry;
pub use device::{LogicalDevice, MetalSlotKey, MetalSubmissionContext, MetalTextureSlots};
pub(in crate::backend::metal) use heap::new_tracked_heap;
pub use heap::{HeapAllocator, TextureHeapAllocator};
pub use registry::ResourceRegistry;
pub use states::{
    AccelState, BufferState, ComputePipelineState, MetalAdapterInfo, PipelineState,
    RenderTargetState, SamplerState_, ShaderState, SharedLogicalDevice,
    SharedMetalSubmissionContext, SurfaceState, TextureState,
};
pub(in crate::backend::metal) use tables::{
    ContextState, DeviceState, MetalShared, MetalState, ResourceTables,
};

/// Bindless categories in the argument buffer (storage, uniform,
/// sampled, storage-image, sampler, accel), matching
/// `NgpuBindlessResources` in `bindless_resources.slang`.
pub const BINDLESS_CATEGORY_COUNT: u64 = 6;

/// Max 2D texture extent. Apple Metal Feature Set Tables:
/// 16384 for Apple3-Apple9, Mac2, and Metal 3/4 families (Apple10
/// allows 32768, Apple2 only 8192; neither is queried here, so this
/// is the supported-family floor, not a per-device limit).
pub const MAX_TEXTURE_DIMENSION_2D: u32 = 16384;

/// Max vertex descriptor layout stride. Apple Metal Feature Set
/// Tables implementation limit for vertex buffer stride.
pub const MAX_VERTEX_STRIDE: u32 = 2048;

/// Argument-buffer bytes for `capacity` slots per category at the
/// 8-byte slot stride `require_encoder_stride` enforces.
pub const fn argument_buffer_size(capacity: u32) -> u64 {
    BINDLESS_CATEGORY_COUNT * capacity as u64 * std::mem::size_of::<u64>() as u64
}

/// Resolve the effective per-category capacity: the requested
/// `bindless_capacity` or `DEFAULT_BINDLESS_CAPACITY`, rejecting a
/// capacity at or below the frame-table reservation (no slot left
/// for program resources) and one whose six category bases overflow
/// the `u32` global slot index. The capacity is injected into shader
/// compilation as `NGPU_MAX_RESOURCES`, so the shader-side arrays
/// always match the argument buffer.
pub fn resolve_bindless_capacity(requested: Option<std::num::NonZeroU32>) -> anyhow::Result<u32> {
    let capacity = requested.map_or(
        crate::runtime::DEFAULT_BINDLESS_CAPACITY.get(),
        std::num::NonZero::get,
    );
    anyhow::ensure!(
        capacity > crate::frame_table::FRAME_TABLE_USER_SLOT_BASE,
        "bindless capacity {capacity} leaves no slot for program resources: \
         the frame table reserves storage slots \
         0..{}",
        crate::frame_table::FRAME_TABLE_USER_SLOT_BASE
    );
    anyhow::ensure!(
        u32::try_from(u64::from(capacity) * BINDLESS_CATEGORY_COUNT).is_ok(),
        "bindless capacity {capacity} overflows the u32 global slot index \
         across {BINDLESS_CATEGORY_COUNT} categories"
    );
    Ok(capacity)
}

/// Slang: entry-point params at `[[buffer(1)]]`, `gNgpu` block at `[[buffer(0)]]`.
pub const RESOURCE_SLOT_BUFFER: u64 = 1;

/// Slots 0-1 reserved (argument buffer, resource slots); vertex data above.
pub const VERTEX_BUFFER_START_SLOT: u64 = 2;

pub use super::super::shared::PushLayout;
