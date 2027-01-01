//! DX12 state types. Bindless access uses shader-visible CBV/SRV/UAV and sampler
//! heaps; resources register at creation and shaders index the heaps directly.
//! Split into submodules under 500 lines each; this root re-exports the
//! original surface.

mod context;
mod descriptor;
mod device;
mod registry;
mod states;
mod tables;
#[cfg(test)]
mod tests;

pub(super) use super::super::{
    AccelerationStructureHandle, BufferHandle, ComputePipelineHandle, ContextHandle, DeviceHandle,
    PipelineHandle, RayTracingPipelineHandle, RenderTargetHandle, SamplerHandle, ShaderHandle,
    SurfaceHandle, TextureHandle,
};
pub(super) use crate::sync::{MutexExt, RwLockExt};
pub(super) use crate::timeline::SmallContextMap;
pub(super) use crate::types::{DepthFormat, SamplerDesc, TextureFormat};
pub(super) use rustc_hash::FxHashMap;
pub(super) use std::collections::HashMap;
pub(super) use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicI32, AtomicU64, Ordering},
};
pub(super) use windows::Win32::Foundation::HANDLE;
pub(super) use windows::Win32::Graphics::{Direct3D12, Dxgi};

use context::snapshot_context_completed_values;
pub use context::{
    AdapterCaps, AdapterGpuFeatures, ComputeAllocatorSlot, ContextFenceEntry, DeferredSlot,
    DeletionQueue, DeviceDeletionQueue, Dx12SubmissionContext, DxgiAdapterInfo,
    PendingBufferGpuRelease, PendingDeletion, SharedContextFences,
};
pub use descriptor::{DescriptorRegistry, PsoCache};
pub use device::{
    DeviceDirectSlot, LogicalDevice, SharedContextFrameTable, SharedContextMap,
    SharedLogicalDevice, SharedSubmissionContext, destroy_pending_deletion,
};
pub use registry::ResourceRegistry;
#[expect(unused_imports)]
pub use registry::TextureSlotSet;
pub use states::{
    AccelState, BufferState, BufferTraits, ComputePipelineState, FrameSync, PipelineState,
    RayTracingPipelineState, RenderTargetState, SamplerState, ShaderState, SurfaceState,
    TextureLayoutState, TextureState, swapchain_buffer_count,
};
pub use tables::{
    AccelTable, BufferTable, ComputePipelineTable, PipelineTable, RTV_DSV_HEAP_CAPACITY,
    RayTracingPipelineTable, RenderTargetTable, SamplerTable, ShaderTable, SharedAccelTable,
    SharedBufferTable, SharedComputePipelineTable, SharedPipelineTable,
    SharedRayTracingPipelineTable, SharedRenderTargetTable, SharedSamplerTable, SharedShaderTable,
    SharedTextureTable, TextureTable,
};
pub(in crate::backend::dx12) use tables::{
    ContextState, DeviceState, Dx12State, ResourceTables, RtvDsvSlots,
};

/// `Send + Sync` [`HANDLE`]: kernel handles are thread-agnostic and never dereferenced.
/// Owns the handle: dropping closes it exactly once.
pub struct SendSyncHandle(pub HANDLE);
unsafe impl Send for SendSyncHandle {}
unsafe impl Sync for SendSyncHandle {}

impl Drop for SendSyncHandle {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            unsafe { windows::Win32::Foundation::CloseHandle(self.0) }.ok();
        }
    }
}

/// D3D12 specification limit for a shader-visible CBV/SRV/UAV
/// descriptor heap: 1,000,000 descriptors ("Descriptor heaps" in the
/// D3D12 functional specification; also `D3D12_MAX_SHADER_VISIBLE_DESCRIPTOR_HEAP_SIZE_TIER_1`
/// / `_TIER_2` in `d3d12.h`, both 1,000,000). A requested
/// `bindless_capacity` above this is an explicit error.
pub const MAX_BINDLESS_CBV_SRV_UAV: u32 = 1_000_000;

/// D3D12 specification limit for a shader-visible sampler descriptor
/// heap: 2,048 descriptors ("Descriptor heaps" in the D3D12
/// functional specification; `D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE`
/// in `d3d12.h`). The sampler heap always uses the full limit,
/// independent of the CBV/SRV/UAV capacity.
pub const MAX_BINDLESS_SAMPLERS: u32 = 2048;

/// Resolve the effective CBV/SRV/UAV heap capacity: the requested
/// `bindless_capacity` or `DEFAULT_BINDLESS_CAPACITY`, rejecting a
/// request above the D3D12 heap limit and a capacity at or below the
/// frame-table reservation (no slot left for program resources).
pub fn resolve_bindless_capacity(requested: Option<std::num::NonZeroU32>) -> anyhow::Result<u32> {
    let capacity = requested.map_or(
        crate::runtime::DEFAULT_BINDLESS_CAPACITY.get(),
        std::num::NonZeroU32::get,
    );
    anyhow::ensure!(
        capacity <= MAX_BINDLESS_CBV_SRV_UAV,
        "bindless_capacity {capacity} exceeds the D3D12 shader-visible \
         CBV/SRV/UAV descriptor heap limit {MAX_BINDLESS_CBV_SRV_UAV}"
    );
    anyhow::ensure!(
        capacity > crate::frame_table::FRAME_TABLE_USER_SLOT_BASE,
        "bindless capacity {capacity} leaves no slot for program resources: \
         the frame table reserves CBV/SRV/UAV slots \
         0..{}",
        crate::frame_table::FRAME_TABLE_USER_SLOT_BASE
    );
    Ok(capacity)
}

pub use super::super::shared::{PushLayout, TOTAL_PUSH_BYTES};
