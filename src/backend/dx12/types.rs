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

pub use context::{
    AdapterCaps, AdapterGpuFeatures, ComputeAllocatorSlot, ContextFenceEntry, DeferredSlot,
    DeletionQueue, DeviceDeletionQueue, Dx12SubmissionContext, DxgiAdapterInfo,
    PendingBufferGpuRelease, PendingDeletion, PendingSlotReclamation, SharedContextFences,
};
use context::{device_deletion_requirements_met, slot_requirements_met};
pub use descriptor::{DescriptorRegistry, PsoCache};
pub use device::{
    DeviceDirectSlot, LogicalDevice, SharedContextFrameTable, SharedContextMap,
    SharedLogicalDevice, SharedSubmissionContext, destroy_pending_deletion,
};
pub use registry::ResourceRegistry;
#[expect(unused_imports)]
pub use registry::TextureSlotSet;
pub use states::{
    AccelState, BufferState, BufferTraits, ComputePipelineState, FrameSync, MAX_FRAMES_IN_FLIGHT,
    PipelineState, RayTracingPipelineState, RenderTargetState, SamplerState, ShaderState,
    SurfaceState, TextureLayoutState, TextureState,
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

pub const MAX_BINDLESS_CBV_SRV_UAV: u32 = 16384;

pub const MAX_BINDLESS_SAMPLERS: u32 = 2048;

pub use super::super::shared::{PushLayout, TOTAL_PUSH_BYTES};
