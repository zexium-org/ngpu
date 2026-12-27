//! Bindless via descriptor indexing: one global set, resources registered at
//! creation, update-after-bind descriptor writes. Split into submodules
//! under 500 lines each; this root re-exports the original surface.

mod deletion;
mod device;
mod registry;
#[cfg(test)]
mod registry_tests;
mod resource_state;
mod state;

pub use deletion::{DeletionQueue, DeviceDeletionQueue, PendingDeletion, destroy_pending_deletion};
pub use device::{
    ComputeQueueTopology, EnabledDeviceExtensions, LogicalDevice, MAX_CONTEXT_COMPUTE_QUEUES,
    PhysicalDeviceInfo, SubmissionContext, TimelineWaitTarget,
};
#[expect(unused_imports)]
pub use registry::PendingSlotReclamation;
pub(super) use registry::snapshot_context_completed_values;
pub use registry::{
    DescriptorRegistry, MAX_BINDLESS_RESOURCES, ResourceRegistry, SlotKey, TextureSlots,
    bindless_bindings,
};
pub use resource_state::{
    AccelState, BufferState, BufferStateFlags, ComputePipelineState, MsaaAttachment, PipelineState,
    RayTracingPipelineState, RenderTargetState, SamplerState, ShaderState, TextureState,
    TextureViews,
};
#[expect(unused_imports)]
pub(super) use state::ComputeFencePoolEntry;
#[cfg_attr(not(unix), expect(unused_imports))]
pub use state::ExternalImageOwner;
pub use state::{
    AccelTable, BufferTable, ComputePipelineTable, FrameSync, MAX_FRAMES_IN_FLIGHT, PipelineTable,
    RayTracingPipelineTable, RenderTargetTable, SamplerTable, ScratchTextureSlot, ShaderTable,
    SharedAccelTable, SharedBufferTable, SharedComputePipelineTable, SharedContextFrameTable,
    SharedContextMap, SharedLogicalDevice, SharedPipelineTable, SharedRayTracingPipelineTable,
    SharedRenderTargetTable, SharedSamplerTable, SharedShaderTable, SharedSubmissionContext,
    SharedTextureTable, SparseBufferTeardown, SurfaceState, TextureTable,
};
pub(super) use state::{
    ComputeFencePool, ContextState, DeviceState, ResourceTables, SharedComputeFencePool,
    StagingState, VulkanState,
};
#[expect(unused_imports)]
pub use state::{PendingBuffer, PendingBufferGpuRelease};

pub use super::super::shared::{PushLayout, TOTAL_PUSH_BYTES};
