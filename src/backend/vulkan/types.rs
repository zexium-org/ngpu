//! Bindless via descriptor indexing: one global set, resources registered at
//! creation, update-after-bind descriptor writes. Split into submodules
//! under 500 lines each; this root re-exports the original surface.

mod deletion;
mod device;
mod layout;
mod limits;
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
pub use layout::{LayoutJournal, layout_stage_access};
#[expect(
    unused_imports,
    reason = "limit sub-structs named by later dispatch/record checks"
)]
pub use limits::{AccelLimits, DescriptorUpdateAfterBindLimits, MeshLimits};
pub use limits::{DeviceLimits, ImageFormatLimits, scratch_address_offset};
#[expect(unused_imports)]
pub use registry::PendingSlotReclamation;
pub(super) use registry::snapshot_context_completed_values;
pub use registry::{
    DescriptorRegistry, MAX_BINDLESS_RESOURCES, ResourceRegistry, SlotKey, TextureSlots,
    bindless_bindings,
};
pub use resource_state::{
    ALL_DEPTH_FORMATS, AccelState, BufferState, BufferStateFlags, ComputePipelineState,
    MsaaAttachment, PipelineState, RayTracingPipelineState, RenderTargetState, SamplerState,
    ShaderState, TextureState, TextureViews,
};
#[expect(unused_imports)]
pub(super) use state::ComputeFencePoolEntry;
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
