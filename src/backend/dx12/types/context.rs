use super::{
    AccelerationStructureHandle, Arc, AtomicU64, BufferHandle, DeviceHandle, Direct3D12, Dxgi,
    HashMap, Mutex, SharedContextFrameTable, TextureHandle,
};

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct AdapterCaps: u8 {
        const RESERVED_BUFFERS = 1 << 0;
        const RAY_QUERY = 1 << 1;
        const RAY_TRACING_PIPELINES = 1 << 2;
        const MESH_SHADERS = 1 << 3;
    }
}

#[derive(Clone, Copy, Default)]
pub struct AdapterGpuFeatures {
    pub caps: AdapterCaps,
    pub sample_support: crate::types::SampleSupport,
    /// See [`crate::runtime::RuntimeCapabilities::subgroup_width`].
    pub subgroup_width: Option<std::num::NonZeroU32>,
    pub raytracing_tier: i32,
}

impl AdapterGpuFeatures {
    pub fn has_dxr(&self) -> bool {
        self.caps
            .intersects(AdapterCaps::RAY_QUERY | AdapterCaps::RAY_TRACING_PIPELINES)
    }
}

#[derive(Clone)]
pub struct DxgiAdapterInfo {
    pub adapter: Dxgi::IDXGIAdapter1,
    pub desc: Dxgi::DXGI_ADAPTER_DESC1,
    pub adapter_id: u32,
    pub gpu: AdapterGpuFeatures,
}

/// Reset only after its GPU work completes.
pub struct ComputeAllocatorSlot {
    pub allocator: Direct3D12::ID3D12CommandAllocator,
    pub fence_value: u64,
    pub command_list: Option<Direct3D12::ID3D12GraphicsCommandList>,
    pub pre_reset: bool,
    pub in_recording: bool,
}

pub struct Dx12SubmissionContext {
    pub device: super::super::DeviceHandle,
    pub fence: Direct3D12::ID3D12Fence,
    /// Own COMPUTE queue: a cross-context `Wait` stalls only this queue.
    /// Graphics/present use [`LogicalDevice::command_queue`] (DIRECT).
    pub command_queue: Direct3D12::ID3D12CommandQueue,
    /// Serializes queue operations (externally synchronized in D3D12), per context.
    pub queue_lock: Arc<Mutex<()>>,
    pub last_submitted_seq: Arc<AtomicU64>,
    /// Queue of the previous submit (`true` = device DIRECT, `false` =
    /// this context's COMPUTE queue). A route switch must enqueue a
    /// `Wait` on the context fence: same-queue ordering does not span
    /// queues, and the shared frame table / deletion drain assume
    /// submissions retire in fence order (debug errors 1047/921).
    pub last_submit_on_device_queue: bool,
    pub signal_queue: std::sync::Arc<crate::signal::SignalQueue>,
    pub fence_shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub fence_thread: Option<std::thread::JoinHandle<()>>,
    pub compute_allocator_pool: Vec<ComputeAllocatorSlot>,
    pub allocator_recycle_hint: usize,
    pub staging_belt: super::super::staging::StagingBelt,
    pub texture_staging_pool: super::super::staging::TextureStagingPool,
    /// Drained by this context's completed fence value.
    pub deletion_queue: DeletionQueue,
    pub reclamation_context: Option<(std::thread::ThreadId, u64)>,
    pub frame_table: SharedContextFrameTable,
    pub pending_gpu_profiles: Vec<(u64, super::super::compute::Dx12GpuProfileResources)>,
}

/// Kept alive until in-flight GPU work completes.
#[expect(dead_code)]
pub enum PendingDeletion {
    Buffer {
        buffer_handle: BufferHandle,
        resource: Direct3D12::ID3D12Resource,
        upload_buffer: Option<Direct3D12::ID3D12Resource>,
        coherent_readback: Option<Direct3D12::ID3D12Resource>,
        reserved_tiles: Option<Vec<Option<(Direct3D12::ID3D12Heap, u64)>>>,
    },
    ReplacedBufferGpu {
        resource: Direct3D12::ID3D12Resource,
        upload_buffer: Option<Direct3D12::ID3D12Resource>,
        coherent_readback: Option<Direct3D12::ID3D12Resource>,
    },
    /// Unmap tiles, then drop.
    ReplacedReservedBufferGpu {
        resource: Direct3D12::ID3D12Resource,
        tiles: Vec<Option<(Direct3D12::ID3D12Heap, u64)>>,
        upload_buffer: Option<Direct3D12::ID3D12Resource>,
        coherent_readback: Option<Direct3D12::ID3D12Resource>,
    },
    /// Resource belongs to the parent; only descriptor slots deregister.
    BufferView { buffer_handle: BufferHandle },
    Texture {
        texture_handle: TextureHandle,
        resource: Direct3D12::ID3D12Resource,
        heap_slot: Option<crate::backend::slot_heaps::Slot>,
    },
    /// Dropping releases the COM reference and GPU memory.
    StandaloneResource(Direct3D12::ID3D12Resource),
    Accel {
        accel_handle: AccelerationStructureHandle,
        resource: Direct3D12::ID3D12Resource,
        scratch: Direct3D12::ID3D12Resource,
    },
    /// Graphics/compute PSO: final-releasing while a submit referencing it
    /// is in flight is debug-layer error 921 and can access-violate.
    Pipeline {
        pso: Direct3D12::ID3D12PipelineState,
        root_signature: Direct3D12::ID3D12RootSignature,
    },
    RayTracingPipeline {
        state_object: Direct3D12::ID3D12StateObject,
        root_signature: Direct3D12::ID3D12RootSignature,
        sbt: Direct3D12::ID3D12Resource,
    },
    /// MSAA/depth resources and RTV/DSV slots: slots free only here, so a
    /// recycled slot cannot overwrite a descriptor still in flight.
    RenderTarget {
        msaa: Vec<Direct3D12::ID3D12Resource>,
        depth_texture: Option<Direct3D12::ID3D12Resource>,
        command_list: Direct3D12::ID3D12GraphicsCommandList7,
        rtv_offsets: Vec<u32>,
        dsv_offset: Option<u32>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DeferredSlot {
    CbvSrvUav(u32),
    Sampler(u32),
}

/// Gated on requirement pairs held by the queue, not in the payload.
pub struct PendingBufferGpuRelease {
    pub resource: Direct3D12::ID3D12Resource,
    pub upload_buffer: Option<Direct3D12::ID3D12Resource>,
    pub coherent_readback: Option<Direct3D12::ID3D12Resource>,
    pub reserved_tiles: Option<Vec<Option<(Direct3D12::ID3D12Heap, u64)>>>,
}

pub type ContextFenceEntry = (DeviceHandle, Direct3D12::ID3D12Fence, Arc<AtomicU64>);

pub type SharedContextFences =
    Arc<std::sync::RwLock<HashMap<super::super::ContextHandle, ContextFenceEntry>>>;

/// One completed-value snapshot per drain, taken before any queue or
/// descriptors lock: driver fence queries never run under those locks,
/// and each context is queried once however many entries wait on it.
/// Every live context is included; a context absent from the snapshot
/// was destroyed and counts as retired.
pub(super) fn snapshot_context_completed_values(
    context_fences: &HashMap<super::super::ContextHandle, ContextFenceEntry>,
) -> HashMap<super::super::ContextHandle, u64> {
    context_fences
        .iter()
        .map(|(&ctx, (_, fence, _))| (ctx, unsafe { fence.GetCompletedValue() }))
        .collect()
}

pub struct DeletionQueue {
    inner: super::super::super::shared::DeferredQueue<u64, PendingDeletion>,
}

impl DeletionQueue {
    pub const fn new() -> Self {
        Self {
            inner: super::super::super::shared::DeferredQueue::new(),
        }
    }

    pub fn queue(&mut self, fence_value: u64, resource: PendingDeletion) {
        self.inner.push(fence_value, resource);
    }

    pub const fn pending_bytes(&self) -> u64 {
        self.inner.pending_bytes()
    }

    pub fn oldest_epoch(&self) -> Option<u64> {
        self.inner.oldest_epoch().copied()
    }

    pub(crate) fn drain_up_to_completed(&mut self, completed: u64) -> Vec<PendingDeletion> {
        self.inner.drain_up_to(&completed)
    }

    pub(crate) fn drain_everything(&mut self) -> Vec<PendingDeletion> {
        self.inner.flush_all()
    }

    pub(crate) const fn pending_len(&self) -> usize {
        self.inner.len()
    }
}

/// Deletions gated on per-context requirement snapshots, for destroys that may
/// touch several contexts (no single owning fence). Epoch-bucketed with a
/// remaining-context counter per entry: draining costs `O(retired)`,
/// never a scan over everything still pending.
pub struct DeviceDeletionQueue {
    inner:
        super::super::super::shared::RequirementQueue<super::super::ContextHandle, PendingDeletion>,
}

impl DeviceDeletionQueue {
    pub fn new() -> Self {
        Self {
            // No-requirement deletions may be referenced by any live
            // context: drain only when every context fence is gone.
            inner: super::super::super::shared::RequirementQueue::new(true),
        }
    }

    pub fn queue(
        &mut self,
        requirements: Vec<(super::super::ContextHandle, u64)>,
        resource: PendingDeletion,
    ) {
        self.inner.push(requirements, resource);
    }

    pub fn queue_sized(
        &mut self,
        requirements: Vec<(super::super::ContextHandle, u64)>,
        resource: PendingDeletion,
        estimated_bytes: u64,
    ) {
        self.inner
            .push_sized(requirements, resource, estimated_bytes);
    }

    pub(crate) const fn pending_bytes(&self) -> u64 {
        self.inner.pending_bytes()
    }

    /// Preserves requirement snapshots; re-snapshotting would miss non-bindless uses.
    pub(crate) fn drain_ready(
        &mut self,
        completed: &HashMap<super::super::ContextHandle, u64>,
    ) -> Vec<(Vec<(super::super::ContextHandle, u64)>, PendingDeletion)> {
        self.inner.drain_ready(completed)
    }

    pub(crate) fn drain_everything(
        &mut self,
    ) -> Vec<(Vec<(super::super::ContextHandle, u64)>, PendingDeletion)> {
        self.inner.drain_everything()
    }

    pub(crate) const fn pending_len(&self) -> usize {
        self.inner.len()
    }

    /// Unfulfilled deletion requirements; exhaustion scan only. Slots
    /// (including RTV/DSV) held by these entries free only when the
    /// entry drains, so exhaustion blockers must include them.
    /// Empty-requirement entries contribute nothing.
    pub(crate) fn pending_requirements(
        &self,
        completed: &HashMap<super::super::ContextHandle, u64>,
    ) -> Vec<(super::super::ContextHandle, u64)> {
        self.inner.pending_requirements(completed)
    }
}
