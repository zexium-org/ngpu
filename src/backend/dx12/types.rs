//! DX12 backend internal types.
//!
//! This module contains all the state structs used by the DX12 backend.
//!
//! ## Bindless Architecture
//!
//! The DX12 backend uses shader-visible descriptor heaps for bindless resource access:
//! - A large CBV/SRV/UAV heap contains all buffer and texture descriptors
//! - A large sampler heap contains all sampler descriptors
//! - Resources are registered at creation time and assigned heap offsets
//! - Shaders access resources by indexing into the descriptor heaps

use super::super::{
    AccelerationStructureHandle, BufferHandle, ComputePipelineHandle, ContextHandle, DeviceHandle,
    PipelineHandle, RayTracingPipelineHandle, RenderTargetHandle, SamplerHandle, ShaderHandle,
    SurfaceHandle, TextureHandle,
};
use crate::sync::{MutexExt, RwLockExt};
use crate::timeline::SmallContextMap;
use crate::types::{DepthFormat, SamplerDesc, TextureFormat};
use rustc_hash::FxHashMap;
use std::collections::HashMap;
use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicI32, AtomicU64, Ordering},
};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::{Direct3D12, Dxgi};

/// Newtype around [`HANDLE`] that is `Send + Sync`.
///
/// Win32 kernel-object handles (e.g. the DXGI frame-latency waitable) are
/// valid to use from any thread; the raw-pointer representation is purely an
/// ABI artifact and is never dereferenced by user code.
#[derive(Clone, Copy)]
pub struct SendSyncHandle(pub HANDLE);
unsafe impl Send for SendSyncHandle {}
unsafe impl Sync for SendSyncHandle {}

/// Maximum number of descriptors in the CBV/SRV/UAV heap for bindless rendering
pub const MAX_BINDLESS_CBV_SRV_UAV: u32 = 16384;

/// Maximum number of descriptors in the sampler heap for bindless rendering
pub const MAX_BINDLESS_SAMPLERS: u32 = 2048;

pub use super::super::shared::{PushLayout, TOTAL_PUSH_BYTES};

/// Registry for tracking bindless resource descriptor heap offsets.
///
/// IMPORTANT: All CBV, SRV, and UAV descriptors share the same heap (`cbv_srv_uav_heap`),
/// so we use a unified offset counter to avoid collisions.
///
/// Each `register_*` call pops a slot from the appropriate free list before minting a
/// new one, preventing monotonic counter exhaustion when transient resources (e.g.
/// per-frame pool views or swapchain-back-buffer UAVs) are created and destroyed every
/// frame. Without this recycling the `next_cbv_srv_uav_offset` would hit
/// `MAX_BINDLESS_CBV_SRV_UAV` (16 384) and subsequent descriptor writes would go
/// out-of-bounds, corrupting the heap and causing GPU hangs / device loss.
/// Handle-keyed maps of one [`ResourceRegistry`] shard.
#[derive(Default)]
struct HandleShard {
    /// Buffer handle to its primary descriptor offset (UAV for storage, CBV for uniform).
    buffer_offsets: HashMap<BufferHandle, u32>,
    /// Buffer handle to its secondary SRV offset (storage buffers that need read access).
    buffer_srv_offsets: HashMap<BufferHandle, u32>,
    /// Every CBV/SRV/UAV slot a texture owns: one sampled SRV and one storage UAV per mip level.
    texture_slots: HashMap<TextureHandle, TextureSlotSet>,
    sampler_offsets: HashMap<SamplerHandle, u32>,
    accel_offsets: HashMap<AccelerationStructureHandle, u32>,
}

const REGISTRY_SHARD_BITS: u32 = 4;
const REGISTRY_SHARD_COUNT: usize = 1 << REGISTRY_SHARD_BITS;
/// 2^64 / golden ratio: spreads consecutive handles across shards.
const SHARD_HASH_MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;

/// Handle maps are split into [`REGISTRY_SHARD_COUNT`] shards selected by a
/// multiplicative hash of the handle. All methods take `&self`.
///
/// Lock order: a shard lock is a leaf. No other lock is taken while it is held,
/// and no method holds two shards at once.
#[derive(Default)]
pub struct ResourceRegistry {
    /// Unified CBV/SRV/UAV slot allocator. All buffer and texture descriptors
    /// share the same heap, so a single allocator prevents offset collisions.
    cbv_srv_uav: super::super::shared::SlotAllocator,
    /// Separate sampler heap allocator.
    sampler: super::super::shared::SlotAllocator,
    shards: [Mutex<HandleShard>; REGISTRY_SHARD_COUNT],
}

/// Descriptor slots owned by one texture.
#[derive(Default)]
pub struct TextureSlotSet {
    /// SRV covering every mip level; `None` for storage-only textures.
    pub sampled: Option<u32>,
    /// UAV slots indexed by mip level; empty for sampled-only textures.
    pub storage: Vec<u32>,
}

impl TextureSlotSet {
    fn all(&self) -> Vec<u32> {
        self.sampled.iter().chain(&self.storage).copied().collect()
    }
}

#[expect(dead_code)]
impl ResourceRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Lock the shard owning `handle`.
    ///
    /// The index is the top `REGISTRY_SHARD_BITS` bits of the hash, so it is
    /// below `REGISTRY_SHARD_COUNT`; the fallback to shard 0 is unreachable.
    fn shard(&self, handle: u64) -> std::sync::MutexGuard<'_, HandleShard> {
        let hash = handle.wrapping_mul(SHARD_HASH_MULTIPLIER) >> (u64::BITS - REGISTRY_SHARD_BITS);
        let [first, ..] = &self.shards;
        self.shards
            .get(usize::try_from(hash).unwrap_or(0))
            .unwrap_or(first)
            .lock_unpoisoned()
    }

    pub fn register_buffer_cbv(&self, handle: BufferHandle) -> u32 {
        let offset = self.cbv_srv_uav.alloc();
        self.shard(handle).buffer_offsets.insert(handle, offset);
        offset
    }

    pub fn register_buffer_srv(&self, handle: BufferHandle) -> u32 {
        let offset = self.cbv_srv_uav.alloc();
        self.shard(handle).buffer_srv_offsets.insert(handle, offset);
        offset
    }

    pub fn register_buffer_uav(&self, handle: BufferHandle) -> u32 {
        let offset = self.cbv_srv_uav.alloc();
        self.shard(handle).buffer_offsets.insert(handle, offset);
        offset
    }

    /// Register the sampled SRV covering all mip levels of a texture.
    pub fn register_texture_sampled(&self, handle: TextureHandle) -> u32 {
        let offset = self.cbv_srv_uav.alloc();
        self.shard(handle)
            .texture_slots
            .entry(handle)
            .or_default()
            .sampled = Some(offset);
        offset
    }

    /// Register the UAV of the next mip level (call once per level, in order).
    pub fn register_texture_storage(&self, handle: TextureHandle) -> u32 {
        let offset = self.cbv_srv_uav.alloc();
        self.shard(handle)
            .texture_slots
            .entry(handle)
            .or_default()
            .storage
            .push(offset);
        offset
    }

    /// Every slot a texture currently owns (for retirement requirements).
    pub fn texture_slot_keys(&self, handle: TextureHandle) -> Vec<u32> {
        self.shard(handle)
            .texture_slots
            .get(&handle)
            .map_or_default(TextureSlotSet::all)
    }

    pub fn register_sampler(&self, handle: SamplerHandle) -> u32 {
        let offset = self.sampler.alloc();
        self.shard(handle).sampler_offsets.insert(handle, offset);
        offset
    }

    pub fn register_accel(&self, handle: AccelerationStructureHandle) -> u32 {
        let offset = self.cbv_srv_uav.alloc();
        self.shard(handle).accel_offsets.insert(handle, offset);
        offset
    }

    pub fn extract_accel_slots(&self, handle: AccelerationStructureHandle) -> Vec<u32> {
        self.shard(handle)
            .accel_offsets
            .remove(&handle)
            .into_iter()
            .collect()
    }

    /// Descriptor offset of an acceleration structure, if registered.
    pub fn accel_offset(&self, handle: AccelerationStructureHandle) -> Option<u32> {
        self.shard(handle).accel_offsets.get(&handle).copied()
    }

    /// Descriptor offsets held by a buffer (primary, then SRV) without removing them.
    pub fn buffer_slot_keys(&self, handle: BufferHandle) -> Vec<u32> {
        let shard = self.shard(handle);
        shard
            .buffer_offsets
            .get(&handle)
            .into_iter()
            .chain(shard.buffer_srv_offsets.get(&handle))
            .copied()
            .collect()
    }

    /// Reserve the low bindless indices for runtime protocol (frame table).
    pub fn ensure_cbv_start(&self, start: u32) {
        self.cbv_srv_uav.ensure_minimum_next(start);
    }

    /// Get the SRV offset for a buffer (for read-only access to storage buffers)
    pub fn get_buffer_srv_offset(&self, handle: BufferHandle) -> Option<u32> {
        self.shard(handle).buffer_srv_offsets.get(&handle).copied()
    }

    /// Allocate a raw descriptor slot not tied to any resource handle.
    /// Used for permanent device-lifetime slots that need a reserved CBV/SRV/UAV index.
    pub fn alloc_cbv_srv_uav_slot(&self) -> u32 {
        self.cbv_srv_uav.alloc()
    }

    /// Remove a buffer's handle mappings and return its raw descriptor slot(s)
    /// without recycling them (caller must [`LogicalDevice::queue_slot_reclamation`]).
    pub fn extract_buffer_slots(&self, handle: BufferHandle) -> Vec<u32> {
        let mut shard = self.shard(handle);
        shard
            .buffer_offsets
            .remove(&handle)
            .into_iter()
            .chain(shard.buffer_srv_offsets.remove(&handle))
            .collect()
    }

    /// Remove a texture's handle mappings and return its raw descriptor slot(s)
    /// without recycling them (caller must [`LogicalDevice::queue_slot_reclamation`]).
    pub fn extract_texture_slots(&self, handle: TextureHandle) -> Vec<u32> {
        self.shard(handle)
            .texture_slots
            .remove(&handle)
            .map_or_default(|set| set.all())
    }

    /// Return a CBV/SRV/UAV slot to the free list (immediate reclaim).
    pub fn free_cbv_srv_uav_slot(&self, slot: u32) {
        self.cbv_srv_uav.free(slot);
    }

    /// Remove a sampler's handle mapping and return its slot without recycling.
    pub fn extract_sampler_slots(&self, handle: SamplerHandle) -> Vec<DeferredSlot> {
        let removed = self.shard(handle).sampler_offsets.remove(&handle);
        removed.map(DeferredSlot::Sampler).into_iter().collect()
    }

    /// Return a sampler slot to the free list (immediate reclaim).
    pub fn free_sampler_slot(&self, slot: u32) {
        self.sampler.free(slot);
    }

    /// Free a [`DeferredSlot`] — dispatches to the correct heap allocator.
    pub fn free_deferred_slot(&self, slot: DeferredSlot) {
        match slot {
            DeferredSlot::CbvSrvUav(s) => self.cbv_srv_uav.free(s),
            DeferredSlot::Sampler(s) => self.sampler.free(s),
        }
    }

    pub fn unregister_sampler(&self, handle: SamplerHandle) {
        let removed = self.shard(handle).sampler_offsets.remove(&handle);
        if let Some(offset) = removed {
            self.sampler.free(offset);
        }
    }

    /// Number of available (allocatable) slots in the given category.
    ///
    /// DX12 uses a unified CBV/SRV/UAV heap for all non-sampler categories,
    /// so Scattered/Broadcast/Texture/`StorageImage` all report against the
    /// same pool. Sampler has its own heap.
    pub fn available_slots(&self, category: crate::types::ResourceCategory) -> u32 {
        match category {
            crate::types::ResourceCategory::Sampler => {
                MAX_BINDLESS_SAMPLERS.saturating_sub(self.sampler.live_count())
            }
            _ => MAX_BINDLESS_CBV_SRV_UAV.saturating_sub(self.cbv_srv_uav.live_count()),
        }
    }

    /// Maximum slots for the given category.
    pub const fn max_slots(category: crate::types::ResourceCategory) -> u32 {
        match category {
            crate::types::ResourceCategory::Sampler => MAX_BINDLESS_SAMPLERS,
            _ => MAX_BINDLESS_CBV_SRV_UAV,
        }
    }
}

bitflags::bitflags! {
    /// Boolean adapter capabilities probed at enumeration.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct AdapterCaps: u8 {
        /// `D3D12_FEATURE_DATA_D3D12_OPTIONS::TiledResourcesTier` >= 1.
        const RESERVED_BUFFERS = 1 << 0;
        /// DXR tier 1.1 (`D3D12_RAYTRACING_TIER_1_1`) — inline ray query.
        const RAY_QUERY = 1 << 1;
        /// DXR tier 1.0+ — ray-tracing pipelines.
        const RAY_TRACING_PIPELINES = 1 << 2;
        /// `D3D12_MESH_SHADER_TIER_1` (amplification shaders ship with it).
        const MESH_SHADERS = 1 << 3;
    }
}

/// Probe result for tiled-buffer / RT / mesh features without creating a full Ngpu device.
#[derive(Clone, Copy, Default)]
pub struct AdapterGpuFeatures {
    pub caps: AdapterCaps,
    pub sample_support: crate::types::SampleSupport,
    /// See [`crate::runtime::RuntimeCapabilities::subgroup_width`].
    pub subgroup_width: Option<u32>,
    /// Raw `D3D12_RAYTRACING_TIER` value (0 = not supported), for diagnostics.
    pub raytracing_tier: i32,
}

impl AdapterGpuFeatures {
    /// DXR acceleration structures are available (ray query or RT pipelines).
    pub fn has_dxr(&self) -> bool {
        self.caps
            .intersects(AdapterCaps::RAY_QUERY | AdapterCaps::RAY_TRACING_PIPELINES)
    }
}

/// Information about a physical DXGI adapter.
///
/// Named `DxgiAdapterInfo` to avoid conflict with `super::AdapterInfo`.
#[derive(Clone)]
pub struct DxgiAdapterInfo {
    pub adapter: Dxgi::IDXGIAdapter1,
    pub desc: Dxgi::DXGI_ADAPTER_DESC1,
    pub adapter_id: u32,
    pub gpu: AdapterGpuFeatures,
}

/// A slot in the compute command allocator pool.
/// An allocator can only be reset after its associated GPU work has completed.
pub struct ComputeAllocatorSlot {
    pub allocator: Direct3D12::ID3D12CommandAllocator,
    /// Fence value when this slot was last used (for reuse detection)
    pub fence_value: u64,
    /// Reusable command list (created on first use, then reset with allocator).
    pub command_list: Option<Direct3D12::ID3D12GraphicsCommandList>,
    /// Allocator and command list were reset on the submission worker and are ready to record.
    pub pre_reset: bool,
    /// Render thread holds this slot open for recording until the matching submit executes.
    pub in_recording: bool,
}

/// Per-context async submission stream (fence, poller, compute allocator pool).
pub struct Dx12SubmissionContext {
    pub device: super::DeviceHandle,
    pub fence: Direct3D12::ID3D12Fence,
    /// This context's own COMPUTE command queue.
    ///
    /// Each context gets its own `ID3D12CommandQueue` (`COMPUTE`) so that an operation on one
    /// context can never block an operation on another: a GPU-side cross-context `Wait`
    /// enqueued on this queue only stalls *this* queue, never a sibling context's queue.
    /// Graphics and present use [`LogicalDevice::command_queue`] (DIRECT).
    pub command_queue: Direct3D12::ID3D12CommandQueue,
    /// Serializes `Wait`/`ExecuteCommandLists`/`Signal` on [`Self::command_queue`] — the queue
    /// is externally synchronized in D3D12 and this context's queue may still be submitted to
    /// from multiple threads concurrently. Scoped per-context (unlike the old device-global
    /// `LogicalDevice::queue_lock`) so contention here never involves other contexts.
    pub queue_lock: Arc<Mutex<()>>,
    /// Last device-global seq value submitted on this context.
    pub last_submitted_seq: Arc<AtomicU64>,
    pub signal_queue: std::sync::Arc<crate::signal::SignalQueue>,
    pub fence_shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub fence_thread: Option<std::thread::JoinHandle<()>>,
    /// Pool of command allocators for non-blocking compute submission on this context.
    pub compute_allocator_pool: Vec<ComputeAllocatorSlot>,
    /// Round-robin start index for compute allocator pool reuse.
    pub allocator_recycle_hint: usize,
    /// Upload belt for `GpuCommand::WriteBuffer` on this context.
    pub staging_belt: super::staging::StagingBelt,
    /// Pool that recycles texture-upload staging buffers across frames on this context.
    pub texture_staging_pool: super::staging::TextureStagingPool,
    /// Per-context deferred deletion queue — resources whose lifetime is bounded by this
    /// context's timeline (dispatch-batch arg buffers). Drained by this context's own
    /// completed fence value.
    pub deletion_queue: DeletionQueue,
    /// Thread-scoped reclamation epoch from [`ContextReclamationScope::set_epoch`].
    pub reclamation_context: Option<(std::thread::ThreadId, u64)>,
    /// Per-context frame-table GPU resources and ring state (bindless slots 0/1).
    pub frame_table: SharedContextFrameTable,
    /// GPU profile readbacks deferred until the context timeline retires each submit TV.
    pub pending_gpu_profiles: Vec<(u64, super::compute::Dx12GpuProfileResources)>,
}

/// Resource pending deferred deletion.
/// Kept alive until the GPU frame that was in-flight at queue time completes.
#[expect(dead_code)]
pub enum PendingDeletion {
    Buffer {
        buffer_handle: BufferHandle,
        resource: Direct3D12::ID3D12Resource,
        upload_buffer: Option<Direct3D12::ID3D12Resource>,
        coherent_readback: Option<Direct3D12::ID3D12Resource>,
        /// Reserved-buffer tile map when [`super::buffer::BufferState::is_reserved`].
        reserved_tiles: Option<Vec<Option<(Direct3D12::ID3D12Heap, u64)>>>,
    },
    /// Old GPU allocations after an in-place buffer resize; logical handle and heap slots stay live.
    ReplacedBufferGpu {
        resource: Direct3D12::ID3D12Resource,
        upload_buffer: Option<Direct3D12::ID3D12Resource>,
        coherent_readback: Option<Direct3D12::ID3D12Resource>,
    },
    /// Previous reserved buffer after migration to committed storage — unmap tiles then drop.
    ReplacedReservedBufferGpu {
        resource: Direct3D12::ID3D12Resource,
        tiles: Vec<Option<(Direct3D12::ID3D12Heap, u64)>>,
        upload_buffer: Option<Direct3D12::ID3D12Resource>,
        coherent_readback: Option<Direct3D12::ID3D12Resource>,
    },
    /// A buffer view whose D3D12 resource belongs to the parent; only the
    /// bindless descriptor slots need deregistration.
    BufferView { buffer_handle: BufferHandle },
    Texture {
        texture_handle: TextureHandle,
        resource: Direct3D12::ID3D12Resource,
        /// Heap slot returned to [`LogicalDevice::texture_heaps`] after `resource` is released.
        heap_slot: Option<crate::backend::slot_heaps::Slot>,
    },
    /// An ad-hoc GPU resource (e.g. a `DispatchBatch` argument buffer) that is not
    /// tracked in any resource map.  Dropping it releases the COM reference and
    /// frees the GPU memory once the fence is met.
    StandaloneResource(Direct3D12::ID3D12Resource),
    Accel {
        accel_handle: AccelerationStructureHandle,
        resource: Direct3D12::ID3D12Resource,
        scratch: Direct3D12::ID3D12Resource,
    },
}

/// Identifies which descriptor heap owns a deferred slot reclamation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeferredSlot {
    /// Slot in the shared CBV/SRV/UAV heap (buffers and textures).
    CbvSrvUav(u32),
    /// Slot in the separate sampler heap.
    Sampler(u32),
}

/// One deferred descriptor-slot reclamation.
/// Ready when every `(context, required_seq)` pair has retired.
pub struct PendingSlotReclamation {
    pub slot: DeferredSlot,
    /// `(context_handle, min_seq_that_must_retire)`
    pub requirements: Vec<(super::ContextHandle, u64)>,
}

/// GPU buffer resources held until bindless slot requirements retire.
pub struct PendingBufferGpuRelease {
    pub requirements: Vec<(super::ContextHandle, u64)>,
    pub resource: Direct3D12::ID3D12Resource,
    pub upload_buffer: Option<Direct3D12::ID3D12Resource>,
    pub coherent_readback: Option<Direct3D12::ID3D12Resource>,
    pub reserved_tiles: Option<Vec<Option<(Direct3D12::ID3D12Heap, u64)>>>,
}

/// Per-context fence + last-submitted seq shared with [`Dx12SubmissionContext`].
pub type ContextFenceEntry = (DeviceHandle, Direct3D12::ID3D12Fence, Arc<AtomicU64>);

pub type SharedContextFences =
    Arc<std::sync::RwLock<HashMap<super::ContextHandle, ContextFenceEntry>>>;

fn slot_requirements_met(
    requirements: &[(super::ContextHandle, u64)],
    context_fences: &HashMap<super::ContextHandle, ContextFenceEntry>,
) -> bool {
    requirements.iter().all(|(ctx_id, required_seq)| {
        context_fences
            .get(ctx_id)
            .is_none_or(|(_, fence, _)| unsafe { fence.GetCompletedValue() >= *required_seq })
    })
}

/// Runtime-global deletions with no recorded cross-context bindless requirements may still be
/// referenced by command lists on other live contexts. Only drain those once every
/// context fence is gone (teardown / last-context destroy).
fn device_deletion_requirements_met(
    requirements: &[(super::ContextHandle, u64)],
    context_fences: &HashMap<super::ContextHandle, ContextFenceEntry>,
) -> bool {
    if requirements.is_empty() {
        return context_fences.is_empty();
    }
    slot_requirements_met(requirements, context_fences)
}

/// Deferred deletion queue for a DX12 device.
pub struct DeletionQueue {
    inner: super::super::shared::DeferredQueue<u64, PendingDeletion>,
}

impl DeletionQueue {
    pub const fn new() -> Self {
        Self {
            inner: super::super::shared::DeferredQueue::new(),
        }
    }

    pub fn queue(&mut self, fence_value: u64, resource: PendingDeletion) {
        self.inner.push(fence_value, resource);
    }

    pub(crate) fn drain_up_to_completed(&mut self, completed: u64) -> Vec<PendingDeletion> {
        self.inner.drain_up_to(completed)
    }

    pub(crate) fn drain_everything(&mut self) -> Vec<PendingDeletion> {
        self.inner.flush_all().collect()
    }

    pub(crate) const fn pending_len(&self) -> usize {
        self.inner.len()
    }
}

/// Runtime-level deferred deletion queue for resources whose destroy could touch more than
/// one context (bindless-registry-tracked buffers/textures/views).
///
/// Per-context [`DeletionQueue`] entries are drained against that same context's own fence,
/// which stays correct even though contexts no longer share a value space. This queue's
/// entries have no single owning context (or may have been read by several), so they are
/// keyed by a `(ContextHandle, min_seq)` requirement snapshot — the same shape already used
/// for [`PendingSlotReclamation`]/[`PendingBufferGpuRelease`] — and only drained once every
/// listed context's own fence has retired its recorded value.
pub struct DeviceDeletionQueue {
    inner: super::super::shared::DeferredQueue<Vec<(super::ContextHandle, u64)>, PendingDeletion>,
}

impl DeviceDeletionQueue {
    pub const fn new() -> Self {
        Self {
            inner: super::super::shared::DeferredQueue::new(),
        }
    }

    pub fn queue(
        &mut self,
        requirements: Vec<(super::ContextHandle, u64)>,
        resource: PendingDeletion,
    ) {
        self.inner.push(requirements, resource);
    }

    /// Drain ready entries, preserving each entry's requirement snapshot so GPU release
    /// can reuse it (instead of re-snapshotting `slot_last_seen`, which misses non-bindless
    /// uses such as `CopyBuffer`).
    pub(crate) fn drain_ready(
        &mut self,
        context_fences: &HashMap<super::ContextHandle, ContextFenceEntry>,
    ) -> Vec<(Vec<(super::ContextHandle, u64)>, PendingDeletion)> {
        self.inner
            .drain_where_with_keys(|reqs| device_deletion_requirements_met(reqs, context_fences))
    }

    pub(crate) fn drain_everything(
        &mut self,
    ) -> Vec<(Vec<(super::ContextHandle, u64)>, PendingDeletion)> {
        self.inner.drain_where_with_keys(|_| true)
    }

    pub(crate) const fn pending_len(&self) -> usize {
        self.inner.len()
    }
}

/// Runtime-shared descriptor registry.
///
/// Contains the irreducible shared state for bindless slot allocation: the
/// `ResourceRegistry` (descriptor slot allocator), the per-context
/// `slot_last_seen` reference table, and the `pending_slot_reclamations`
/// list.  Wrapped in `Arc<Mutex<>>` on `LogicalDevice` so that future phases
/// can lock it independently of the global backend mutex.
pub struct DescriptorRegistry {
    /// Registry tracking resource offsets in descriptor heaps.
    pub resource_registry: Arc<ResourceRegistry>,
    /// Maps bindless slot → per-context last-submitted seq that referenced it.
    /// Updated at every submit. Entry removed when the slot is queued for reclamation.
    pub slot_last_seen: FxHashMap<DeferredSlot, SmallContextMap<u64>>,
    /// Slots waiting for referencing contexts to retire before returning to the free list.
    pub pending_slot_reclamations: Vec<PendingSlotReclamation>,
}

impl DescriptorRegistry {
    pub(crate) fn new(resource_registry: Arc<ResourceRegistry>) -> Self {
        Self {
            resource_registry,
            slot_last_seen: FxHashMap::default(),
            pending_slot_reclamations: Vec::new(),
        }
    }

    /// Record that `ctx` submitted `seq` referencing each bindless slot in `slots`.
    pub(crate) fn record_slot_usage(
        &mut self,
        ctx: super::ContextHandle,
        seq: u64,
        slots: impl IntoIterator<Item = DeferredSlot>,
    ) {
        for slot in slots {
            self.slot_last_seen
                .entry(slot)
                .or_default()
                .mark_max(ctx, seq);
        }
    }

    /// Queue a slot for deferred reclamation once all referencing contexts retire.
    pub(crate) fn queue_slot_reclamation(&mut self, slot: DeferredSlot) {
        let requirements: Vec<_> = self
            .slot_last_seen
            .remove(&slot)
            .map_or_default(|m| m.iter().collect());
        self.pending_slot_reclamations
            .push(PendingSlotReclamation { slot, requirements });
    }

    /// Reclaim all descriptor slots for a destroyed buffer handle.
    pub(crate) fn reclaim_buffer_slots(&mut self, handle: BufferHandle) {
        let slots = self.resource_registry.extract_buffer_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(DeferredSlot::CbvSrvUav(slot));
        }
    }

    /// Reclaim all descriptor slots for a destroyed texture handle.
    pub(crate) fn reclaim_texture_slots(&mut self, handle: TextureHandle) {
        let slots = self.resource_registry.extract_texture_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(DeferredSlot::CbvSrvUav(slot));
        }
    }

    /// Reclaim all descriptor slots for a destroyed sampler handle.
    pub(crate) fn reclaim_sampler_slots(&mut self, handle: SamplerHandle) {
        let slots = self.resource_registry.extract_sampler_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(slot);
        }
    }

    pub(crate) fn reclaim_accel_slots(&mut self, handle: AccelerationStructureHandle) {
        let slots = self.resource_registry.extract_accel_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(DeferredSlot::CbvSrvUav(slot));
        }
    }

    pub(crate) fn accel_slot_keys(&self, handle: AccelerationStructureHandle) -> Vec<DeferredSlot> {
        self.resource_registry
            .accel_offset(handle)
            .map_or_default(|offset| vec![DeferredSlot::CbvSrvUav(offset)])
    }

    pub(crate) fn bindless_retirement_requirements_for_accel(
        &self,
        handle: AccelerationStructureHandle,
        base: Vec<(super::ContextHandle, u64)>,
    ) -> Vec<(super::ContextHandle, u64)> {
        let slots: Vec<u32> = self
            .accel_slot_keys(handle)
            .into_iter()
            .filter_map(|s| match s {
                DeferredSlot::CbvSrvUav(offset) => Some(offset),
                DeferredSlot::Sampler(_) => None,
            })
            .collect();
        self.merge_slot_requirements(&slots, base)
    }

    /// Return pending slots to the free list once every referencing context has retired.
    ///
    /// Takes the per-state `context_fences` index (not the full context map) so this
    /// method can be called while holding the descriptors lock without risking a lock-ordering
    /// deadlock with per-context `Mutex<Dx12SubmissionContext>`.
    pub(crate) fn drain_ready_slot_reclamations(
        &mut self,
        context_fences: &HashMap<ContextHandle, ContextFenceEntry>,
    ) {
        for entry in self.pending_slot_reclamations.extract_if(.., |entry| {
            device_deletion_requirements_met(&entry.requirements, context_fences)
        }) {
            self.resource_registry.free_deferred_slot(entry.slot);
        }
    }

    /// Per-context requirements that must retire before a buffer's GPU resource can be
    /// released: `base` (the destroying context's own barrier, or a snapshot across every
    /// live context when the destroy could not be attributed to one) merged with every live
    /// `slot_last_seen` entry for this buffer's bindless slots, so cross-context shader
    /// access and non-bindless GPU uses (copies) cannot outlive the D3D12 resource.
    ///
    /// Returns per-context pairs rather than a single folded fence value: contexts do not
    /// share a value space, so maxing raw counter values from different contexts together
    /// would be meaningless.
    pub(crate) fn bindless_retirement_requirements_for_buffer(
        &self,
        handle: BufferHandle,
        base: Vec<(super::ContextHandle, u64)>,
    ) -> Vec<(super::ContextHandle, u64)> {
        let slots = self.resource_registry.buffer_slot_keys(handle);
        self.merge_slot_requirements(&slots, base)
    }

    /// Same as [`Self::bindless_retirement_requirements_for_buffer`] but for a texture handle.
    pub(crate) fn bindless_retirement_requirements_for_texture(
        &self,
        handle: TextureHandle,
        base: Vec<(super::ContextHandle, u64)>,
    ) -> Vec<(super::ContextHandle, u64)> {
        let slots = self.resource_registry.texture_slot_keys(handle);
        self.merge_slot_requirements(&slots, base)
    }

    fn merge_slot_requirements(
        &self,
        slots: &[u32],
        base: Vec<(super::ContextHandle, u64)>,
    ) -> Vec<(super::ContextHandle, u64)> {
        let mut merged: HashMap<super::ContextHandle, u64> = base.into_iter().collect();
        for &slot in slots {
            if let Some(map) = self.slot_last_seen.get(&DeferredSlot::CbvSrvUav(slot)) {
                for (ctx, seq) in map.iter() {
                    merged
                        .entry(ctx)
                        .and_modify(|v| *v = (*v).max(seq))
                        .or_insert(seq);
                }
            }
        }
        merged.into_iter().collect()
    }
}

/// Cached PSO blobs and disk-dirty flag for a logical device.
///
/// Wrapped in `Arc<RwLock<>>` on `LogicalDevice` so that PSO creation (which
/// is write-rare after warmup) does not need the global backend lock.
pub struct PsoCache {
    /// Cached graphics PSO blobs from `ID3D12PipelineState::GetCachedBlob`.
    pub graphics_blobs: HashMap<u64, Vec<u8>>,
    /// Cached compute PSO blobs.
    pub compute_blobs: HashMap<u64, Vec<u8>>,
    /// `true` if either blob map changed since loading from the disk file.
    pub dirty: bool,
    /// DXGI UMD version (`IDXGIAdapter::CheckInterfaceSupport`) for this device.
    pub driver_version: u64,
    pub vendor_id: u32,
    pub device_id: u32,
    /// Set once a live blob's driver stamp has been applied to both maps.
    pub driver_stamp_aligned: bool,
}

impl PsoCache {
    pub(crate) const fn new(
        graphics_blobs: HashMap<u64, Vec<u8>>,
        compute_blobs: HashMap<u64, Vec<u8>>,
        driver_version: u64,
        vendor_id: u32,
        device_id: u32,
    ) -> Self {
        Self {
            graphics_blobs,
            compute_blobs,
            dirty: false,
            driver_version,
            vendor_id,
            device_id,
            driver_stamp_aligned: false,
        }
    }
}

/// Reusable DIRECT command allocator/list for render partitions on the device queue.
pub struct DeviceDirectSlot {
    pub allocator: Direct3D12::ID3D12CommandAllocator,
    pub command_list: Direct3D12::ID3D12GraphicsCommandList,
    pub fence_value: u64,
}

/// A logical D3D12 device with associated resources.
#[expect(dead_code)]
pub struct LogicalDevice {
    pub device: Direct3D12::ID3D12Device10,
    pub adapter_id: u32,
    pub command_queue: Direct3D12::ID3D12CommandQueue,
    /// Legacy single allocator for non-compute paths (e.g. render target). Compute uses the pool.
    pub command_allocator: Direct3D12::ID3D12CommandAllocator,
    pub rtv_heap: Direct3D12::ID3D12DescriptorHeap,
    pub rtv_descriptor_size: u32,
    pub dsv_heap: Direct3D12::ID3D12DescriptorHeap,
    pub dsv_descriptor_size: u32,
    /// Slot allocator of [`Self::rtv_heap`] and [`Self::dsv_heap`].
    ///
    /// Lock order: leaf lock. No other lock is taken while it is held.
    pub(super) rtv_dsv: Mutex<RtvDsvSlots>,
    pub cbv_srv_uav_heap: Direct3D12::ID3D12DescriptorHeap,
    pub cbv_srv_uav_descriptor_size: u32,
    pub sampler_heap: Direct3D12::ID3D12DescriptorHeap,
    pub sampler_descriptor_size: u32,
    /// Runtime fence for synchronous Signal+wait paths only (not per-submit timeline).
    pub fence: Direct3D12::ID3D12Fence,
    /// Runtime-global submission sequence (shared value space; contexts signal their own fences).
    pub timeline_next: Arc<AtomicU64>,
    /// Minimum completed horizon after a context is destroyed (never lowers `device_retired`).
    pub retired_floor: AtomicU64,

    /// `true` when adapter reports tiled resources tier >= 1 (buffer reserved resources).
    pub supports_reserved_buffers: bool,
    pub tile_heap_pool: Mutex<Option<super::tiles::TileHeapPool>>,
    /// Size-class heap blocks holding the device's placed textures.
    pub texture_heaps: super::texture_heap::TextureHeaps,
    /// Shared root signature for all bindless pipelines (graphics and compute)
    pub bindless_root_signature: Option<Direct3D12::ID3D12RootSignature>,
    /// Command signature for indirect compute dispatch (`ExecuteIndirect`, dispatch-only)
    pub compute_dispatch_indirect_signature: Option<Direct3D12::ID3D12CommandSignature>,
    /// Command signature for batched dispatch: sets push constants then dispatches.
    /// Each argument entry contains `[PushLayout (TOTAL_PUSH_BYTES)] [wg_x] [wg_y] [wg_z]`.
    /// Requires the shared `bindless_root_signature` to be non-None.
    pub compute_batch_dispatch_signature: Option<Direct3D12::ID3D12CommandSignature>,
    /// Runtime-lifetime zero-filled UPLOAD-heap buffer used as the source for
    /// `CopyBufferRegion` clears. One buffer per device; clears of any size are
    /// handled by chunking `CopyBufferRegion` calls. Using a copy instead of
    /// `ClearUnorderedAccessViewUint` avoids the shared-descriptor aliasing hazard
    /// that caused silent corruption on WARP when multiple buffers were cleared in
    /// the same wave (all clears rewrote the same single-slot descriptor heap).
    pub zero_buffer: Direct3D12::ID3D12Resource,
    /// Deferred deletion queue — resources are dropped only after every context listed in
    /// their requirement snapshot has retired. Used for buffer/texture destroys that could
    /// touch more than one context (see [`DeviceDeletionQueue`]).
    pub deletion_queue: Mutex<DeviceDeletionQueue>,
    /// Buffer GPU memory held until bindless slot `slot_last_seen` requirements retire.
    pub pending_buffer_gpu_releases: Mutex<Vec<PendingBufferGpuRelease>>,
    /// Shared with [`Dx12State::device_removed`] — first `u64::MAX` fence triggers DRED once.
    pub device_removed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Descriptor registry: `ResourceRegistry` + slot reference-tracking.
    /// `Arc` so Phase 5 can clone it out of `LogicalDevice` before dropping the
    /// global backend lock.
    pub descriptors: Arc<Mutex<DescriptorRegistry>>,
    /// Sharded bindless slot registry, shared with [`DescriptorRegistry`].
    /// Registration paths use it directly and never take [`Self::descriptors`].
    pub resource_registry: Arc<ResourceRegistry>,
    /// Cached PSO blobs (graphics + compute) and disk-dirty flag.
    /// `RwLock` because reads dominate after warmup; `Arc` for Phase 5 cloning.
    pub pso_cache: Arc<RwLock<PsoCache>>,
    /// Serialises all `ExecuteCommandLists` + `Signal` pairs on this device's queue.
    ///
    /// D3D12 marks the command queue as externally synchronized for concurrent submits.
    /// Phase 5 lock-free submit clones this `Arc` and holds it only across the GPU
    /// enqueue, matching Vulkan's `queue_lock` and Metal's present/compute pairing.
    pub queue_lock: Arc<Mutex<()>>,
    /// Last device-queue submission seq (signals [`Self::fence`]).
    pub device_last_submitted_seq: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Pool for render-partition recording on the device DIRECT queue (compute style).
    pub device_direct_pool: std::sync::Mutex<Vec<DeviceDirectSlot>>,
    /// Frame table for legacy `render_to_target` (no submission context).
    pub legacy_frame_table: Mutex<Option<SharedContextFrameTable>>,
    /// Async FIFO worker for `ExecuteCommandLists` + `Signal` (render thread enqueues, worker runs).
    pub submission_worker: std::sync::Arc<super::super::submission_worker::SubmissionWorker>,
}

/// Shared logical device handle — cloned out of `Dx12State` before dropping the global lock.
pub type SharedLogicalDevice = Arc<LogicalDevice>;

/// Shared submission context handle — allows cloning a context reference out of `Dx12State`
/// before dropping the global backend lock, enabling fine-grained per-context locking.
pub type SharedSubmissionContext = Arc<Mutex<Dx12SubmissionContext>>;

/// Live contexts keyed by handle — `Arc<RwLock<>>` so submit sessions can scan
/// contexts without the global backend mutex.
pub type SharedContextMap =
    Arc<std::sync::RwLock<HashMap<super::ContextHandle, SharedSubmissionContext>>>;

/// Per-context frame-table GPU state — cloned into submit sessions at context creation.
pub type SharedContextFrameTable = Arc<super::frame_table::ContextFrameTable>;

impl LogicalDevice {
    /// Allocate one RTV slot, reusing recycled slots first.
    pub(crate) fn alloc_rtv_slot(&self) -> anyhow::Result<u32> {
        self.rtv_dsv.lock_unpoisoned().rtv.alloc().ok_or_else(|| {
            anyhow::anyhow!(
                "DX12 RTV descriptor heap exhausted ({RTV_DSV_HEAP_CAPACITY} slots); \
                 offscreen RenderTargets were likely dropped without destroy_render_target"
            )
        })
    }

    /// Allocate one DSV slot, reusing recycled slots first.
    pub(crate) fn alloc_dsv_slot(&self) -> anyhow::Result<u32> {
        self.rtv_dsv.lock_unpoisoned().dsv.alloc().ok_or_else(|| {
            anyhow::anyhow!("DX12 DSV descriptor heap exhausted ({RTV_DSV_HEAP_CAPACITY} slots)")
        })
    }

    pub(crate) fn free_rtv_slots(&self, slots: impl IntoIterator<Item = u32>) {
        self.rtv_dsv.lock_unpoisoned().rtv.free.extend(slots);
    }

    pub(crate) fn free_dsv_slot(&self, slot: u32) {
        self.rtv_dsv.lock_unpoisoned().dsv.free.push(slot);
    }

    pub(crate) fn process_deletion_queue_up_to(&self, context_fences: &SharedContextFences) {
        let batch = {
            let fences = context_fences.read_unpoisoned();
            self.deletion_queue.lock_unpoisoned().drain_ready(&fences)
        };

        if !batch.is_empty() {
            let descriptors_arc = Arc::clone(&self.descriptors);
            let mut registry = descriptors_arc.lock_unpoisoned();
            for (requirements, resource) in batch {
                destroy_pending_deletion(self, &mut registry, resource, requirements);
            }
        }

        let ready = {
            let fences = context_fences.read_unpoisoned();
            self.take_ready_buffer_gpu_releases(&fences)
        };
        for entry in ready {
            release_buffer_gpu_resources(self, entry);
        }
    }

    /// Collect deferred buffer GPU releases whose requirements have retired.
    /// Caller must release the `context_fences` read lock before calling
    /// [`release_buffer_gpu_resources`] (reserved-tile path may block).
    pub(crate) fn take_ready_buffer_gpu_releases(
        &self,
        context_fences: &HashMap<super::ContextHandle, ContextFenceEntry>,
    ) -> Vec<PendingBufferGpuRelease> {
        let mut pending = self.pending_buffer_gpu_releases.lock_unpoisoned();
        let ready: Vec<_> = pending
            .extract_if(.., |release| {
                device_deletion_requirements_met(&release.requirements, context_fences)
            })
            .collect();
        drop(pending);
        ready
    }

    /// Drop deferred buffer GPU memory once every referencing context has retired.
    pub(crate) fn drain_pending_buffer_gpu_releases(
        &self,
        context_fences: &HashMap<super::ContextHandle, ContextFenceEntry>,
    ) {
        let ready = self.take_ready_buffer_gpu_releases(context_fences);
        for entry in ready {
            release_buffer_gpu_resources(self, entry);
        }
    }

    pub(crate) fn flush_deletion_queue(
        &self,
        context_fences: &HashMap<super::ContextHandle, ContextFenceEntry>,
    ) {
        let batch = self.deletion_queue.lock_unpoisoned().drain_everything();
        if !batch.is_empty() {
            let descriptors_arc = Arc::clone(&self.descriptors);
            let mut registry = descriptors_arc.lock_unpoisoned();
            for (requirements, resource) in batch {
                destroy_pending_deletion(self, &mut registry, resource, requirements);
            }
        }
        self.drain_pending_buffer_gpu_releases(context_fences);
    }
}

/// Release GPU buffer memory after its retirement requirements have already been observed
/// as met. Ordinary buffers drop immediately (no new Signal). Reserved/tiled buffers still
/// need a queue flush after unmap before `Release`, or the driver can remove the device.
fn release_buffer_gpu_resources(ld: &LogicalDevice, entry: PendingBufferGpuRelease) {
    let PendingBufferGpuRelease {
        requirements: _,
        resource,
        upload_buffer,
        coherent_readback,
        reserved_tiles,
        ..
    } = entry;
    if let Some(tiles) = reserved_tiles {
        {
            let mut pool = ld.tile_heap_pool.lock_unpoisoned();
            super::tiles::teardown_reserved_mappings(
                &ld.command_queue,
                &mut pool,
                &resource,
                &tiles,
            );
        }
        let fv = ld.timeline_next.fetch_add(1, Ordering::Relaxed);
        let signaled = super::utils::with_queue_lock(ld, || {
            unsafe { ld.command_queue.Signal(&ld.fence, fv) }.map_err(|e| {
                anyhow::anyhow!("Failed to signal device fence for reserved buffer deletion: {e:?}")
            })
        });
        if signaled.is_ok() {
            let _ = super::utils::wait_for_fence_on_device(&ld.fence, fv, Some(ld));
        }
    }
    drop(resource);
    drop(upload_buffer);
    drop(coherent_readback);
}

/// Process a drained pending deletion.
///
/// `queue_requirements` is the requirement set that gated the deletion-queue entry
/// (device-global: destroy/resize attribution + `slot_last_seen`; per-context: empty —
/// already gated on that context's fence). For [`PendingDeletion::Buffer`], this set is
/// propagated into [`PendingBufferGpuRelease`] so GPU free does not re-snapshot
/// `slot_last_seen` alone (which misses non-bindless uses such as `CopyBuffer`).
pub fn destroy_pending_deletion(
    ld: &LogicalDevice,
    registry: &mut DescriptorRegistry,
    resource: PendingDeletion,
    queue_requirements: Vec<(super::ContextHandle, u64)>,
) {
    match resource {
        PendingDeletion::Buffer {
            buffer_handle,
            resource,
            upload_buffer,
            coherent_readback,
            reserved_tiles,
        } => {
            registry.reclaim_buffer_slots(buffer_handle);
            let release = PendingBufferGpuRelease {
                requirements: queue_requirements,
                resource,
                upload_buffer,
                coherent_readback,
                reserved_tiles,
            };
            ld.pending_buffer_gpu_releases
                .lock_unpoisoned()
                .push(release);
        }
        PendingDeletion::BufferView { buffer_handle } => {
            registry.reclaim_buffer_slots(buffer_handle);
        }
        PendingDeletion::ReplacedBufferGpu {
            resource,
            upload_buffer,
            coherent_readback,
        } => {
            let _ = queue_requirements;
            drop(resource);
            drop(upload_buffer);
            drop(coherent_readback);
        }
        PendingDeletion::ReplacedReservedBufferGpu {
            resource,
            tiles,
            upload_buffer,
            coherent_readback,
        } => {
            let _ = queue_requirements;
            {
                let mut pool = ld.tile_heap_pool.lock_unpoisoned();
                super::tiles::teardown_reserved_mappings(
                    &ld.command_queue,
                    &mut pool,
                    &resource,
                    &tiles,
                );
            }
            let fv = ld.timeline_next.fetch_add(1, Ordering::Relaxed);
            let signaled = super::utils::with_queue_lock(ld, || {
                unsafe { ld.command_queue.Signal(&ld.fence, fv) }.map_err(|e| {
                    anyhow::anyhow!("Failed to signal device fence for buffer deletion: {e:?}")
                })
            });
            if signaled.is_ok() {
                let _ = super::utils::wait_for_fence(&ld.fence, fv);
            }
            drop(resource);
            drop(upload_buffer);
            drop(coherent_readback);
        }
        PendingDeletion::Texture {
            texture_handle,
            resource,
            heap_slot,
        } => {
            let _ = queue_requirements;
            registry.reclaim_texture_slots(texture_handle);
            drop(resource);
            ld.texture_heaps.release(heap_slot);
        }
        PendingDeletion::StandaloneResource(resource) => {
            let _ = queue_requirements;
            drop(resource);
        }
        PendingDeletion::Accel {
            accel_handle,
            resource,
            scratch,
        } => {
            let _ = queue_requirements;
            registry.reclaim_accel_slots(accel_handle);
            drop(resource);
            drop(scratch);
        }
    }
}

/// GPU buffer state.
#[derive(Clone)]
#[expect(dead_code)]
pub struct BufferState {
    pub device_handle: DeviceHandle,
    pub resource: Direct3D12::ID3D12Resource,
    /// Logical byte size (descriptor element counts, bounds).
    pub size: u64,
    /// Committed resource width in bytes (`>= size`).
    pub allocation_size: u64,
    /// Primary descriptor heap offset for bindless access (UAV for storage, CBV for uniform)
    pub bindless_offset: Option<u32>,
    /// Secondary SRV descriptor offset for storage buffers (for read-only graphics access)
    pub bindless_srv_offset: Option<u32>,
    /// Upload buffer for DEFAULT heap resources (lazy-created on first CPU write)
    pub upload_buffer: Option<Direct3D12::ID3D12Resource>,
    /// `StructuredBuffer` element stride (for UAV clear rect calculations)
    pub element_stride: Option<u32>,
    /// Direct3D 12: paired READBACK resource for [`crate::types::BufferFlags::CPU_READABLE`]
    /// storage buffers.
    pub coherent_readback: Option<Direct3D12::ID3D12Resource>,
    /// Persistent map of `coherent_readback` (see above).
    /// Persistent `Map` result address for the readback resource (`usize` for `Send`/`Sync`).
    pub coherent_readback_mapped: Option<usize>,
    /// Persistent map of the paired UPLOAD heap for [`crate::types::BufferFlags::CPU_WRITABLE`].
    pub cpu_writable_upload_mapped: Option<usize>,
    /// Creation-time flags.
    pub flags: crate::types::BufferFlags,
    /// Storage / view / placed / reserved / staging markers.
    pub traits: BufferTraits,
    /// Parent buffer handle when [`Self::is_view`]; [`None`] for root buffers.
    pub parent_for_view: Option<BufferHandle>,
    /// Byte offset into the parent for views; [`None`] for root buffers.
    pub view_byte_offset: Option<u64>,
    pub tile_byte_size: u32,
    pub reserved_tiles: Vec<Option<(Direct3D12::ID3D12Heap, u64)>>,
    pub texture_copy_footprint: Option<crate::backend::TextureCopyFootprint>,
}

bitflags::bitflags! {
    /// Boolean properties of a [`BufferState`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct BufferTraits: u8 {
        /// Storage buffer (uses UAV instead of CBV/SRV).
        const STORAGE = 1 << 0;
        /// View into another buffer — the resource is not freed on destroy.
        const VIEW = 1 << 1;
        /// Created with [`crate::backend::GpuBackendMut::place_buffer_in_transient_heap`] (placed resource).
        const TRANSIENT_PLACED = 1 << 2;
        /// Built with [`ID3D12Device::CreateReservedResource`] + tile mappings.
        const RESERVED = 1 << 3;
        /// Grant-read staging buffer (READBACK heap, persistently mapped; no bindless slot).
        const WITHDRAW_STAGING = 1 << 4;
    }
}

impl BufferState {
    /// Storage buffer (UAV) rather than CBV/SRV.
    pub const fn is_storage(&self) -> bool {
        self.traits.contains(BufferTraits::STORAGE)
    }

    /// Grant-read staging buffer.
    pub const fn is_withdraw_staging(&self) -> bool {
        self.traits.contains(BufferTraits::WITHDRAW_STAGING)
    }
}

/// Shader module state with cached compiled bytecode.
pub struct ShaderState {
    pub device_handle: DeviceHandle,
    pub slang_source: String,
    /// Search paths for Slang module resolution
    pub search_paths: Vec<String>,
    /// Extra preprocessor defines (e.g. msaa, msaa8)
    pub defines: Vec<(String, String)>,
    /// Per-shader Slang optimization level
    pub optimization_level: crate::types::OptimizationLevel,
    /// Cached compiled vertex shader bytecode
    pub vertex_bytecode: Option<Vec<u8>>,
    /// Cached compiled fragment shader bytecode
    pub fragment_bytecode: Option<Vec<u8>>,
    /// Cached compiled compute shader bytecode
    pub compute_bytecode: Option<Vec<u8>>,
    /// Cached bytecode for ray-tracing / mesh / amplification stages.
    pub extra_bytecode: HashMap<crate::slang::SlangStage, Vec<u8>>,
    /// Reflection data for bindless rendering (`ParameterBlock` layouts)
    pub reflection: Option<crate::slang::ShaderReflection>,
    /// Pending struct layout validation on first stage compile; cleared after success.
    pub layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    /// Per-stage local-name → pipeline-slot remaps for graphics linking.
    pub stage_slot_remaps: HashMap<crate::slang::SlangStage, HashMap<String, u32>>,
    /// Bytecode compiled with a non-identity slot remap, keyed by (stage as u32, fingerprint).
    pub remapped_bytecode: HashMap<(u32, u64), Vec<u8>>,
}

/// Graphics pipeline state.
#[expect(dead_code)]
pub struct PipelineState {
    pub device_handle: DeviceHandle,
    pub pso: Direct3D12::ID3D12PipelineState,
    pub root_signature: Direct3D12::ID3D12RootSignature,
    /// Vertex buffer stride from vertex layout
    pub vertex_stride: u32,
    /// Primitive topology for `IASetPrimitiveTopology`
    pub topology: crate::types::PrimitiveTopology,
    /// `ParameterBlock` layouts from shader reflection (for bindless rendering)
    pub parameter_block_layouts: Vec<crate::slang::ParameterBlockLayout>,
    /// Per push-constant slot category expectations from shader analysis.
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    /// Per push-constant slot SRV/UAV expectations from shader analysis (DX12).
    pub push_constant_slot_kinds: Vec<Option<crate::types::BindlessSlotKind>>,
    /// Per push-constant slot expected element stride (bytes) from reflection.
    pub binding_element_strides: Vec<Option<u32>>,
    /// Human-readable identifier used in category-mismatch error messages.
    pub shader_debug_name: String,
    /// True when this PSO is mesh (+ optional amplification) rather than VS/PS.
    pub is_mesh: bool,
}

/// Compute pipeline state.
#[expect(dead_code)]
pub struct ComputePipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline_state: Direct3D12::ID3D12PipelineState,
    pub root_signature: Direct3D12::ID3D12RootSignature,
    /// `ParameterBlock` layouts from shader reflection (for bindless rendering)
    pub parameter_block_layouts: Vec<crate::slang::ParameterBlockLayout>,
    /// Per push-constant slot category expectations from shader analysis.
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    /// Per push-constant slot SRV/UAV expectations from shader analysis (DX12).
    pub push_constant_slot_kinds: Vec<Option<crate::types::BindlessSlotKind>>,
    /// Per push-constant slot expected element stride (bytes) from reflection.
    pub binding_element_strides: Vec<Option<u32>>,
    /// Human-readable identifier used in category-mismatch error messages.
    pub shader_debug_name: String,
}

/// DXR state object + GPU shader-binding table.
#[expect(dead_code)]
pub struct RayTracingPipelineState {
    pub device_handle: DeviceHandle,
    pub state_object: Direct3D12::ID3D12StateObject,
    pub root_signature: Direct3D12::ID3D12RootSignature,
    pub sbt: Direct3D12::ID3D12Resource,
    pub raygen_va: u64,
    pub raygen_size: u64,
    pub miss_va: u64,
    pub miss_size: u64,
    pub miss_stride: u64,
    pub hit_va: u64,
    pub hit_size: u64,
    pub hit_stride: u64,
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    pub push_constant_slot_kinds: Vec<Option<crate::types::BindlessSlotKind>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
}

/// GPU render target state.
#[expect(dead_code)]
pub struct RenderTargetState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    /// Color attachments as sampled textures in the texture table, in attachment order.
    /// Owned by this render target; destroyed with it.
    pub colors: Vec<TextureHandle>,
    /// RTV descriptor heap offsets, one per color attachment.
    pub rtv_offsets: Vec<u32>,
    /// Multisampled resources bound to the RTVs and resolved to `colors`; empty without MSAA.
    /// They rest in the `COMMON` layout between passes.
    pub msaa: Vec<Direct3D12::ID3D12Resource>,
    /// Depth buffer (optional)
    pub depth_format: Option<DepthFormat>,
    pub depth_texture: Option<Direct3D12::ID3D12Resource>,
    pub dsv_offset: Option<u32>,
    /// Layout the depth buffer rests in between passes, as the raw
    /// `D3D12_BARRIER_LAYOUT` value. Starts at `COMMON` (its creation state,
    /// contents undefined); a recorded pass leaves it in
    /// `DEPTH_STENCIL_WRITE`, and the graph path then moves it to
    /// `DEPTH_STENCIL_READ`. Atomic because recording updates it while
    /// holding only a read lock on the render-target table.
    pub depth_last_layout: AtomicI32,
    /// Command list for rendering
    pub command_list: Direct3D12::ID3D12GraphicsCommandList7,
}

impl RenderTargetState {
    /// Layout the depth buffer currently rests in (see
    /// [`Self::depth_last_layout`]).
    pub fn depth_layout(&self) -> Direct3D12::D3D12_BARRIER_LAYOUT {
        Direct3D12::D3D12_BARRIER_LAYOUT(self.depth_last_layout.load(Ordering::Relaxed))
    }

    /// Record the layout a just-recorded barrier leaves the depth buffer in.
    pub fn set_depth_layout(&self, layout: Direct3D12::D3D12_BARRIER_LAYOUT) {
        self.depth_last_layout.store(layout.0, Ordering::Relaxed);
    }
}

/// GPU texture state.
pub struct TextureState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub resource: Direct3D12::ID3D12Resource,
    /// Number of mip levels in the resource.
    pub mip_levels: u32,
    /// Sampled SRV slot covering all mip levels (`Interpolated` / `DirectInterpolated`).
    pub sampled_offset: Option<u32>,
    /// Storage UAV slots indexed by mip level (`Direct` / `DirectInterpolated`).
    pub storage_offsets: Vec<u32>,
    /// Last known layout for enhanced texture barriers (replaces legacy `current_state`).
    ///
    /// Stored on the texture, not on the submission context: layout is device-global
    /// state for the GPU resource. Recording updates this field (`textures.write()` in
    /// [`super::compute::record_gpu_command`] and texture upload/copy helpers) so the
    /// next barrier on this texture knows where to transition from.
    ///
    /// Concurrent recording does not require a per-context copy of this field. The
    /// record-gate enforces exclusive mutation claims — a submission that writes a
    /// texture must fully claim it before recording, and the gate blocks a second
    /// context from recording against the same resource until the first submit retires.
    /// Disjoint textures therefore update disjoint map entries with no semantic conflict;
    /// two contexts never legitimately race on the same `last_layout`.
    ///
    /// Phase 5b-iv may still see `textures.write()` block unrelated readers on other
    /// entries (whole-map `RwLock` writer exclusion); that is a performance concern only.
    pub last_layout: Direct3D12::D3D12_BARRIER_LAYOUT,
    /// Whether this texture was created with UAV access (`TextureKind::Direct`).
    pub is_storage: bool,
    /// Placed resource from a transient DX12 heap (`place_texture_in_transient_heap`).
    pub transient_placed: bool,
    /// Slot of [`LogicalDevice::texture_heaps`] backing `resource`; `None` for imported resources.
    pub heap_slot: Option<crate::backend::slot_heaps::Slot>,
}

/// GPU sampler state.
#[expect(dead_code)]
pub struct SamplerState {
    pub device_handle: DeviceHandle,
    /// Sampler descriptor offset in sampler heap
    pub sampler_offset: u32,
    pub desc: SamplerDesc,
    /// Bindless descriptor heap offset (same as `sampler_offset` when bindless is enabled)
    pub bindless_offset: Option<u32>,
}

/// BLAS or TLAS plus bindless raytracing-acceleration-structure SRV.
pub struct AccelState {
    pub device_handle: DeviceHandle,
    pub is_tlas: bool,
    pub resource: Direct3D12::ID3D12Resource,
    pub gpu_va: u64,
    pub bindless_offset: Option<u32>,
    pub scratch: Direct3D12::ID3D12Resource,
    pub max_primitives: u32,
    pub max_vertices: u32,
    pub vertex_stride: u32,
    /// After the first build, post-barriers leave the AS in `AS_READ`; rebuilds must
    /// use `AS_READ→AS_WRITE` (not `COMMON→AS_WRITE`) or DX12 can TDR on later builds.
    pub built: std::sync::atomic::AtomicBool,
}

/// Maximum number of frames that can be in-flight at once.
pub const MAX_FRAMES_IN_FLIGHT: usize = 3;

/// Per-frame synchronization resources for proper swapchain pipelining.
pub struct FrameSync {
    pub command_list: Direct3D12::ID3D12GraphicsCommandList7,
    pub command_allocator: Direct3D12::ID3D12CommandAllocator,
    pub fence_value: u64,
    /// Set after `surface::render` submits. When false, `present` copies the compute scratch texture.
    pub render_pass_submitted: bool,
}

/// Surface (swapchain) state for window presentation.
pub struct SurfaceState {
    pub device_handle: DeviceHandle,
    pub swapchain: Dxgi::IDXGISwapChain3,
    pub render_targets: Vec<Direct3D12::ID3D12Resource>,
    pub rtv_offsets: Vec<u32>,
    pub width: u32,
    pub height: u32,
    pub format: Dxgi::Common::DXGI_FORMAT,
    /// Depth buffer (optional)
    pub depth_format: Option<DepthFormat>,
    pub depth_texture: Option<Direct3D12::ID3D12Resource>,
    pub dsv_offset: Option<u32>,
    /// Current frame index (`0..MAX_FRAMES_IN_FLIGHT`)
    pub current_frame: usize,
    /// Currently acquired swapchain image index
    pub current_image_index: Option<u32>,
    /// Per-frame synchronization resources
    pub frame_sync: Vec<FrameSync>,
    /// Transient texture handle for the currently acquired back buffer,
    /// registered in the bindless descriptor heap as a UAV so compute shaders
    /// can write directly to the swapchain image.
    pub current_texture_handle: Option<super::TextureHandle>,
    /// Per swapchain buffer index: persistent UAV texture for compute; results are
    /// copied to the real back buffer in `present` (swapchain images cannot be UAVs).
    pub compute_scratch_textures: Vec<Option<super::TextureHandle>>,
    /// Presentation mode (vsync strategy).
    pub present_mode: crate::types::PresentMode,
    /// DXGI frame-latency waitable object handle.
    /// Acquired once at swapchain creation via `IDXGISwapChain2::GetFrameLatencyWaitableObject`;
    /// closed in `surface::destroy`.  `acquire()` calls `WaitForSingleObject` on this handle
    /// to block until DXGI is ready to accept a new frame, replacing the per-present CPU stall.
    pub frame_latency_waitable: Option<SendSyncHandle>,
    /// Compute commands recorded between `begin_frame` and `end_frame` / `present`.
    pub pending_frame_compute: Vec<crate::backend::GpuCommand>,
    pub pending_acquire_count: u32,
    pub pending_swapchain_returns: Vec<(u32, crate::timeline::TimelineValue)>,
}

impl SurfaceState {
    /// Per-frame sync state for `slot`.
    pub fn frame_sync(&self, slot: usize) -> anyhow::Result<&FrameSync> {
        self.frame_sync
            .get(slot)
            .ok_or_else(|| anyhow::anyhow!("frame sync slot {slot} out of range"))
    }

    /// Mutable per-frame sync state for `slot`.
    pub fn frame_sync_mut(&mut self, slot: usize) -> anyhow::Result<&mut FrameSync> {
        self.frame_sync
            .get_mut(slot)
            .ok_or_else(|| anyhow::anyhow!("frame sync slot {slot} out of range"))
    }
}

/// Map plus monotonic handle allocator for a single resource kind.
///
/// Wrapped in [`Arc<RwLock<_>>`] on [`Dx12State`] so submit recording can take read
/// guards without the global backend mutex (Phase 5b-iii).
macro_rules! handle_table {
    ($table:ident, $shared:ident, $handle:ty, $value:ty) => {
        #[derive(Default)]
        pub struct $table {
            pub entries: HashMap<$handle, $value>,
            pub next_handle: $handle,
        }

        impl $table {
            pub fn new() -> Self {
                Self {
                    entries: HashMap::new(),
                    next_handle: 1,
                }
            }

            pub const fn alloc_handle(&mut self) -> $handle {
                let h = self.next_handle;
                self.next_handle += 1;
                h
            }
        }

        pub type $shared = Arc<RwLock<$table>>;
    };
}

handle_table!(BufferTable, SharedBufferTable, BufferHandle, BufferState);
handle_table!(ShaderTable, SharedShaderTable, ShaderHandle, ShaderState);
handle_table!(
    PipelineTable,
    SharedPipelineTable,
    PipelineHandle,
    PipelineState
);
handle_table!(
    ComputePipelineTable,
    SharedComputePipelineTable,
    ComputePipelineHandle,
    ComputePipelineState
);
handle_table!(
    RenderTargetTable,
    SharedRenderTargetTable,
    RenderTargetHandle,
    RenderTargetState
);
handle_table!(
    TextureTable,
    SharedTextureTable,
    TextureHandle,
    TextureState
);
handle_table!(
    SamplerTable,
    SharedSamplerTable,
    SamplerHandle,
    SamplerState
);
handle_table!(
    AccelTable,
    SharedAccelTable,
    AccelerationStructureHandle,
    AccelState
);
handle_table!(
    RayTracingPipelineTable,
    SharedRayTracingPipelineTable,
    RayTracingPipelineHandle,
    RayTracingPipelineState
);

/// Device table.
pub(super) struct DeviceState {
    pub logical: HashMap<DeviceHandle, SharedLogicalDevice>,
    pub next_handle: DeviceHandle,
    /// Synthetic context handle per device for device-queue epoch stamps (compute style).
    pub owners: HashMap<DeviceHandle, super::ContextHandle>,
}

/// Submission-context table and fence index.
pub(super) struct ContextState {
    pub map: SharedContextMap,
    pub next_id: super::ContextHandle,
    /// Fence handles for every live context, keyed by context ID.
    ///
    /// Maintained in sync with `map` (inserted on create, removed on destroy).
    /// Used by [`DescriptorRegistry::drain_ready_slot_reclamations`] and `device_retired` so
    /// those paths can query fence completion without acquiring any per-context lock,
    /// avoiding a descriptors-lock → context-lock ordering hazard.
    ///
    /// Shared via [`Arc<RwLock<>>`] so [`ContextDeferredDeletionFlush`] clones can drain slots
    /// without the global backend mutex.
    pub fences: std::sync::Arc<std::sync::RwLock<HashMap<ContextHandle, ContextFenceEntry>>>,
}

/// Handle-keyed resource tables.
pub(super) struct ResourceTables {
    pub buffers: SharedBufferTable,
    pub shaders: SharedShaderTable,
    pub pipelines: SharedPipelineTable,
    pub compute_pipelines: SharedComputePipelineTable,
    pub rt_pipelines: SharedRayTracingPipelineTable,
    pub render_targets: SharedRenderTargetTable,
    pub surfaces: HashMap<SurfaceHandle, SurfaceState>,
    pub next_surface_handle: SurfaceHandle,
    pub textures: SharedTextureTable,
    pub samplers: SharedSamplerTable,
    pub accels: SharedAccelTable,
}

/// Slot count of each per-device RTV and DSV descriptor heap.
pub const RTV_DSV_HEAP_CAPACITY: u32 = 256;

/// Free-list allocator over one heap of [`RTV_DSV_HEAP_CAPACITY`] slots.
#[derive(Default)]
struct HeapSlots {
    /// High-water mark; recycled slots are preferred.
    next: u32,
    free: Vec<u32>,
}

impl HeapSlots {
    fn alloc(&mut self) -> Option<u32> {
        self.free.pop().or_else(|| {
            (self.next < RTV_DSV_HEAP_CAPACITY).then(|| {
                let slot = self.next;
                self.next += 1;
                slot
            })
        })
    }
}

/// RTV/DSV descriptor-heap slot allocation of one device (CBV/SRV/UAV and sampler
/// slots live in [`LogicalDevice::resource_registry`]).
#[derive(Default)]
pub(super) struct RtvDsvSlots {
    rtv: HeapSlots,
    dsv: HeapSlots,
}

/// Consolidated DX12 backend state.
///
/// Bindless descriptors are per device: see [`LogicalDevice::descriptors`] and
/// [`LogicalDevice::resource_registry`].
pub(super) struct Dx12State {
    pub factory: Dxgi::IDXGIFactory4,
    /// Whether the DXGI factory/driver supports `DXGI_PRESENT_ALLOW_TEARING`
    /// (needed for tear-free immediate presentation in windowed mode).
    pub allow_tearing: bool,
    pub adapters: Vec<DxgiAdapterInfo>,
    pub devices: DeviceState,
    pub contexts: ContextState,
    pub resources: ResourceTables,
    /// Per-backend Slang compiler instance
    pub slang_compiler: crate::slang::SlangCompiler,
    /// Set to `true` when a TDR / device-removal is detected (fence completed with `u64::MAX`
    /// or `GetDeviceRemovedReason` returns a non-ok HRESULT).
    /// Polled by [`GpuBackendMut::is_device_lost`] without holding any lock.
    pub device_removed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// The validation this backend was created with.
    pub validation: crate::validation_env::Validation,
}

#[cfg(test)]
mod registry_tests {
    use super::*;

    fn free_buffer_slots(reg: &ResourceRegistry, handle: BufferHandle) {
        for slot in reg.extract_buffer_slots(handle) {
            reg.free_cbv_srv_uav_slot(slot);
        }
    }

    fn free_texture_slots(reg: &ResourceRegistry, handle: TextureHandle) {
        for slot in reg.extract_texture_slots(handle) {
            reg.free_cbv_srv_uav_slot(slot);
        }
    }

    /// Simulate the per-frame create/destroy churn that transient pool consumers generate for transient
    /// pool-view buffers. The counter must stay bounded — well below `MAX_BINDLESS_CBV_SRV_UAV`
    /// — even after far more iterations than the heap limit.
    #[test]
    fn buffer_slots_recycled_under_churn() {
        let reg = ResourceRegistry::new();
        for i in 0..50_000u64 {
            let handle = i as BufferHandle;
            reg.register_buffer_uav(handle);
            free_buffer_slots(&reg, handle);
        }
        assert_eq!(
            reg.cbv_srv_uav.next_fresh(),
            1,
            "UAV counter grew; slot recycling not working"
        );
        assert_eq!(reg.cbv_srv_uav.free_count(), 1);
    }

    /// Storage buffers register two slots (UAV primary + SRV secondary).
    /// Both must be returned to the free list on unregister.
    #[test]
    fn storage_buffer_dual_slot_recycled() {
        let reg = ResourceRegistry::new();
        for i in 0..1_000u64 {
            let handle = i as BufferHandle;
            reg.register_buffer_uav(handle);
            reg.register_buffer_srv(handle);
            free_buffer_slots(&reg, handle);
        }
        assert_eq!(
            reg.cbv_srv_uav.next_fresh(),
            2,
            "counter should only have advanced twice (one UAV + one SRV slot ever minted)"
        );
        assert_eq!(
            reg.cbv_srv_uav.free_count(),
            2,
            "both slots must be in the free list"
        );
    }

    /// Textures with both SRV and UAV views (storage textures) must recycle both slots.
    #[test]
    fn texture_dual_slot_recycled() {
        let reg = ResourceRegistry::new();
        for i in 0..1_000u64 {
            let handle = i as TextureHandle;
            reg.register_texture_sampled(handle);
            reg.register_texture_storage(handle);
            free_texture_slots(&reg, handle);
        }
        assert_eq!(reg.cbv_srv_uav.next_fresh(), 2);
        assert_eq!(reg.cbv_srv_uav.free_count(), 2);
    }

    /// A mipped dual-access texture owns one SRV plus one UAV per level; all are recycled
    /// and all are reported for retirement.
    #[test]
    fn texture_mip_slots_recycled_and_reported() {
        let reg = ResourceRegistry::new();
        for i in 0..1_000u64 {
            let handle = i as TextureHandle;
            for _ in 0..4 {
                reg.register_texture_storage(handle);
            }
            reg.register_texture_sampled(handle);
            assert_eq!(reg.texture_slot_keys(handle).len(), 5);
            free_texture_slots(&reg, handle);
        }
        assert_eq!(reg.cbv_srv_uav.next_fresh(), 5);
        assert_eq!(reg.cbv_srv_uav.free_count(), 5);
    }

    /// Sampler slots are in a separate heap; verify they recycle independently.
    #[test]
    fn sampler_slots_recycled() {
        let reg = ResourceRegistry::new();
        for i in 0..5_000u64 {
            let handle = i as SamplerHandle;
            reg.register_sampler(handle);
            reg.unregister_sampler(handle);
        }
        assert_eq!(reg.sampler.next_fresh(), 1);
        assert_eq!(reg.sampler.free_count(), 1);
    }

    /// Simultaneously-live resources must receive distinct slots.
    #[test]
    fn live_resources_get_distinct_slots() {
        const N: usize = 64;
        let reg = ResourceRegistry::new();
        let mut slots: Vec<u32> = (0..N as BufferHandle)
            .map(|handle| reg.register_buffer_uav(handle))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), N, "duplicate slots assigned to live resources");
    }

    /// Slots freed by destroyed resources must be reused before the counter advances,
    /// keeping the high-water mark at or below the number of concurrently-live resources.
    #[test]
    fn high_water_mark_bounded_by_live_count() {
        const LIVE: u32 = 8;
        const ROUNDS: u32 = 10_000;
        let reg = ResourceRegistry::new();
        let live = BufferHandle::from(LIVE);

        for handle in 0..live {
            reg.register_buffer_uav(handle);
        }
        for handle in live..live + BufferHandle::from(ROUNDS) {
            free_buffer_slots(&reg, handle - live);
            reg.register_buffer_uav(handle);
        }
        assert!(
            reg.cbv_srv_uav.next_fresh() <= LIVE,
            "counter ({}) exceeded live count ({LIVE}); slot recycling broken",
            reg.cbv_srv_uav.next_fresh()
        );
    }

    /// Per-slot retirement: slot stays off the free list until referencing contexts retire.
    #[test]
    fn slot_deferred_until_context_retires() {
        use crate::backend::ContextHandle;
        const CTX_A: ContextHandle = 10;
        const SEQ: u64 = 5;
        let reg = ResourceRegistry::new();
        let handle = 1u64 as BufferHandle;
        let slot = reg.register_buffer_uav(handle);

        let slots = reg.extract_buffer_slots(handle);
        assert_eq!(slots, vec![slot]);

        let mut pending = vec![PendingSlotReclamation {
            slot: DeferredSlot::CbvSrvUav(slot),
            requirements: vec![(CTX_A, SEQ)],
        }];

        assert_eq!(
            reg.cbv_srv_uav.free_count(),
            0,
            "slot must not be freed yet"
        );

        let mut retired = HashMap::from([(CTX_A, 4u64)]);
        let drain_pending =
            |retired: &HashMap<ContextHandle, u64>,
             reg: &ResourceRegistry,
             pending: &mut Vec<PendingSlotReclamation>| {
                let mut i = 0;
                while i < pending.len() {
                    let ready = pending[i]
                        .requirements
                        .iter()
                        .all(|(ctx, seq)| retired.get(ctx).copied().unwrap_or(0) >= *seq);
                    if ready {
                        let entry = pending.swap_remove(i);
                        reg.free_deferred_slot(entry.slot);
                    } else {
                        i += 1;
                    }
                }
            };

        drain_pending(&retired, &reg, &mut pending);
        assert_eq!(reg.cbv_srv_uav.free_count(), 0, "still in flight at seq 4");

        retired.insert(CTX_A, SEQ);
        drain_pending(&retired, &reg, &mut pending);
        assert_eq!(
            reg.cbv_srv_uav.free_count(),
            1,
            "slot freed after context retires"
        );
    }

    /// Slot used by two contexts waits for both to retire.
    #[test]
    fn slot_waits_for_all_referencing_contexts() {
        use crate::backend::ContextHandle;
        const CTX_A: ContextHandle = 1;
        const CTX_B: ContextHandle = 2;
        let reg = ResourceRegistry::new();
        let handle = 2u64 as BufferHandle;
        let slot = reg.register_buffer_uav(handle);

        let mut pending = vec![PendingSlotReclamation {
            slot: DeferredSlot::CbvSrvUav(slot),
            requirements: vec![(CTX_A, 3), (CTX_B, 7)],
        }];
        reg.extract_buffer_slots(handle);

        let mut retired = HashMap::from([(CTX_A, 0u64), (CTX_B, 0u64)]);

        let drain_pending =
            |retired: &HashMap<ContextHandle, u64>,
             reg: &ResourceRegistry,
             pending: &mut Vec<PendingSlotReclamation>| {
                let mut i = 0;
                while i < pending.len() {
                    let ready = pending[i]
                        .requirements
                        .iter()
                        .all(|(ctx, seq)| retired.get(ctx).copied().unwrap_or(0) >= *seq);
                    if ready {
                        let entry = pending.swap_remove(i);
                        reg.free_deferred_slot(entry.slot);
                    } else {
                        i += 1;
                    }
                }
            };

        drain_pending(&retired, &reg, &mut pending);
        assert_eq!(reg.cbv_srv_uav.free_count(), 0);

        retired.insert(CTX_A, 3);
        drain_pending(&retired, &reg, &mut pending);
        assert_eq!(reg.cbv_srv_uav.free_count(), 0, "CTX_B still in flight");

        retired.insert(CTX_B, 7);
        drain_pending(&retired, &reg, &mut pending);
        assert_eq!(reg.cbv_srv_uav.free_count(), 1);
    }
}
