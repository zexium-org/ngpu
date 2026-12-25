//! DX12 state types. Bindless access uses shader-visible CBV/SRV/UAV and sampler
//! heaps; resources register at creation and shaders index the heaps directly.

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

/// `Send + Sync` [`HANDLE`]: kernel handles are thread-agnostic and never dereferenced.
#[derive(Clone, Copy)]
pub struct SendSyncHandle(pub HANDLE);
unsafe impl Send for SendSyncHandle {}
unsafe impl Sync for SendSyncHandle {}

pub const MAX_BINDLESS_CBV_SRV_UAV: u32 = 16384;

pub const MAX_BINDLESS_SAMPLERS: u32 = 2048;

pub use super::super::shared::{PushLayout, TOTAL_PUSH_BYTES};

/// Handle-keyed maps of one [`ResourceRegistry`] shard.
#[derive(Default)]
struct HandleShard {
    buffer_offsets: HashMap<BufferHandle, u32>,
    buffer_srv_offsets: HashMap<BufferHandle, u32>,
    texture_slots: HashMap<TextureHandle, TextureSlotSet>,
    sampler_offsets: HashMap<SamplerHandle, u32>,
    accel_offsets: HashMap<AccelerationStructureHandle, u32>,
}

const REGISTRY_SHARD_BITS: u32 = 4;
const REGISTRY_SHARD_COUNT: usize = 1 << REGISTRY_SHARD_BITS;
/// 2^64 / golden ratio: spreads consecutive handles across shards.
const SHARD_HASH_MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;

/// Sharded handle maps; all methods take `&self`. Lock order: a shard lock is a
/// leaf, never held with another lock or a second shard.
#[derive(Default)]
pub struct ResourceRegistry {
    /// Unified allocator: all CBV/SRV/UAV descriptors share one heap.
    cbv_srv_uav: super::super::shared::SlotAllocator,
    sampler: super::super::shared::SlotAllocator,
    shards: [Mutex<HandleShard>; REGISTRY_SHARD_COUNT],
}

#[derive(Default)]
pub struct TextureSlotSet {
    pub sampled: Option<u32>,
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

    /// Index is the hash's top bits, hence in range; shard 0 fallback is unreachable.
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

    pub fn register_texture_sampled(&self, handle: TextureHandle) -> u32 {
        let offset = self.cbv_srv_uav.alloc();
        self.shard(handle)
            .texture_slots
            .entry(handle)
            .or_default()
            .sampled = Some(offset);
        offset
    }

    /// Call once per mip level, in order.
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

    pub fn accel_offset(&self, handle: AccelerationStructureHandle) -> Option<u32> {
        self.shard(handle).accel_offsets.get(&handle).copied()
    }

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

    pub fn ensure_cbv_start(&self, start: u32) {
        self.cbv_srv_uav.ensure_minimum_next(start);
    }

    pub fn get_buffer_srv_offset(&self, handle: BufferHandle) -> Option<u32> {
        self.shard(handle).buffer_srv_offsets.get(&handle).copied()
    }

    /// For permanent device-lifetime slots.
    pub fn alloc_cbv_srv_uav_slot(&self) -> u32 {
        self.cbv_srv_uav.alloc()
    }

    /// Caller must queue reclamation; slots are not recycled here.
    pub fn extract_buffer_slots(&self, handle: BufferHandle) -> Vec<u32> {
        let mut shard = self.shard(handle);
        shard
            .buffer_offsets
            .remove(&handle)
            .into_iter()
            .chain(shard.buffer_srv_offsets.remove(&handle))
            .collect()
    }

    /// Caller must queue reclamation; slots are not recycled here.
    pub fn extract_texture_slots(&self, handle: TextureHandle) -> Vec<u32> {
        self.shard(handle)
            .texture_slots
            .remove(&handle)
            .map_or_default(|set| set.all())
    }

    pub fn free_cbv_srv_uav_slot(&self, slot: u32) {
        self.cbv_srv_uav.free(slot);
    }

    /// Caller must queue reclamation; slot is not recycled here.
    pub fn extract_sampler_slots(&self, handle: SamplerHandle) -> Vec<DeferredSlot> {
        let removed = self.shard(handle).sampler_offsets.remove(&handle);
        removed.map(DeferredSlot::Sampler).into_iter().collect()
    }

    pub fn free_sampler_slot(&self, slot: u32) {
        self.sampler.free(slot);
    }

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

    /// All non-sampler categories share the unified heap pool.
    pub fn available_slots(&self, category: crate::types::ResourceCategory) -> u32 {
        match category {
            crate::types::ResourceCategory::Sampler => {
                MAX_BINDLESS_SAMPLERS.saturating_sub(self.sampler.live_count())
            }
            _ => MAX_BINDLESS_CBV_SRV_UAV.saturating_sub(self.cbv_srv_uav.live_count()),
        }
    }

    pub const fn max_slots(category: crate::types::ResourceCategory) -> u32 {
        match category {
            crate::types::ResourceCategory::Sampler => MAX_BINDLESS_SAMPLERS,
            _ => MAX_BINDLESS_CBV_SRV_UAV,
        }
    }
}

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
    pub subgroup_width: Option<u32>,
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
    pub device: super::DeviceHandle,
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
    pub staging_belt: super::staging::StagingBelt,
    pub texture_staging_pool: super::staging::TextureStagingPool,
    /// Drained by this context's completed fence value.
    pub deletion_queue: DeletionQueue,
    pub reclamation_context: Option<(std::thread::ThreadId, u64)>,
    pub frame_table: SharedContextFrameTable,
    pub pending_gpu_profiles: Vec<(u64, super::compute::Dx12GpuProfileResources)>,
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeferredSlot {
    CbvSrvUav(u32),
    Sampler(u32),
}

/// Ready when every `(context, required_seq)` pair has retired.
pub struct PendingSlotReclamation {
    pub slot: DeferredSlot,
    pub requirements: Vec<(super::ContextHandle, u64)>,
}

pub struct PendingBufferGpuRelease {
    pub requirements: Vec<(super::ContextHandle, u64)>,
    pub resource: Direct3D12::ID3D12Resource,
    pub upload_buffer: Option<Direct3D12::ID3D12Resource>,
    pub coherent_readback: Option<Direct3D12::ID3D12Resource>,
    pub reserved_tiles: Option<Vec<Option<(Direct3D12::ID3D12Heap, u64)>>>,
}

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

/// No-requirement deletions may be referenced by any live context: drain only
/// when every context fence is gone.
fn device_deletion_requirements_met(
    requirements: &[(super::ContextHandle, u64)],
    context_fences: &HashMap<super::ContextHandle, ContextFenceEntry>,
) -> bool {
    if requirements.is_empty() {
        return context_fences.is_empty();
    }
    slot_requirements_met(requirements, context_fences)
}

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

/// Deletions gated on per-context requirement snapshots, for destroys that may
/// touch several contexts (no single owning fence).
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

    /// Preserves requirement snapshots; re-snapshotting would miss non-bindless uses.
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

/// Shared bindless state behind `Arc<Mutex<>>` on [`LogicalDevice`].
pub struct DescriptorRegistry {
    pub resource_registry: Arc<ResourceRegistry>,
    /// Slot to per-context last-submitted seq; removed when reclamation is queued.
    pub slot_last_seen: FxHashMap<DeferredSlot, SmallContextMap<u64>>,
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

    pub(crate) fn queue_slot_reclamation(&mut self, slot: DeferredSlot) {
        let requirements: Vec<_> = self
            .slot_last_seen
            .remove(&slot)
            .map_or_default(|m| m.iter().collect());
        self.pending_slot_reclamations
            .push(PendingSlotReclamation { slot, requirements });
    }

    pub(crate) fn reclaim_buffer_slots(&mut self, handle: BufferHandle) {
        let slots = self.resource_registry.extract_buffer_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(DeferredSlot::CbvSrvUav(slot));
        }
    }

    pub(crate) fn reclaim_texture_slots(&mut self, handle: TextureHandle) {
        let slots = self.resource_registry.extract_texture_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(DeferredSlot::CbvSrvUav(slot));
        }
    }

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

    /// Takes `context_fences`, not the context map, to avoid lock-order deadlock.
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

    /// Base requirements merged with `slot_last_seen`, as per-context pairs:
    /// contexts share no fence value space, so counters cannot be maxed together.
    pub(crate) fn bindless_retirement_requirements_for_buffer(
        &self,
        handle: BufferHandle,
        base: Vec<(super::ContextHandle, u64)>,
    ) -> Vec<(super::ContextHandle, u64)> {
        let slots = self.resource_registry.buffer_slot_keys(handle);
        self.merge_slot_requirements(&slots, base)
    }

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

/// Behind `Arc<RwLock<>>`: creation needs no global backend lock.
pub struct PsoCache {
    pub graphics_blobs: HashMap<u64, Vec<u8>>,
    pub compute_blobs: HashMap<u64, Vec<u8>>,
    pub dirty: bool,
    pub driver_version: u64,
    pub vendor_id: u32,
    pub device_id: u32,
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

pub struct DeviceDirectSlot {
    pub allocator: Direct3D12::ID3D12CommandAllocator,
    pub command_list: Direct3D12::ID3D12GraphicsCommandList,
    pub fence_value: u64,
}

#[expect(dead_code)]
pub struct LogicalDevice {
    pub device: Direct3D12::ID3D12Device10,
    pub adapter_id: u32,
    pub command_queue: Direct3D12::ID3D12CommandQueue,
    pub command_allocator: Direct3D12::ID3D12CommandAllocator,
    pub rtv_heap: Direct3D12::ID3D12DescriptorHeap,
    pub rtv_descriptor_size: u32,
    pub dsv_heap: Direct3D12::ID3D12DescriptorHeap,
    pub dsv_descriptor_size: u32,
    /// Lock order: leaf lock.
    pub(super) rtv_dsv: Mutex<RtvDsvSlots>,
    pub cbv_srv_uav_heap: Direct3D12::ID3D12DescriptorHeap,
    pub cbv_srv_uav_descriptor_size: u32,
    pub sampler_heap: Direct3D12::ID3D12DescriptorHeap,
    pub sampler_descriptor_size: u32,
    pub fence: Direct3D12::ID3D12Fence,
    pub timeline_next: Arc<AtomicU64>,
    pub retired_floor: AtomicU64,

    pub supports_reserved_buffers: bool,
    pub tile_heap_pool: Mutex<Option<super::tiles::TileHeapPool>>,
    pub texture_heaps: super::texture_heap::TextureHeaps,
    pub bindless_root_signature: Option<Direct3D12::ID3D12RootSignature>,
    pub compute_dispatch_indirect_signature: Option<Direct3D12::ID3D12CommandSignature>,
    /// Argument entry: `[push constants][wg_x][wg_y][wg_z]`; needs the root signature.
    pub compute_batch_dispatch_signature: Option<Direct3D12::ID3D12CommandSignature>,
    /// Source for chunked `CopyBufferRegion` clears; avoids the shared-descriptor
    /// aliasing hazard of `ClearUnorderedAccessViewUint` (silent WARP corruption).
    pub zero_buffer: Direct3D12::ID3D12Resource,
    /// Dropped after every context in the requirement snapshot retires.
    pub deletion_queue: Mutex<DeviceDeletionQueue>,
    pub pending_buffer_gpu_releases: Mutex<Vec<PendingBufferGpuRelease>>,
    pub device_removed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub descriptors: Arc<Mutex<DescriptorRegistry>>,
    /// Registration uses this directly, never [`Self::descriptors`].
    pub resource_registry: Arc<ResourceRegistry>,
    pub pso_cache: Arc<RwLock<PsoCache>>,
    /// Held only across GPU enqueue (queue is externally synchronized).
    pub queue_lock: Arc<Mutex<()>>,
    pub device_last_submitted_seq: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub device_direct_pool: std::sync::Mutex<Vec<DeviceDirectSlot>>,
    pub legacy_frame_table: Mutex<Option<SharedContextFrameTable>>,
    pub submission_worker: std::sync::Arc<super::super::submission_worker::SubmissionWorker>,
}

impl Drop for LogicalDevice {
    fn drop(&mut self) {
        super::device_diag_dropped(self.adapter_id);
    }
}

pub type SharedLogicalDevice = Arc<LogicalDevice>;

pub type SharedSubmissionContext = Arc<Mutex<Dx12SubmissionContext>>;

pub type SharedContextMap =
    Arc<std::sync::RwLock<HashMap<super::ContextHandle, SharedSubmissionContext>>>;

pub type SharedContextFrameTable = Arc<super::frame_table::ContextFrameTable>;

impl LogicalDevice {
    pub(crate) fn alloc_rtv_slot(&self) -> anyhow::Result<u32> {
        self.rtv_dsv.lock_unpoisoned().rtv.alloc().ok_or_else(|| {
            anyhow::anyhow!(
                "DX12 RTV descriptor heap exhausted ({RTV_DSV_HEAP_CAPACITY} slots); \
                 offscreen RenderTargets were likely dropped without destroy_render_target"
            )
        })
    }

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

    /// Release the `context_fences` lock before freeing (tile path may block).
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

/// Reserved buffers need a queue flush after unmap before `Release`, or the
/// driver can remove the device.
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

/// `queue_requirements` propagate into [`PendingBufferGpuRelease`]: re-snapshotting
/// `slot_last_seen` alone would miss non-bindless uses such as `CopyBuffer`.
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

#[derive(Clone)]
#[expect(dead_code)]
pub struct BufferState {
    pub device_handle: DeviceHandle,
    pub resource: Direct3D12::ID3D12Resource,
    pub size: u64,
    pub allocation_size: u64,
    pub bindless_offset: Option<u32>,
    pub bindless_srv_offset: Option<u32>,
    pub upload_buffer: Option<Direct3D12::ID3D12Resource>,
    pub element_stride: Option<u32>,
    pub coherent_readback: Option<Direct3D12::ID3D12Resource>,
    /// Persistent map address (`usize` for `Send`/`Sync`).
    pub coherent_readback_mapped: Option<usize>,
    pub cpu_writable_upload_mapped: Option<usize>,
    pub flags: crate::types::BufferFlags,
    pub traits: BufferTraits,
    pub parent_for_view: Option<BufferHandle>,
    pub view_byte_offset: Option<u64>,
    pub tile_byte_size: u32,
    pub reserved_tiles: Vec<Option<(Direct3D12::ID3D12Heap, u64)>>,
    pub texture_copy_footprint: Option<crate::backend::TextureCopyFootprint>,
}

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct BufferTraits: u8 {
        const STORAGE = 1 << 0;
        const VIEW = 1 << 1;
        const TRANSIENT_PLACED = 1 << 2;
        const RESERVED = 1 << 3;
        const WITHDRAW_STAGING = 1 << 4;
    }
}

impl BufferState {
    pub const fn is_storage(&self) -> bool {
        self.traits.contains(BufferTraits::STORAGE)
    }

    pub const fn is_withdraw_staging(&self) -> bool {
        self.traits.contains(BufferTraits::WITHDRAW_STAGING)
    }
}

pub struct ShaderState {
    pub device_handle: DeviceHandle,
    pub slang_source: String,
    pub search_paths: Vec<String>,
    pub defines: Vec<(String, String)>,
    pub optimization_level: crate::types::OptimizationLevel,
    pub vertex_bytecode: Option<Vec<u8>>,
    pub fragment_bytecode: Option<Vec<u8>>,
    pub compute_bytecode: Option<Vec<u8>>,
    pub extra_bytecode: HashMap<crate::slang::SlangStage, Vec<u8>>,
    pub reflection: Option<crate::slang::ShaderReflection>,
    pub layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    pub stage_slot_remaps: HashMap<crate::slang::SlangStage, HashMap<String, u32>>,
    pub remapped_bytecode: HashMap<(u32, u64), Vec<u8>>,
}

#[expect(dead_code)]
pub struct PipelineState {
    pub device_handle: DeviceHandle,
    pub pso: Direct3D12::ID3D12PipelineState,
    pub root_signature: Direct3D12::ID3D12RootSignature,
    pub vertex_stride: u32,
    pub topology: crate::types::PrimitiveTopology,
    pub parameter_block_layouts: Vec<crate::slang::ParameterBlockLayout>,
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    pub push_constant_slot_kinds: Vec<Option<crate::types::BindlessSlotKind>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
    pub is_mesh: bool,
}

#[expect(dead_code)]
pub struct ComputePipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline_state: Direct3D12::ID3D12PipelineState,
    pub root_signature: Direct3D12::ID3D12RootSignature,
    pub parameter_block_layouts: Vec<crate::slang::ParameterBlockLayout>,
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    pub push_constant_slot_kinds: Vec<Option<crate::types::BindlessSlotKind>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
}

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

#[expect(dead_code)]
pub struct RenderTargetState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    /// Owned by this render target, in attachment order.
    pub colors: Vec<TextureHandle>,
    pub rtv_offsets: Vec<u32>,
    /// Resolved into `colors`; rest in `COMMON` between passes.
    pub msaa: Vec<Direct3D12::ID3D12Resource>,
    pub depth_format: Option<DepthFormat>,
    pub depth_texture: Option<Direct3D12::ID3D12Resource>,
    pub dsv_offset: Option<u32>,
    /// Resting depth layout: `COMMON` at creation, `DEPTH_STENCIL_WRITE` after a
    /// pass, `DEPTH_STENCIL_READ` after the graph path. Atomic: updated under a
    /// read lock on the render-target table.
    pub depth_last_layout: AtomicI32,
    pub command_list: Direct3D12::ID3D12GraphicsCommandList7,
}

impl RenderTargetState {
    pub fn depth_layout(&self) -> Direct3D12::D3D12_BARRIER_LAYOUT {
        Direct3D12::D3D12_BARRIER_LAYOUT(self.depth_last_layout.load(Ordering::Relaxed))
    }

    pub fn set_depth_layout(&self, layout: Direct3D12::D3D12_BARRIER_LAYOUT) {
        self.depth_last_layout.store(layout.0, Ordering::Relaxed);
    }
}

pub struct TextureState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub resource: Direct3D12::ID3D12Resource,
    pub mip_levels: u32,
    pub sampled_offset: Option<u32>,
    pub storage_offsets: Vec<u32>,
    /// Resting layout for enhanced barriers. Device-global state: the record gate
    /// claims a texture exclusively before recording, so contexts never race it.
    pub last_layout: Direct3D12::D3D12_BARRIER_LAYOUT,
    pub is_storage: bool,
    pub transient_placed: bool,
    pub heap_slot: Option<crate::backend::slot_heaps::Slot>,
}

#[expect(dead_code)]
pub struct SamplerState {
    pub device_handle: DeviceHandle,
    pub sampler_offset: u32,
    pub desc: SamplerDesc,
    pub bindless_offset: Option<u32>,
}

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
    /// Rebuilds must use `AS_READ` before-state or DX12 can TDR.
    pub built: std::sync::atomic::AtomicBool,
}

pub const MAX_FRAMES_IN_FLIGHT: usize = 3;

pub struct FrameSync {
    pub command_list: Direct3D12::ID3D12GraphicsCommandList7,
    pub command_allocator: Direct3D12::ID3D12CommandAllocator,
    pub fence_value: u64,
    /// When false, `present` copies the compute scratch texture.
    pub render_pass_submitted: bool,
}

pub struct SurfaceState {
    pub device_handle: DeviceHandle,
    pub swapchain: Dxgi::IDXGISwapChain3,
    pub render_targets: Vec<Direct3D12::ID3D12Resource>,
    pub rtv_offsets: Vec<u32>,
    pub width: u32,
    pub height: u32,
    pub format: Dxgi::Common::DXGI_FORMAT,
    pub depth_format: Option<DepthFormat>,
    pub depth_texture: Option<Direct3D12::ID3D12Resource>,
    pub dsv_offset: Option<u32>,
    pub current_frame: usize,
    pub current_image_index: Option<u32>,
    pub frame_sync: Vec<FrameSync>,
    /// Transient UAV texture for the acquired back buffer.
    pub current_texture_handle: Option<super::TextureHandle>,
    /// Per-buffer scratch; copied to the back buffer in `present`.
    pub compute_scratch_textures: Vec<Option<super::TextureHandle>>,
    pub present_mode: crate::types::PresentMode,
    /// Closed in `surface::destroy`; `acquire` waits on it to pace frames.
    pub frame_latency_waitable: Option<SendSyncHandle>,
    pub pending_frame_compute: Vec<crate::backend::GpuCommand>,
    pub pending_acquire_count: u32,
    pub pending_swapchain_returns: Vec<(u32, crate::timeline::TimelineValue)>,
}

impl SurfaceState {
    pub fn frame_sync(&self, slot: usize) -> anyhow::Result<&FrameSync> {
        self.frame_sync
            .get(slot)
            .ok_or_else(|| anyhow::anyhow!("frame sync slot {slot} out of range"))
    }

    pub fn frame_sync_mut(&mut self, slot: usize) -> anyhow::Result<&mut FrameSync> {
        self.frame_sync
            .get_mut(slot)
            .ok_or_else(|| anyhow::anyhow!("frame sync slot {slot} out of range"))
    }
}

/// Behind `Arc<RwLock<_>>` so recording needs no global backend mutex.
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

pub(super) struct DeviceState {
    pub logical: HashMap<DeviceHandle, SharedLogicalDevice>,
    pub next_handle: DeviceHandle,
    pub owners: HashMap<DeviceHandle, super::ContextHandle>,
}

pub(super) struct ContextState {
    pub map: SharedContextMap,
    pub next_id: super::ContextHandle,
    /// Kept in sync with `map`; lets drain paths query fences without per-context
    /// locks (avoids a descriptors-to-context lock-order hazard).
    pub fences: std::sync::Arc<std::sync::RwLock<HashMap<ContextHandle, ContextFenceEntry>>>,
}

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

pub const RTV_DSV_HEAP_CAPACITY: u32 = 256;

#[derive(Default)]
struct HeapSlots {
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

#[derive(Default)]
pub(super) struct RtvDsvSlots {
    rtv: HeapSlots,
    dsv: HeapSlots,
}

pub(super) struct Dx12State {
    pub factory: Dxgi::IDXGIFactory4,
    pub allow_tearing: bool,
    pub adapters: Vec<DxgiAdapterInfo>,
    pub devices: DeviceState,
    pub contexts: ContextState,
    pub resources: ResourceTables,
    pub slang_compiler: crate::slang::SlangCompiler,
    /// Polled lock-free by `is_device_lost`.
    pub device_removed: std::sync::Arc<std::sync::atomic::AtomicBool>,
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

    /// Counter stays bounded under transient create/destroy churn.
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
