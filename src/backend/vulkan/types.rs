//! Vulkan backend internal types.
//!
//! This module contains all the state structs used by the Vulkan backend.
//!
//! ## Bindless Architecture
//!
//! The Vulkan backend uses descriptor indexing for bindless resource access (requires Vulkan 1.4):
//! - A global descriptor set contains arrays of all resource types
//! - Resources are registered at creation time and assigned indices
//! - Shaders access resources by index using nonuniformEXT qualifier
//! - Update-after-bind allows descriptor updates without pipeline barriers

use super::super::{
    AccelerationStructureHandle, BufferHandle, ComputePipelineHandle, DeviceHandle, PipelineHandle,
    RayTracingPipelineHandle, RenderTargetHandle, SamplerHandle, ShaderHandle, SurfaceHandle,
    TextureHandle,
};
use crate::backend::vulkan::sys;
use crate::checked::sat_u32;
use crate::sync::{MutexExt, RwLockExt};
use crate::timeline::{SmallContextMap, TimelineValue};
use crate::types::{DepthFormat, TextureFormat};

use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// Maximum number of descriptors per resource type in the global bindless set
pub const MAX_BINDLESS_RESOURCES: u32 = 16384;

/// Identifies a bindless slot within one of the category-specific allocators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotKey {
    StorageBuffer(u32),
    UniformBuffer(u32),
    SampledTexture(u32),
    StorageImage(u32),
    Sampler(u32),
    Accel(u32),
}

/// One deferred descriptor-slot reclamation.
pub struct PendingSlotReclamation {
    pub slot: SlotKey,
    /// `(context_handle, min_seq_that_must_retire)`
    pub requirements: Vec<(super::ContextHandle, u64)>,
}

fn slot_requirements_met(
    requirements: &[(super::ContextHandle, u64)],
    completed_values: &HashMap<super::ContextHandle, u64>,
) -> bool {
    requirements.iter().all(|(ctx_id, required_seq)| {
        completed_values
            .get(ctx_id)
            .is_none_or(|&v| v >= *required_seq)
    })
}

/// Runtime-shared descriptor registry.
///
/// Contains the irreducible shared state for bindless slot allocation: the
/// `ResourceRegistry` (descriptor slot allocator), the per-context
/// `slot_last_seen` reference table, and the `pending_slot_reclamations`
/// list.  Wrapped in `Arc<Mutex<DescriptorRegistry>>` on `LogicalDevice` so that
/// submit paths can hold the descriptors lock independently of the global backend
/// mutex (Phase 4), and can clone the `Arc` before dropping the global lock
/// (Phase 5).
pub struct DescriptorRegistry {
    /// Registry tracking resource indices in the global descriptor set.
    pub resource_registry: Arc<ResourceRegistry>,
    /// Maps bindless slot → per-context last-submitted seq that referenced it.
    /// Updated at every submit. Entry removed when the slot is queued for reclamation.
    pub slot_last_seen: FxHashMap<SlotKey, SmallContextMap<u64>>,
    /// Slots waiting for referencing contexts to retire before returning to free lists.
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
        slots: impl IntoIterator<Item = SlotKey>,
    ) {
        for slot in slots {
            self.slot_last_seen
                .entry(slot)
                .or_default()
                .mark_max(ctx, seq);
        }
    }

    /// Queue a slot for deferred reclamation once all referencing contexts retire.
    pub(crate) fn queue_slot_reclamation(&mut self, slot: SlotKey) {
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
            self.queue_slot_reclamation(slot);
        }
    }

    /// Reclaim all descriptor slots for a destroyed texture handle.
    pub(crate) fn reclaim_texture_slots(&mut self, handle: TextureHandle) {
        let slots = self.resource_registry.extract_texture_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(slot);
        }
    }

    /// Reclaim all descriptor slots for a destroyed sampler handle.
    pub(crate) fn reclaim_sampler_slots(&mut self, handle: SamplerHandle) {
        let slots = self.resource_registry.extract_sampler_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(slot);
        }
    }

    /// Reclaim bindless slots for a destroyed acceleration structure.
    pub(crate) fn reclaim_accel_slots(&mut self, handle: AccelerationStructureHandle) {
        let slots = self.resource_registry.extract_accel_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(slot);
        }
    }

    /// Same as [`Self::bindless_retirement_requirements_for_buffer`] but for an AS handle.
    pub(crate) fn bindless_retirement_requirements_for_accel(
        &self,
        handle: AccelerationStructureHandle,
        base: Vec<(super::ContextHandle, u64)>,
    ) -> Vec<(super::ContextHandle, u64)> {
        let slots = self.resource_registry.accel_slot_keys(handle);
        self.merge_slot_requirements(&slots, base)
    }

    /// Return pending slots to the free list once every referencing context has retired.
    ///
    /// Takes a pre-snapshotted map of `(context_handle → completed_timeline_value)` rather
    /// than querying semaphores directly, so this method is safe to call while holding the
    /// descriptors lock without creating a semaphore-query → descriptors-lock ordering hazard.
    /// A missing entry means the context has been destroyed and is considered fully retired.
    pub(crate) fn drain_ready_slot_reclamations(
        &mut self,
        completed_values: &HashMap<super::ContextHandle, u64>,
    ) {
        let mut i = 0;
        while let Some(pending) = self.pending_slot_reclamations.get(i) {
            let gpu_ready = pending.requirements.iter().all(|(ctx_id, required_seq)| {
                completed_values
                    .get(ctx_id)
                    .is_none_or(|&v| v >= *required_seq)
            });
            if gpu_ready {
                let entry = self.pending_slot_reclamations.swap_remove(i);
                self.resource_registry.free_slot(entry.slot);
            } else {
                i += 1;
            }
        }
    }

    /// Per-context requirements that must retire before a buffer's GPU resource can be
    /// released: `base` merged with every live `slot_last_seen` entry for this buffer's
    /// bindless slots.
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
        slots: &[SlotKey],
        base: Vec<(super::ContextHandle, u64)>,
    ) -> Vec<(super::ContextHandle, u64)> {
        let mut merged: HashMap<super::ContextHandle, u64> = base.into_iter().collect();
        for &slot in slots {
            if let Some(map) = self.slot_last_seen.get(&slot) {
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

/// Snapshot the completed timeline value for every context belonging to `for_device`.
///
/// Call this **before** locking the descriptors so `drain_ready_slot_reclamations` has the
/// retirement data it needs without touching live context state while the descriptors lock is held.
pub(super) fn snapshot_context_completed_values(
    device: &sys::Device,
    contexts: &SharedContextMap,
    for_device: super::DeviceHandle,
) -> HashMap<super::ContextHandle, u64> {
    contexts
        .read_unpoisoned()
        .iter()
        .filter_map(|(&id, sc_arc)| {
            let sc = sc_arc.lock_unpoisoned();
            if sc.device != for_device {
                return None;
            }
            let v = unsafe {
                device
                    .get_semaphore_counter_value(sc.timeline_semaphore)
                    .unwrap_or(0)
            };
            Some((id, v))
        })
        .collect()
}

/// Binding indices within the global bindless descriptor set
/// Organized by ACCESS PATTERN:
///
///   0: SCATTERED - Any thread reads/writes any address. No coherence assumptions.
///   1: BROADCAST - All threads read same address. Hardware optimizes for this.
///   2: INTERPOLATED - Hardware filtering between neighboring elements (texture units).
///   3: `DIRECT_SPATIAL` - 2D/3D indexing without filtering. Read/write.
///   4: `FILTER_CONFIG` - Not data. Configuration for interpolated access.
///
/// These map to Vulkan descriptor types, but the access pattern is what matters.
pub mod bindless_bindings {
    /// Scattered access: any thread, any address, read/write
    /// Maps to: `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`
    /// Slang: `StructuredBuffer<T>`, `RWStructuredBuffer<T>`
    pub const SCATTERED: u32 = 0;

    /// Broadcast access: all threads same address, read-only (enables cache optimization)
    /// Maps to: `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER`
    /// Slang: `ConstantBuffer<T>`
    pub const BROADCAST: u32 = 1;

    /// Interpolated access: hardware filtering between neighbors (texture units)
    /// Maps to: `VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE`
    /// Slang: `Texture2D<T>` (read with sampler)
    pub const INTERPOLATED: u32 = 2;

    /// Direct spatial access: 2D/3D indexing without filtering, read/write
    /// Maps to: `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE`
    /// Slang: `RWTexture2D<T>`
    pub const DIRECT_SPATIAL: u32 = 3;

    /// Filter configuration: settings for interpolated access (not data)
    /// Maps to: `VK_DESCRIPTOR_TYPE_SAMPLER`
    /// Slang: `SamplerState`
    pub const FILTER_CONFIG: u32 = 4;
    /// Acceleration structures (ray query).
    /// Maps to: `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR`
    pub const ACCEL: u32 = 5;

    pub const STORAGE_BUFFERS: u32 = SCATTERED;
    pub const UNIFORM_BUFFERS: u32 = BROADCAST;
    pub const SAMPLED_IMAGES: u32 = INTERPOLATED;
    pub const STORAGE_IMAGES: u32 = DIRECT_SPATIAL;
    pub const SAMPLERS: u32 = FILTER_CONFIG;
}

pub use super::super::shared::{PushLayout, TOTAL_PUSH_BYTES};

use super::super::shared::SlotAllocator;

/// Bindless slots owned by one texture.
///
/// `sampled` is the SRV covering all mip levels; `storage[mip]` is the UAV of one mip level.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TextureSlots {
    pub sampled: Option<u32>,
    pub storage: Vec<u32>,
}

impl TextureSlots {
    /// Every slot key held, sampled first, then storage in mip order.
    fn keys(&self) -> Vec<SlotKey> {
        self.sampled
            .map(SlotKey::SampledTexture)
            .into_iter()
            .chain(self.storage.iter().copied().map(SlotKey::StorageImage))
            .collect()
    }
}

/// Handle-keyed maps of one [`ResourceRegistry`] shard.
#[derive(Default)]
struct HandleShard {
    buffers: HashMap<BufferHandle, (u32, bool)>,
    textures: HashMap<TextureHandle, TextureSlots>,
    samplers: HashMap<SamplerHandle, u32>,
    accels: HashMap<AccelerationStructureHandle, u32>,
}

const REGISTRY_SHARD_BITS: u32 = 4;
const REGISTRY_SHARD_COUNT: usize = 1 << REGISTRY_SHARD_BITS;
/// 2^64 / golden ratio: spreads consecutive handles across shards.
const SHARD_HASH_MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;

/// Registry for tracking bindless resource indices.
///
/// Each resource type has a [`SlotAllocator`] that prefers recycled free-list
/// slots before minting new indices, keeping the live counter bounded by
/// `MAX_BINDLESS_RESOURCES` under create/destroy churn.
///
/// Handle maps are split into [`REGISTRY_SHARD_COUNT`] shards selected by a
/// multiplicative hash of the handle. All methods take `&self`.
///
/// Lock order: a shard lock is a leaf. No other lock is taken while it is held,
/// and no method holds two shards at once.
#[derive(Default)]
pub struct ResourceRegistry {
    storage_buffer: SlotAllocator,
    uniform_buffer: SlotAllocator,
    sampled_texture: SlotAllocator,
    storage_image: SlotAllocator,
    sampler: SlotAllocator,
    accel: SlotAllocator,
    shards: [Mutex<HandleShard>; REGISTRY_SHARD_COUNT],
}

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

    pub fn register_buffer(&self, handle: BufferHandle, is_storage: bool) -> u32 {
        let index = if is_storage {
            self.storage_buffer.alloc()
        } else {
            self.uniform_buffer.alloc()
        };
        self.shard(handle)
            .buffers
            .insert(handle, (index, is_storage));
        index
    }

    /// Reserve storage-array indices `[0, min)` for frame-table protocol slots.
    pub fn ensure_storage_start(&self, min: u32) {
        self.storage_buffer.ensure_minimum_next(min);
    }

    /// Register the SRV slot of `handle`. A texture holds at most one.
    pub fn register_sampled_texture(&self, handle: TextureHandle) -> u32 {
        let index = self.sampled_texture.alloc();
        let previous = self
            .shard(handle)
            .textures
            .entry(handle)
            .or_default()
            .sampled
            .replace(index);
        debug_assert!(
            previous.is_none(),
            "texture {handle} registered a second sampled slot"
        );
        index
    }

    /// Register the UAV slot of the next mip level of `handle` (`storage[mip]` order).
    pub fn register_storage_texture(&self, handle: TextureHandle) -> u32 {
        let index = self.storage_image.alloc();
        self.shard(handle)
            .textures
            .entry(handle)
            .or_default()
            .storage
            .push(index);
        index
    }

    pub fn register_sampler(&self, handle: SamplerHandle) -> u32 {
        let index = self.sampler.alloc();
        self.shard(handle).samplers.insert(handle, index);
        index
    }

    pub fn register_accel(&self, handle: AccelerationStructureHandle) -> u32 {
        let index = self.accel.alloc();
        self.shard(handle).accels.insert(handle, index);
        index
    }

    pub fn accel_slot_keys(&self, handle: AccelerationStructureHandle) -> Vec<SlotKey> {
        self.shard(handle)
            .accels
            .get(&handle)
            .copied()
            .map_or_default(|index| vec![SlotKey::Accel(index)])
    }

    /// Remove an acceleration structure's handle mapping without recycling the slot.
    pub fn extract_accel_slots(&self, handle: AccelerationStructureHandle) -> Vec<SlotKey> {
        self.shard(handle)
            .accels
            .remove(&handle)
            .map_or_default(|index| vec![SlotKey::Accel(index)])
    }

    /// Bindless slot keys for `handle` without removing the registry entry.
    pub fn buffer_slot_keys(&self, handle: BufferHandle) -> Vec<SlotKey> {
        self.shard(handle)
            .buffers
            .get(&handle)
            .map_or_else(Vec::new, |&(index, is_storage)| {
                vec![if is_storage {
                    SlotKey::StorageBuffer(index)
                } else {
                    SlotKey::UniformBuffer(index)
                }]
            })
    }

    /// Bindless slot keys for `handle` without removing the registry entry.
    pub fn texture_slot_keys(&self, handle: TextureHandle) -> Vec<SlotKey> {
        self.shard(handle)
            .textures
            .get(&handle)
            .map_or_default(TextureSlots::keys)
    }

    /// Remove a buffer's handle mapping and return its slot key without recycling.
    pub fn extract_buffer_slots(&self, handle: BufferHandle) -> Vec<SlotKey> {
        let removed = self.shard(handle).buffers.remove(&handle);
        removed
            .map(|(index, is_storage)| {
                if is_storage {
                    SlotKey::StorageBuffer(index)
                } else {
                    SlotKey::UniformBuffer(index)
                }
            })
            .into_iter()
            .collect()
    }

    /// Remove a texture's handle mapping and return all its slot keys without recycling.
    pub fn extract_texture_slots(&self, handle: TextureHandle) -> Vec<SlotKey> {
        self.shard(handle)
            .textures
            .remove(&handle)
            .map_or_default(|slots| slots.keys())
    }

    pub fn free_slot(&self, key: SlotKey) {
        match key {
            SlotKey::StorageBuffer(i) => self.storage_buffer.free(i),
            SlotKey::UniformBuffer(i) => self.uniform_buffer.free(i),
            SlotKey::SampledTexture(i) => self.sampled_texture.free(i),
            SlotKey::StorageImage(i) => self.storage_image.free(i),
            SlotKey::Sampler(i) => self.sampler.free(i),
            SlotKey::Accel(i) => self.accel.free(i),
        }
    }

    /// Remove a sampler's handle mapping and return its slot key without recycling.
    pub fn extract_sampler_slots(&self, handle: SamplerHandle) -> Vec<SlotKey> {
        self.shard(handle)
            .samplers
            .remove(&handle)
            .map_or_else(Vec::new, |index| vec![SlotKey::Sampler(index)])
    }

    #[cfg(test)]
    pub fn unregister_sampler(&self, handle: SamplerHandle) {
        let removed = self.shard(handle).samplers.remove(&handle);
        if let Some(index) = removed {
            self.sampler.free(index);
        }
    }

    /// Number of available (allocatable) slots in the given category.
    pub fn available_slots(&self, category: crate::types::ResourceCategory) -> u32 {
        let allocator = match category {
            crate::types::ResourceCategory::Scattered => &self.storage_buffer,
            crate::types::ResourceCategory::Broadcast => &self.uniform_buffer,
            crate::types::ResourceCategory::Texture => &self.sampled_texture,
            crate::types::ResourceCategory::StorageImage => &self.storage_image,
            crate::types::ResourceCategory::Sampler => &self.sampler,
            crate::types::ResourceCategory::Accel => &self.accel,
        };
        MAX_BINDLESS_RESOURCES.saturating_sub(allocator.live_count())
    }
}

#[cfg(test)]
mod registry_tests {
    use super::*;

    fn free_buffer_slots(reg: &ResourceRegistry, handle: BufferHandle) {
        for key in reg.extract_buffer_slots(handle) {
            reg.free_slot(key);
        }
    }

    fn free_texture_slots(reg: &ResourceRegistry, handle: TextureHandle) {
        for key in reg.extract_texture_slots(handle) {
            reg.free_slot(key);
        }
    }

    /// Simulate the per-frame create/destroy churn that transient pool consumers generate for transient
    /// pool-view storage buffers. The counter must stay bounded — well below
    /// `MAX_BINDLESS_RESOURCES` — even after far more iterations than the heap limit.
    #[test]
    fn storage_buffer_slots_recycled_under_churn() {
        let reg = ResourceRegistry::new();
        for i in 0..50_000u64 {
            let handle = i as BufferHandle;
            reg.register_buffer(handle, true);
            free_buffer_slots(&reg, handle);
        }
        assert_eq!(
            reg.storage_buffer.next_fresh(),
            1,
            "storage buffer counter grew; slot recycling not working"
        );
        assert_eq!(reg.storage_buffer.free_count(), 1);
    }

    /// Uniform buffer (non-storage) slots must recycle independently.
    #[test]
    fn uniform_buffer_slots_recycled_under_churn() {
        let reg = ResourceRegistry::new();
        for i in 0..50_000u64 {
            let handle = i as BufferHandle;
            reg.register_buffer(handle, false);
            free_buffer_slots(&reg, handle);
        }
        assert_eq!(
            reg.uniform_buffer.next_fresh(),
            1,
            "uniform buffer counter grew; slot recycling not working"
        );
    }

    /// Sampled textures (non-storage) must recycle their indices.
    #[test]
    fn sampled_texture_slots_recycled_under_churn() {
        let reg = ResourceRegistry::new();
        for i in 0..50_000u64 {
            let handle = i as TextureHandle;
            reg.register_sampled_texture(handle);
            free_texture_slots(&reg, handle);
        }
        assert_eq!(reg.sampled_texture.next_fresh(), 1);
        assert_eq!(reg.sampled_texture.free_count(), 1);
    }

    /// Storage images (`RWTexture2D`) must recycle their indices.
    #[test]
    fn storage_image_slots_recycled_under_churn() {
        let reg = ResourceRegistry::new();
        for i in 0..50_000u64 {
            let handle = i as TextureHandle;
            reg.register_storage_texture(handle);
            free_texture_slots(&reg, handle);
        }
        assert_eq!(reg.storage_image.next_fresh(), 1);
        assert_eq!(reg.storage_image.free_count(), 1);
    }

    /// `DirectInterpolated` textures hold a UAV slot and an SRV slot at once;
    /// extraction must return both so neither leaks.
    #[test]
    fn dual_access_texture_extracts_both_slots() {
        let reg = ResourceRegistry::new();
        let handle = 1 as TextureHandle;
        let storage = reg.register_storage_texture(handle);
        let sampled = reg.register_sampled_texture(handle);
        let expected = vec![
            SlotKey::SampledTexture(sampled),
            SlotKey::StorageImage(storage),
        ];

        assert_eq!(reg.texture_slot_keys(handle), expected);
        assert_eq!(reg.extract_texture_slots(handle), expected);
        assert_eq!(reg.extract_texture_slots(handle), Vec::<SlotKey>::new());
    }

    /// Dual-access churn must keep both counters bounded.
    #[test]
    fn dual_access_slots_recycled_under_churn() {
        let reg = ResourceRegistry::new();
        for i in 0..50_000u64 {
            let handle = i as TextureHandle;
            reg.register_storage_texture(handle);
            reg.register_sampled_texture(handle);
            free_texture_slots(&reg, handle);
        }
        assert_eq!(reg.storage_image.next_fresh(), 1);
        assert_eq!(reg.sampled_texture.next_fresh(), 1);
    }

    /// Each mip level owns its own UAV slot; all of them are extracted together.
    #[test]
    fn storage_slots_are_extracted_for_every_mip() {
        let reg = ResourceRegistry::new();
        let handle = 1 as TextureHandle;
        let slots: Vec<u32> = (0..3)
            .map(|_| reg.register_storage_texture(handle))
            .collect();

        assert_eq!(
            reg.texture_slot_keys(handle),
            slots
                .iter()
                .copied()
                .map(SlotKey::StorageImage)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            reg.extract_texture_slots(handle),
            slots
                .into_iter()
                .map(SlotKey::StorageImage)
                .collect::<Vec<_>>()
        );
    }

    /// Sampler slots must recycle independently.
    #[test]
    fn sampler_slots_recycled_under_churn() {
        let reg = ResourceRegistry::new();
        for i in 0..5_000u64 {
            let handle = i as SamplerHandle;
            reg.register_sampler(handle);
            reg.unregister_sampler(handle);
        }
        assert_eq!(reg.sampler.next_fresh(), 1);
        assert_eq!(reg.sampler.free_count(), 1);
    }

    /// Simultaneously-live resources must receive distinct indices.
    #[test]
    fn live_resources_get_distinct_indices() {
        const N: u64 = 64;
        let reg = ResourceRegistry::new();
        let mut indices: Vec<u32> = (0..N)
            .map(|i| reg.register_buffer(i as BufferHandle, true))
            .collect();
        indices.sort_unstable();
        indices.dedup();
        assert_eq!(
            indices.len(),
            usize::try_from(N).unwrap(),
            "duplicate indices assigned to live resources"
        );
    }

    /// The high-water mark of the monotonic counter must never exceed the number of
    /// concurrently-live resources, i.e. freed slots are reused before fresh ones are minted.
    #[test]
    fn high_water_mark_bounded_by_live_count() {
        const ROUNDS: u64 = 10_000;
        const LIVE: u64 = 8;
        let reg = ResourceRegistry::new();

        for i in 0..LIVE {
            reg.register_buffer(i as BufferHandle, true);
        }
        for i in LIVE..LIVE + ROUNDS {
            free_buffer_slots(&reg, (i - LIVE) as BufferHandle);
            reg.register_buffer(i as BufferHandle, true);
        }
        assert!(
            reg.storage_buffer.next_fresh() <= u32::try_from(LIVE).unwrap(),
            "counter ({}) exceeded live count ({LIVE}); slot recycling broken",
            reg.storage_buffer.next_fresh()
        );
    }

    #[test]
    fn slot_deferred_until_context_retires() {
        const SEQ: u64 = 5;
        const CTX_A: ContextHandle = 10;
        use crate::backend::ContextHandle;
        let reg = ResourceRegistry::new();
        let handle = 1u64 as BufferHandle;
        let slot = reg.register_buffer(handle, true);

        let slots = reg.extract_buffer_slots(handle);
        assert_eq!(slots, vec![SlotKey::StorageBuffer(slot)]);

        let mut pending = vec![PendingSlotReclamation {
            slot: SlotKey::StorageBuffer(slot),
            requirements: vec![(CTX_A, SEQ)],
        }];

        assert_eq!(reg.storage_buffer.free_count(), 0);

        let mut retired = HashMap::from([(CTX_A, 4u64)]);
        let mut i = 0;
        while i < pending.len() {
            let ready = pending[i]
                .requirements
                .iter()
                .all(|(ctx, seq)| retired.get(ctx).copied().unwrap_or(0) >= *seq);
            if ready {
                let entry = pending.swap_remove(i);
                reg.free_slot(entry.slot);
            } else {
                i += 1;
            }
        }
        assert_eq!(reg.storage_buffer.free_count(), 0);

        retired.insert(CTX_A, SEQ);
        i = 0;
        while i < pending.len() {
            let ready = pending[i]
                .requirements
                .iter()
                .all(|(ctx, seq)| retired.get(ctx).copied().unwrap_or(0) >= *seq);
            if ready {
                let entry = pending.swap_remove(i);
                reg.free_slot(entry.slot);
            } else {
                i += 1;
            }
        }
        assert_eq!(reg.storage_buffer.free_count(), 1);
    }

    #[test]
    fn slot_waits_for_all_referencing_contexts() {
        const CTX_B: ContextHandle = 2;
        const CTX_A: ContextHandle = 1;
        use crate::backend::ContextHandle;
        let reg = ResourceRegistry::new();
        let handle = 2u64 as BufferHandle;
        let slot = reg.register_buffer(handle, true);

        let mut pending = vec![PendingSlotReclamation {
            slot: SlotKey::StorageBuffer(slot),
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
                        reg.free_slot(entry.slot);
                    } else {
                        i += 1;
                    }
                }
            };

        drain_pending(&retired, &reg, &mut pending);
        assert_eq!(reg.storage_buffer.free_count(), 0);

        retired.insert(CTX_A, 3);
        drain_pending(&retired, &reg, &mut pending);
        assert_eq!(reg.storage_buffer.free_count(), 0);

        retired.insert(CTX_B, 7);
        drain_pending(&retired, &reg, &mut pending);
        assert_eq!(reg.storage_buffer.free_count(), 1);
    }
}

/// Information about a physical Vulkan device.
pub struct PhysicalDeviceInfo {
    pub handle: sys::PhysicalDevice,
    pub properties: sys::VkPhysicalDeviceProperties,
    pub adapter_id: u32,
    /// From physical-device features at enumeration (immutable for this adapter).
    pub supports_sparse_buffer: bool,
    /// From `VkPhysicalDeviceLimits::timestampComputeAndGraphics`.
    pub vk_timestamp_compute_and_graphics: bool,
    pub vk_timestamp_period_ns: f32,
    /// Ray-tracing (`VK_KHR_ray_query`, `VK_KHR_ray_tracing_pipeline` + acceleration structures)
    /// and mesh-shading (`VK_EXT_mesh_shader` `meshShader` / `taskShader`) feature bits.
    pub rt_mesh: super::device::RtMeshFeatures,
    /// dma-buf 取り込み拡張が 4 つとも利用可能。
    pub external_texture: bool,
    /// See [`crate::runtime::RuntimeCapabilities::subgroup_width`].
    pub subgroup_width: Option<u32>,
    /// See [`crate::runtime::RuntimeCapabilities::supported_sample_counts`].
    pub sample_support: crate::types::SampleSupport,
}

/// Per-context async submission stream (timeline, poller, command pool).
/// Max compute-capable queues allocated for per-context assignment at device create.
pub const MAX_CONTEXT_COMPUTE_QUEUES: u32 = 8;

pub struct SubmissionContext {
    pub device: super::DeviceHandle,
    /// Synthetic device-owner context for render-partition epoch stamps (no compute queue).
    pub is_device_owner: bool,
    /// Per-context compute queue (or device graphics queue for [`Self::is_device_owner`]).
    pub queue: sys::Queue,
    /// Queue family of [`Self::queue`] (compute family for normal contexts).
    #[expect(dead_code)]
    pub queue_family: u32,
    /// Index into [`LogicalDevice::compute_queues`] free list; `None` for device owner.
    pub queue_index: Option<usize>,
    /// Serialises `vkQueueSubmit2` on this context's queue.
    pub queue_lock: std::sync::Arc<std::sync::Mutex<()>>,
    pub timeline_semaphore: sys::Semaphore,
    /// Last device-global seq value submitted on this context.
    pub last_submitted_seq: u64,
    pub signal_queue: std::sync::Arc<crate::signal::SignalQueue>,
    pub fence_shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub fence_thread: Option<std::thread::JoinHandle<()>>,
    pub command_pool: sys::CommandPool,
    pub free_cmd_buffers: Vec<sys::CommandBuffer>,
    /// Command buffers to free once this context's timeline reaches the key.
    pub timeline_cmd_buffers: std::collections::HashMap<u64, Vec<sys::CommandBuffer>>,
    /// Runtime-queue render CBs (from [`LogicalDevice::command_pool`]) keyed by timeline value.
    pub graphics_timeline_cmd_buffers: std::collections::HashMap<u64, Vec<sys::CommandBuffer>>,
    /// Per-context staging belt for `DEVICE_LOCAL` `WriteBuffer` uploads.
    /// Pools `HOST_VISIBLE` chunks across submits so no staging memory is reused
    /// before its GPU copy finishes (keyed by this context's timeline values).
    pub staging_belt: super::staging::StagingBelt,
    /// Per-context pool for texture-upload staging buffers.
    /// Eliminates per-frame vkAllocateMemory / vkFreeMemory for `WriteTexture`.
    pub texture_staging_pool: super::staging::TextureStagingPool,
    /// Per-context deferred deletion queue.
    ///
    /// Holds resources whose GPU lifetime is bounded exclusively by **this**
    /// context's timeline semaphore (e.g. submit-internal temporaries).  Drained
    /// on each submit using the context timeline semaphore — never via `device_retired` —
    /// so no other context's progress can block reclaim here.
    ///
    /// Dispatch-batch arg buffers and other resources whose lifetime is bounded by
    /// this context's timeline only.
    pub deletion_queue: DeletionQueue,
    /// Per-context frame-table GPU resources and ring state (bindless slots 0/1).
    pub frame_table: SharedContextFrameTable,
    /// GPU profile readbacks deferred until the context timeline retires each submit TV.
    pub pending_gpu_profiles: Vec<(u64, super::pending_submit::VulkanGpuProfileWork)>,
}

/// Which timeline semaphore must reach a device-global submission value before that
/// value is considered retired. Independent per-context compute queues cannot share
/// a single max-over-contexts completion horizon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimelineWaitTarget {
    Context(super::ContextHandle),
    DeviceOwner,
}

/// Relation between per-context compute queues and the graphics queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeQueueTopology {
    /// Compute contexts own queues distinct from [`LogicalDevice::queue`].
    Dedicated,
    /// The graphics family exposes one queue: contexts share [`LogicalDevice::queue`]
    /// and [`LogicalDevice::queue_lock`].
    SharedWithGraphics,
}

bitflags::bitflags! {
    /// Optional Vulkan device extensions enabled on a [`LogicalDevice`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct EnabledDeviceExtensions: u8 {
        /// `VK_KHR_swapchain`; presentation is refused without it.
        const SWAPCHAIN = 1 << 0;
        /// `VK_EXT_pipeline_robustness`; pipeline creation only chains
        /// `VkPipelineRobustnessCreateInfo` when set.
        const PIPELINE_ROBUSTNESS = 1 << 1;
    }
}

/// A logical Vulkan device with associated resources.
pub struct LogicalDevice {
    pub device: sys::Device,
    pub physical_device: sys::PhysicalDevice,
    pub adapter_id: u32,
    pub queue: sys::Queue,
    pub queue_family: u32,
    /// Queue family used for per-context compute submits (may equal [`Self::queue_family`]).
    pub compute_queue_family: u32,
    /// Pool of compute-capable queues assigned to submission contexts.
    ///
    /// When [`Self::compute_queue_topology`] is [`ComputeQueueTopology::SharedWithGraphics`],
    /// every entry is the same handle as [`Self::queue`] (logical slots on a one-queue device).
    pub compute_queues: Vec<sys::Queue>,
    pub compute_queue_topology: ComputeQueueTopology,
    pub free_compute_queue_indices: std::sync::Mutex<std::collections::VecDeque<usize>>,
    /// Reusable primary command buffers for device-queue render submits.
    ///
    /// Also serialises allocate/free against [`Self::command_pool`] — see
    /// [`Self::acquire_device_cmd_buffer`].
    pub free_device_cmd_buffers: std::sync::Mutex<Vec<sys::CommandBuffer>>,
    /// Queue used for `vkQueueBindSparse` (often same as graphics).
    pub sparse_binding_queue: sys::Queue,
    /// Shared device-queue command pool. Externally synchronised via
    /// [`Self::free_device_cmd_buffers`] for allocate / free / recycle.
    pub command_pool: sys::CommandPool,

    /// Optional device extensions enabled at creation.
    pub enabled_extensions: EnabledDeviceExtensions,

    pub map_memory2: sys::ext::MapMemory2,
    /// Ray-tracing and mesh-shading features enabled on this device (optional).
    pub rt_mesh: super::device::RtMeshFeatures,
    /// dma-buf 取り込み拡張を有効化済み（取り込みは unix のみ）。
    #[cfg(unix)]
    pub external_texture: bool,
    pub accel_khr: Option<sys::ext::AccelerationStructure>,
    pub rtp_khr: Option<sys::ext::RayTracingPipeline>,
    pub mesh_ext: Option<sys::ext::MeshShader>,
    pub rt_shader_group_handle_size: u32,
    pub rt_shader_group_handle_alignment: u32,
    pub rt_shader_group_base_alignment: u32,

    /// Global descriptor pool for bindless resources
    pub bindless_descriptor_pool: Option<sys::DescriptorPool>,
    /// Global descriptor set layout for bindless resources
    pub bindless_descriptor_set_layout: Option<sys::DescriptorSetLayout>,
    /// Global descriptor set containing all bindless resources
    pub bindless_descriptor_set: Option<sys::DescriptorSet>,
    /// Bytes one storage descriptor addresses: `maxStorageBufferRange`, or less when the
    /// runtime narrows it. A larger buffer's own descriptor covers only its first window.
    pub storage_binding_range: std::sync::atomic::AtomicU64,
    /// Pipeline layout for bindless rendering (includes the global set)
    pub bindless_pipeline_layout: Option<sys::PipelineLayout>,
    /// Descriptor registry: `ResourceRegistry` + slot reference-tracking.
    /// `Arc` so Phase 5 can clone it out of `LogicalDevice` before dropping the
    /// global backend lock.
    pub descriptors: Arc<Mutex<DescriptorRegistry>>,
    /// Sharded bindless slot registry, shared with [`DescriptorRegistry`].
    /// Registration paths use it directly and never take [`Self::descriptors`].
    pub resource_registry: Arc<ResourceRegistry>,
    /// Deferred deletion queue for bindless-tracked buffer/texture destroys that may
    /// span more than one context. Keyed by per-context requirement snapshots.
    pub deletion_queue: Mutex<DeviceDeletionQueue>,
    /// Shared memory blocks of pooled textures.
    pub image_heaps: super::image_heap::ImageHeaps,
    /// Deferred Vk buffer frees, run after the descriptor registry lock is dropped.
    pub pending_buffer_gpu_releases: Mutex<Vec<PendingBufferGpuRelease>>,
    /// Runtime-global submission sequence (shared value space; contexts signal their own semaphores).
    /// `Arc` allows submit paths to clone the counter out before dropping device/state borrows
    /// (required for Phase 5 lock-free submit).
    pub timeline_next: Arc<AtomicU64>,
    /// Minimum completed horizon after a context is destroyed (never lowers `device_retired`).
    /// `AtomicU64` so `LogicalDevice` can be `Arc`-wrapped; updated with `fetch_max`.
    pub retired_floor: AtomicU64,
    /// Per global timeline value: which native semaphore must reach that value.
    pub timeline_wait_targets: Mutex<BTreeMap<u64, TimelineWaitTarget>>,
    /// Cached highest contiguous retired timeline value (≥ [`Self::retired_floor`]).
    pub timeline_retired: AtomicU64,

    /// Optional driver pipeline cache persisted to disk (`~/.cache/ngpu/pipeline_cache_<adapter>.bin`).
    pub pipeline_cache: sys::PipelineCache,

    /// Serialises all `vkQueueSubmit2` calls on this device's graphics/present queue.
    ///
    /// Per-context compute submits use [`SubmissionContext::queue_lock`] instead.
    pub queue_lock: Arc<Mutex<()>>,
    /// Live per-context compute queue locks (registered at context create, removed at destroy).
    /// [`Self::device_wait_idle_locked`] and [`Self::queues_wait_idle_locked`] acquire these
    /// alongside [`Self::queue_lock`] so idle calls do not race with compute submits.
    pub active_context_queue_locks: Mutex<Vec<Arc<Mutex<()>>>>,

    /// Timestamp query support (`VkPhysicalDeviceLimits::timestamp_compute_and_graphics`).
    pub vk_timestamp_compute_and_graphics: bool,
    pub vk_timestamp_period_ns: f32,

    /// Frame table for legacy `render_to_target` (no submission context).
    pub legacy_frame_table: Mutex<Option<SharedContextFrameTable>>,
    /// Async FIFO worker for `vkQueueSubmit2` (render thread enqueues, worker runs).
    pub submission_worker: Arc<super::super::submission_worker::SubmissionWorker>,
}

impl LogicalDevice {
    /// Graphics + compute family indices for `VK_SHARING_MODE_CONCURRENT`, or
    /// `None` when both use the same family (EXCLUSIVE is fine).
    ///
    /// Cross-family resources must be CONCURRENT (or use ownership-transfer barriers).
    /// Ngpu uses CONCURRENT so timeline waits alone order access between context
    /// compute queues and the device graphics/present queue.
    pub(crate) const fn concurrent_queue_families(&self) -> Option<[u32; 2]> {
        if self.compute_queue_family == self.queue_family {
            None
        } else {
            Some([self.queue_family, self.compute_queue_family])
        }
    }

    pub(crate) fn register_active_compute_queue_lock(&self, lock: Arc<Mutex<()>>) {
        self.active_context_queue_locks.lock_unpoisoned().push(lock);
    }

    pub(crate) fn unregister_active_compute_queue_lock(&self, lock: &Arc<Mutex<()>>) {
        let mut locks = self.active_context_queue_locks.lock_unpoisoned();
        if let Some(i) = locks.iter().position(|l| Arc::ptr_eq(l, lock)) {
            locks.swap_remove(i);
        }
    }

    /// `vkMapMemory2KHR` — core in Vulkan 1.4. Struct-based API that replaces `vkMapMemory`.
    pub unsafe fn map_memory2(
        &self,
        memory: sys::DeviceMemory,
        offset: sys::VkDeviceSize,
        size: sys::VkDeviceSize,
    ) -> sys::Result<*mut core::ffi::c_void> {
        let info = sys::vk_struct!(sys::VkMemoryMapInfo {
            memory: memory.raw(),
            offset: offset,
            size: size
        });
        unsafe { self.map_memory2.map_memory2(&info) }
    }

    /// `vkUnmapMemory2KHR` — core in Vulkan 1.4. Returns `VkResult` (unlike legacy `vkUnmapMemory`).
    pub unsafe fn unmap_memory2(&self, memory: sys::DeviceMemory) -> sys::Result<()> {
        let info = sys::vk_struct!(sys::VkMemoryUnmapInfo {
            memory: memory.raw()
        });
        unsafe { self.map_memory2.unmap_memory2(&info) }
    }

    /// `vkDeviceWaitIdle` under all queue submit locks: externally synchronized like queue submits.
    pub(crate) fn device_wait_idle_locked(&self) -> sys::Result<()> {
        let _graphics_guard = self.queue_lock.lock_unpoisoned();
        let arcs = {
            let mut locks = self.active_context_queue_locks.lock_unpoisoned().clone();
            locks.sort_by_key(|l| Arc::as_ptr(l) as usize);
            locks
        };
        let _compute_guards: Vec<_> = arcs
            .iter()
            .filter(|arc| !Arc::ptr_eq(arc, &self.queue_lock))
            .map(|arc| arc.lock_unpoisoned())
            .collect();
        unsafe { self.device.device_wait_idle() }
    }

    /// Idle the graphics/present queue and every compute queue in the context pool.
    ///
    /// Prefer this over graphics-only `queue_wait_idle` when tearing down surfaces or
    /// other resources that may still be referenced from per-context compute work.
    pub(crate) fn queues_wait_idle_locked(&self) -> sys::Result<()> {
        let _graphics_guard = self.queue_lock.lock_unpoisoned();
        let arcs = {
            let mut locks = self.active_context_queue_locks.lock_unpoisoned().clone();
            locks.sort_by_key(|l| Arc::as_ptr(l) as usize);
            locks
        };
        let _compute_guards: Vec<_> = arcs
            .iter()
            .filter(|arc| !Arc::ptr_eq(arc, &self.queue_lock))
            .map(|arc| arc.lock_unpoisoned())
            .collect();
        unsafe {
            self.device.queue_wait_idle(self.queue)?;
            for &q in &self.compute_queues {
                self.device.queue_wait_idle(q)?;
            }
        }
        Ok(())
    }

    /// Drain async submits, then wait on all queues under queue submit locks.
    pub(crate) fn synchronized_device_wait_idle(&self) -> sys::Result<()> {
        let _ = self.submission_worker.flush();
        let _ = self.submission_worker.check_error();
        self.device_wait_idle_locked()
    }

    /// Drain async submits, then idle the graphics/present queue under `queue_lock`.
    pub(crate) fn synchronized_queue_wait_idle(&self) -> sys::Result<()> {
        let _ = self.submission_worker.flush();
        let _ = self.submission_worker.check_error();
        let _guard = self.queue_lock.lock_unpoisoned();
        unsafe { self.device.queue_wait_idle(self.queue) }
    }

    /// `vkQueueSubmit` under worker drain + `queue_lock` (safe vs submission worker).
    pub(crate) fn synchronized_queue_submit(
        &self,
        submit_infos: &[sys::VkSubmitInfo],
        fence: sys::Fence,
    ) -> sys::Result<()> {
        let _ = self.submission_worker.flush();
        let _ = self.submission_worker.check_error();
        let _guard = self.queue_lock.lock_unpoisoned();
        unsafe { self.device.queue_submit(self.queue, submit_infos, fence) }
    }

    /// `vkQueueSubmit2` under worker drain + `queue_lock` (safe vs submission worker).
    pub(crate) fn synchronized_queue_submit2(
        &self,
        submit_infos: &[sys::VkSubmitInfo2],
        fence: sys::Fence,
    ) -> sys::Result<()> {
        let _ = self.submission_worker.flush();
        let _ = self.submission_worker.check_error();
        let _guard = self.queue_lock.lock_unpoisoned();
        unsafe { self.device.queue_submit2(self.queue, submit_infos, fence) }
    }

    /// Acquire a primary command buffer from [`Self::command_pool`].
    ///
    /// Recycles from [`Self::free_device_cmd_buffers`] when possible. Allocation and the
    /// free-list share one mutex so concurrent one-shot paths (texture/buffer uploads,
    /// layout transitions) cannot race `vkAllocateCommandBuffers` /
    /// `vkFreeCommandBuffers` on the shared device pool (Vulkan external sync).
    pub(crate) fn acquire_device_cmd_buffer(&self) -> anyhow::Result<sys::CommandBuffer> {
        let mut out = self.allocate_device_cmd_buffers(1)?;
        out.pop()
            .ok_or_else(|| anyhow::anyhow!("command buffer allocation returned no buffer"))
    }

    /// Acquire `count` primary command buffers from [`Self::command_pool`].
    pub(crate) fn allocate_device_cmd_buffers(
        &self,
        count: u32,
    ) -> anyhow::Result<Vec<sys::CommandBuffer>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut free = self.free_device_cmd_buffers.lock_unpoisoned();
        let mut out = Vec::with_capacity(count as usize);
        while out.len() < count as usize {
            if let Some(cb) = free.pop() {
                out.push(cb);
            } else {
                break;
            }
        }
        let need = count as usize - out.len();
        if need > 0 {
            let alloc_info = sys::vk_struct!(sys::VkCommandBufferAllocateInfo {
                commandPool: self.command_pool.raw(),
                level: sys::VkCommandBufferLevel::COMMAND_BUFFER_LEVEL_PRIMARY,
                commandBufferCount: sat_u32(need)
            });
            let cbs = unsafe { self.device.allocate_command_buffers(&alloc_info) }
                .map_err(|e| anyhow::anyhow!("Failed to allocate device command buffers: {e:?}"))?;
            out.extend(cbs);
        }
        Ok(out)
    }

    /// Return a device-pool command buffer for reuse (pool has `RESET_COMMAND_BUFFER`).
    pub(crate) fn recycle_device_cmd_buffer(&self, cb: sys::CommandBuffer) {
        self.free_device_cmd_buffers.lock_unpoisoned().push(cb);
    }

    /// Return several device-pool command buffers for reuse.
    pub(crate) fn recycle_device_cmd_buffers(&self, cbs: &[sys::CommandBuffer]) {
        self.free_device_cmd_buffers
            .lock_unpoisoned()
            .extend_from_slice(cbs);
    }

    /// Free device-pool command buffers under the same lock as allocate/recycle.
    pub(crate) fn free_device_cmd_buffers_now(&self, cbs: &[sys::CommandBuffer]) {
        if cbs.is_empty() {
            return;
        }
        let _guard = self.free_device_cmd_buffers.lock_unpoisoned();
        unsafe {
            self.device.free_command_buffers(self.command_pool, cbs);
        }
    }
}

bitflags::bitflags! {
    /// Role and backing of a [`BufferState`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct BufferStateFlags: u8 {
        /// Storage buffer (vs uniform buffer).
        const STORAGE = 1 << 0;
        /// View into another buffer; the `VkBuffer` and memory are not freed on destroy.
        const VIEW = 1 << 1;
        /// Sub-allocated from [`crate::backend::GpuBackendMut::create_transient_heap`]; `memory` is shared.
        const TRANSIENT_HEAP_SUBALLOC = 1 << 2;
        /// Device-local storage using sparse binding (`VkBuffer` sparse flags; no single `memory`).
        const SPARSE = 1 << 3;
        /// Grant-read staging buffer (host-visible, persistently mapped; no bindless slot).
        const WITHDRAW_STAGING = 1 << 4;
    }
}

impl BufferStateFlags {
    /// Flags of an owned buffer: [`Self::STORAGE`] when `is_storage`, otherwise empty.
    #[must_use]
    pub const fn owned(is_storage: bool) -> Self {
        if is_storage {
            Self::STORAGE
        } else {
            Self::empty()
        }
    }
}

/// GPU buffer state.
#[derive(Clone)]
pub struct BufferState {
    pub device_handle: DeviceHandle,
    pub buffer: sys::Buffer,
    pub memory: sys::DeviceMemory,
    /// Logical byte size (descriptor range, bounds checks).
    pub size: u64,
    /// Bytes reserved in the `VkBuffer` (`>= size` when oversize allocations are used).
    pub allocation_size: u64,
    /// Index in the global bindless descriptor set (if bindless enabled)
    pub bindless_index: Option<u32>,
    /// Role and backing of the buffer.
    pub state: BufferStateFlags,
    /// Structured-buffer / uniform element stride from buffer creation (retained for future validation).
    pub element_stride: Option<u32>,
    /// `HOST_VISIBLE` staging buffer for `DEVICE_LOCAL` storage buffers (CPU upload/readback)
    pub staging_buffer: Option<sys::Buffer>,
    pub staging_memory: Option<sys::DeviceMemory>,
    /// Set when the buffer was created with [`crate::types::BufferFlags::CPU_READABLE`]:
    /// persistent host mapping of the entire buffer for CPU read/write.
    /// Opaque address of the persistent `map_memory2` region for `CPU_READABLE` storage.
    /// Stored as [`usize`] so `BufferState` is `Send`/`Sync` for `GpuBackendMut` (raw pointers and
    /// `NonNull` are not in this environment).
    pub host_mapped: Option<usize>,
    /// Mirror of create-time flags.
    pub flags: crate::types::BufferFlags,
    /// Alignment from `VkMemoryRequirements::alignment` when [`BufferStateFlags::SPARSE`]; `0` otherwise.
    pub sparse_block_size: u64,
    /// Per sparse page: physical backing from the page pool (`None` = unbound tile).
    pub sparse_pages: Vec<Option<(sys::DeviceMemory, sys::VkDeviceSize)>>,
    pub texture_copy_footprint: Option<crate::backend::TextureCopyFootprint>,
}

/// Shader module state with cached compiled stages.
pub struct ShaderState {
    pub device_handle: DeviceHandle,
    pub slang_source: String,
    /// Search paths for Slang module resolution
    pub search_paths: Vec<String>,
    /// Extra preprocessor defines (e.g. msaa, msaa8)
    pub defines: Vec<(String, String)>,
    /// Per-shader Slang optimization level
    pub optimization_level: crate::types::OptimizationLevel,
    /// Cached compiled vertex shader module
    pub vertex_module: Option<sys::ShaderModule>,
    /// Cached compiled fragment shader module
    pub fragment_module: Option<sys::ShaderModule>,
    /// Cached compiled compute shader module
    pub compute_module: Option<sys::ShaderModule>,
    /// Cached modules for ray-tracing / mesh / amplification stages.
    pub extra_modules: HashMap<crate::slang::SlangStage, sys::ShaderModule>,
    /// Reflection data for bindless rendering (`ParameterBlock` layouts)
    pub reflection: Option<crate::slang::ShaderReflection>,
    /// Pending struct layout validation on first stage compile; cleared after success.
    pub layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    pub stage_slot_remaps: HashMap<crate::slang::SlangStage, HashMap<String, u32>>,
    pub remapped_modules: HashMap<(u32, u64), sys::ShaderModule>,
}

/// Graphics pipeline state.
#[expect(dead_code)]
pub struct PipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline: sys::Pipeline,
    pub layout: sys::PipelineLayout,
    /// Whether this pipeline owns its layout (false when using `bindless_pipeline_layout`)
    pub owns_layout: bool,
    /// `ParameterBlock` layouts from shader reflection (for bindless rendering)
    pub parameter_block_layouts: Vec<crate::slang::ParameterBlockLayout>,
    /// Per push-constant slot category expectations from shader analysis.
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    /// Per push-constant slot expected element stride (bytes) from reflection.
    pub binding_element_strides: Vec<Option<u32>>,
    /// Human-readable identifier for debugging.
    pub shader_debug_name: String,
    /// True when this PSO is mesh (+ optional task) rather than vertex/fragment.
    pub is_mesh: bool,
}

/// Compute pipeline state.
#[expect(dead_code)]
pub struct ComputePipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline: sys::Pipeline,
    pub layout: sys::PipelineLayout,
    /// Whether this pipeline owns its layout (false when using `bindless_pipeline_layout`)
    pub owns_layout: bool,
    /// `ParameterBlock` layouts from shader reflection (for bindless rendering)
    pub parameter_block_layouts: Vec<crate::slang::ParameterBlockLayout>,
    /// Per push-constant slot category expectations from shader analysis.
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    /// Per push-constant slot expected element stride (bytes) from reflection.
    pub binding_element_strides: Vec<Option<u32>>,
    /// Human-readable identifier for debugging.
    pub shader_debug_name: String,
}

/// Ray-tracing pipeline plus internally allocated shader-binding table.
pub struct RayTracingPipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline: sys::Pipeline,
    pub layout: sys::PipelineLayout,
    pub sbt_buffer: sys::Buffer,
    pub sbt_memory: sys::DeviceMemory,
    pub raygen: sys::VkStridedDeviceAddressRegionKHR,
    pub miss: sys::VkStridedDeviceAddressRegionKHR,
    pub hit: sys::VkStridedDeviceAddressRegionKHR,
    pub callable: sys::VkStridedDeviceAddressRegionKHR,
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
}

/// Multisampled color image, resting in `COLOR_ATTACHMENT_OPTIMAL` once initialized.
pub struct MsaaAttachment {
    pub image: sys::Image,
    pub memory: sys::DeviceMemory,
    pub view: sys::ImageView,
    pub initialized: std::sync::atomic::AtomicBool,
}

/// GPU render target state.
pub struct RenderTargetState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    /// Color attachments as sampled textures in the texture table, in attachment order.
    /// Owned by this render target; destroyed with it.
    pub colors: Vec<TextureHandle>,
    /// Multisampled images rendered into and resolved to `colors`; empty without MSAA.
    pub msaa: Vec<MsaaAttachment>,
    /// Depth buffer (optional)
    pub depth_format: Option<DepthFormat>,
    pub depth_image: Option<sys::Image>,
    pub depth_memory: Option<sys::DeviceMemory>,
    pub depth_view: Option<sys::ImageView>,
    /// Whether a recorded pass has left the depth image in
    /// `DEPTH_STENCIL_ATTACHMENT_OPTIMAL` with defined contents. `false` while
    /// the image still rests in its creation layout (`UNDEFINED`), so a
    /// load-style pass must transition from `UNDEFINED` instead.
    pub depth_initialized: std::sync::atomic::AtomicBool,
    /// Command buffer for rendering (legacy `render_to_target` path).
    #[cfg_attr(
        not(any(test, target_os = "macos", target_os = "ios")),
        expect(dead_code, reason = "read by the legacy render_to_target path")
    )]
    pub command_buffer: sys::CommandBuffer,
}

/// Every `VkImageView` a texture owns. Created and destroyed as one unit so that
/// adding a view cannot leak it on any destruction path.
///
/// `sampled` covers all mip levels. `storage[mip]` covers one mip level and exists
/// only for images created with `STORAGE` usage.
#[derive(Debug, Clone)]
pub struct TextureViews {
    pub sampled: sys::ImageView,
    pub storage: Vec<sys::ImageView>,
}

impl TextureViews {
    /// Destroy every view.
    ///
    /// # Safety
    /// `device` must be the device that created the views, no pending GPU work may
    /// reference them, and `self` must not be used afterwards.
    pub unsafe fn destroy_all(&self, device: &sys::Device) {
        unsafe {
            device.destroy_image_view(self.sampled);
            for &view in &self.storage {
                device.destroy_image_view(view);
            }
        }
    }
}

/// GPU texture state.
pub struct TextureState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub image: sys::Image,
    pub memory: sys::DeviceMemory,
    pub views: TextureViews,
    /// Number of mip levels of `image`.
    pub mip_levels: u32,
    /// Staging buffer for texture uploads
    pub staging_buffer: Option<sys::Buffer>,
    pub staging_memory: Option<sys::DeviceMemory>,
    /// Storage-image (UAV) slots in the global bindless descriptor set, indexed by mip level.
    /// Empty for sampled-only textures.
    pub storage_indices: Vec<u32>,
    /// Sampled-texture (SRV) slot covering all mip levels, if the texture has one.
    pub sampled_bindless_index: Option<u32>,
    /// Current image layout, shared by every mip level (for subregion writes / transitions).
    pub current_layout: AtomicI32,
    /// `true` when the image was created with `STORAGE` usage (`TextureKind::Direct` /
    /// `DirectInterpolated`) and *not* sampled-only. Storage images that lack
    /// `SAMPLED` usage must never be transitioned to `SHADER_READ_ONLY_OPTIMAL`
    /// (VUID-VkImageMemoryBarrier2-oldLayout-01211); their settled read layout is
    /// `GENERAL`. Pure-sampled (`Interpolated`) images settle to `SHADER_READ_ONLY_OPTIMAL`.
    pub is_storage_image: bool,
    /// Slot of a shared image heap; `memory` is then the heap's block, shared with other images.
    pub heap_slot: Option<super::image_heap::Slot>,
    /// 外部画像の共有所有者。`Some` のとき `image` / `memory` は本状態が破棄しない。
    pub external_owner: Option<std::sync::Arc<ExternalImageOwner>>,
    /// Human-readable name from [`Texture::set_debug_name`], for layout diagnostics.
    pub debug_name: Mutex<Option<String>>,
}

impl TextureState {
    /// Subresource range of every mip level. All layout transitions use this range, because
    /// the image keeps a single layout.
    pub const fn full_range() -> sys::VkImageSubresourceRange {
        sys::VkImageSubresourceRange {
            aspectMask: sys::ImageAspect::COLOR.bits(),
            baseMipLevel: 0,
            levelCount: sys::VK_REMAINING_MIP_LEVELS,
            baseArrayLayer: 0,
            layerCount: 1,
        }
    }

    /// Texel extent of `mip_level`, or `None` when the image has no such level.
    pub fn mip_extent(&self, mip_level: u32) -> Option<(u32, u32)> {
        (mip_level < self.mip_levels).then(|| {
            (
                (self.width >> mip_level).max(1),
                (self.height >> mip_level).max(1),
            )
        })
    }

    /// Bindless slot for `mip_level`: the UAV of that level, or for a texture without
    /// storage slots the SRV when `mip_level` is 0.
    pub fn bindless_slot(&self, mip_level: u32) -> Option<u32> {
        let storage = usize::try_from(mip_level)
            .ok()
            .and_then(|level| self.storage_indices.get(level).copied());
        storage.or(if mip_level == 0 {
            self.sampled_bindless_index
        } else {
            None
        })
    }

    /// The layout this image should rest in after a transfer write makes it
    /// available to shaders. Storage images (created without `SAMPLED` usage in the
    /// pure case) must use `GENERAL`; transitioning them to `SHADER_READ_ONLY_OPTIMAL`
    /// violates VUID-VkImageMemoryBarrier2-oldLayout-01211. Sampled-only images
    /// (`Interpolated`) use `SHADER_READ_ONLY_OPTIMAL`. `DirectInterpolated` is a
    /// storage image whose sampled descriptor is also registered as `GENERAL`, so it
    /// settles to `GENERAL` as well.
    pub const fn settled_shader_read_layout(&self) -> sys::VkImageLayout {
        if self.is_storage_image {
            sys::VkImageLayout::IMAGE_LAYOUT_GENERAL
        } else {
            sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        }
    }

    pub fn image_layout(&self) -> sys::VkImageLayout {
        sys::VkImageLayout::from_raw(self.current_layout.load(Ordering::Relaxed))
            .unwrap_or(sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED)
    }

    pub fn set_image_layout(&self, layout: sys::VkImageLayout) {
        self.current_layout.store(layout as i32, Ordering::Relaxed);
    }
}

/// GPU sampler state.
pub struct SamplerState {
    pub device_handle: DeviceHandle,
    pub sampler: sys::Sampler,
    /// Index in the global bindless descriptor set (if bindless enabled)
    pub bindless_index: Option<u32>,
}

/// GPU acceleration structure (BLAS or TLAS).
pub struct AccelState {
    pub device_handle: DeviceHandle,
    pub kind: sys::VkAccelerationStructureTypeKHR,
    pub buffer: sys::Buffer,
    pub memory: sys::DeviceMemory,
    pub as_handle: sys::AccelerationStructureHandle,
    pub device_address: u64,
    pub bindless_index: Option<u32>,
    pub scratch: sys::Buffer,
    pub scratch_memory: sys::DeviceMemory,
    pub max_primitives: u32,
}

/// Maximum number of frames that can be in-flight at once.
pub const MAX_FRAMES_IN_FLIGHT: usize = 3;

/// Per-frame synchronization resources for proper swapchain pipelining.
pub struct FrameSync {
    pub command_buffer: sys::CommandBuffer,
    /// Recorded fresh each present with `ONE_TIME_SUBMIT` to copy the per-slot
    /// scratch texture into the acquired swapchain image (scratch→swapchain
    /// blit path). This is WSI work, separate from runtime-owned compute
    /// submissions.
    pub copy_command_buffer: sys::CommandBuffer,
    pub image_available_semaphore: sys::Semaphore,
    /// Signaled by Submit 1 (render work) and consumed by Submit 2 (present
    /// barrier) in the *graphics* (render-pass) present path only.
    pub work_done_semaphore: sys::Semaphore,
    pub render_finished_semaphore: sys::Semaphore,
    pub in_flight_fence: sys::Fence,
    /// True when `in_flight_fence` has been submitted to the queue and not yet waited on.
    /// Only the render (graphics) path submits this fence; the compute path does not.
    /// `acquire()` must check this before calling `wait_for_fences` to avoid hanging
    /// when the slot was last used via the compute path.
    pub fence_pending: bool,
    /// Set after `surface_render` submits the graphics command buffer. Compute-only
    /// presentation uses the scratch-texture copy path in `present` instead (see
    /// `surface::present`).
    pub render_pass_submitted: bool,
    /// Runtime timeline value signaled for this frame slot's final frame work.
    /// Consumed when presenting.
    pub frame_timeline_value: Option<u64>,
    /// Persistent cache of the last compute timeline value signaled for this frame slot.
    /// Unlike `frame_timeline_value`, this is not consumed when presenting.
    pub last_compute_timeline_value: u64,
    /// Timeline value signaled by the WSI copy submit.  Used by `acquire()` to
    /// ensure the scratch texture's copy-read has completed before the slot is
    /// reused for new compute writes.  Higher than `frame_timeline_value` when
    /// the scratch-texture path is active.
    pub copy_timeline_value: Option<u64>,
}

/// A device-local scratch texture used as the compute render target for one
/// frame slot.  Compute shaders write to this image each frame; at present
/// time it is copied into the acquired swapchain image, decoupling the frame's
/// render phase from WSI image availability entirely.
pub struct ScratchTextureSlot {
    pub image: sys::Image,
    pub memory: sys::DeviceMemory,
    /// Bindless storage-image handle.  Equal to the index in `TextureState`
    /// so compute shaders can write to this slot without knowing about WSI.
    pub texture_handle: super::TextureHandle,
}

/// Surface (swapchain) state for window presentation.
pub struct SurfaceState {
    pub device_handle: DeviceHandle,
    pub surface: sys::Surface,
    pub swapchain: sys::Swapchain,
    pub swapchain_images: Vec<sys::Image>,
    pub swapchain_image_views: Vec<sys::ImageView>,
    /// One pre-recorded command buffer per swapchain image. Each records a
    /// single `UNDEFINED → GENERAL` barrier for that image. Always using
    /// `UNDEFINED` as `old_layout` lets the driver discard prior contents and
    /// avoids per-frame re-recording. Rebuilt on swapchain recreation.
    pub swapchain_prep_command_buffers: Vec<sys::CommandBuffer>,
    /// Pre-recorded `GENERAL → PRESENT_SRC_KHR` barrier, one per swapchain image.
    /// Used as the second submit in the compute path so the fence can fire
    /// before the present barrier executes.
    pub swapchain_compute_present_command_buffers: Vec<sys::CommandBuffer>,
    /// Pre-recorded `COLOR_ATTACHMENT_OPTIMAL → PRESENT_SRC_KHR` barrier, one per
    /// swapchain image.  Used as the second submit in the graphics (render) path.
    pub swapchain_render_present_command_buffers: Vec<sys::CommandBuffer>,
    /// Persistent bindless texture handles, one per swapchain image, registered
    /// at swapchain creation. Avoids per-frame `vkCreateImageView` /
    /// `vkUpdateDescriptorSets` / `vkDestroyImageView`. Rebuilt on resize.
    pub swapchain_texture_handles: Vec<super::TextureHandle>,
    pub width: u32,
    pub height: u32,
    pub format: sys::VkFormat,
    /// Color space paired with `format`; reused when the swapchain is recreated.
    pub color_space: sys::VkColorSpaceKHR,
    /// Composite alpha chosen at creation; reused when the swapchain is recreated.
    pub composite_alpha: sys::CompositeAlpha,
    /// Set when the last acquire reported `SUBOPTIMAL_KHR`; cleared by `surface_take_suboptimal`.
    pub suboptimal: bool,
    /// Desired present mode. When changed by `set_present_mode`, `present_mode_dirty`
    /// is set so `resize()` knows to recreate the swapchain even if dimensions match.
    pub present_mode: sys::VkPresentModeKHR,
    /// True when `present_mode` was updated but the swapchain has not yet been
    /// recreated with the new mode.
    pub present_mode_dirty: bool,
    /// Depth buffer (when `depth_format` is Some)
    pub depth_format: Option<DepthFormat>,
    pub depth_image: Option<sys::Image>,
    pub depth_memory: Option<sys::DeviceMemory>,
    pub depth_view: Option<sys::ImageView>,
    /// Current frame index (`0..MAX_FRAMES_IN_FLIGHT`)
    pub current_frame: usize,
    /// Currently acquired swapchain image index
    pub current_image_index: Option<u32>,
    /// Per-frame synchronization resources
    pub frame_sync: Vec<FrameSync>,
    /// One scratch texture slot per frame slot (`MAX_FRAMES_IN_FLIGHT` entries).
    /// Each slot is lazily created on first acquire and reused every frame.
    /// Compute shaders write to the slot for `current_frame`; at present time
    /// that image is copied into the acquired swapchain image, completely
    /// decoupling GPU rendering from WSI image availability.
    ///
    /// NOTE: making this opt-in / configurable (e.g. for a latency-sensitive
    /// mode that trades throughput for lower frame latency) is future work.
    /// The current design is a max-throughput strategy.
    pub scratch_texture_slots: Vec<Option<ScratchTextureSlot>>,
    /// Handle of the scratch texture for the current frame slot — what compute
    /// shaders write to.  Cleared at present; the underlying slot persists.
    pub current_texture_handle: Option<super::TextureHandle>,
    /// Compute commands accumulated for the active frame during surface submit.
    pub frame_pending_gpu_commands: Vec<super::GpuCommand>,
    /// Drawables acquired or presented but not yet returned to the swapchain pool.
    pub pending_acquire_count: u32,
    /// `(image_index, timeline)` pairs waiting for GPU completion before `SwapchainReturned`.
    pub pending_swapchain_returns: Vec<(u32, crate::timeline::TimelineValue)>,
}

/// Pending buffer operations for command recording.
#[derive(Clone)]
#[expect(dead_code)]
pub struct PendingBuffer {
    pub buffer: BufferHandle,
    pub slot: u32,
    pub offset: u64,
}

/// GPU buffer objects released after the descriptor registry lock is dropped.
pub struct PendingBufferGpuRelease {
    pub buffer: sys::Buffer,
    pub memory: sys::DeviceMemory,
    pub staging_buffer: Option<sys::Buffer>,
    pub staging_memory: Option<sys::DeviceMemory>,
    pub sparse_teardown: Option<SparseBufferTeardown>,
}

/// Deferred sparse teardown (after timeline barrier): unbind + pool recycle + buffer destroy.
#[expect(dead_code)]
pub struct SparseBufferTeardown {
    pub allocation_size: u64,
    pub block_size: u64,
    pub binds: Vec<(u64, sys::DeviceMemory, sys::VkDeviceSize)>,
}

/// 取り込んだ外部画像と、その画像へ束縛した importer 側メモリ参照。
///
/// 同一画像の plane view を持つ全 [`TextureState`] が `Arc` で共有する。最後の参照が
/// 落ちた時点（遅延削除キューの GPU 完了後）で画像を破棄し、メモリを解放する。
/// 解放されるのは取り込み側の参照だけで、エクスポータ側のバッファは影響を受けない。
pub struct ExternalImageOwner {
    device: sys::Device,
    image: sys::Image,
    memories: Vec<sys::DeviceMemory>,
    aspects: sys::ImageAspect,
}

#[cfg(unix)]
impl ExternalImageOwner {
    /// `image` の所有権を引き取る。メモリは [`Self::push_memory`] で追加する。
    ///
    /// # Safety
    /// `image` は `device` で生成され、他所で破棄されないこと。
    pub const unsafe fn new(
        device: sys::Device,
        image: sys::Image,
        aspects: sys::ImageAspect,
    ) -> Self {
        Self {
            device,
            image,
            memories: Vec::new(),
            aspects,
        }
    }

    /// `memory` の所有権を引き取る（`device` で確保済みであること）。
    pub fn push_memory(&mut self, memory: sys::DeviceMemory) {
        self.memories.push(memory);
    }

    pub const fn image(&self) -> sys::Image {
        self.image
    }

    pub fn memories(&self) -> &[sys::DeviceMemory] {
        &self.memories
    }
}

impl ExternalImageOwner {
    /// 全プレーンの aspect。所有権バリアの対象範囲。
    pub const fn aspects(&self) -> sys::ImageAspect {
        self.aspects
    }
}

impl Drop for ExternalImageOwner {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_image(self.image);
            for &memory in &self.memories {
                self.device.free_memory(memory);
            }
        }
    }
}

/// Resource pending deferred deletion.
/// Resources are kept alive until the device timeline reaches the queued barrier
/// ([`DeletionQueue::queue`]) — see [`crate::timeline`].
#[expect(dead_code)]
pub enum PendingDeletion {
    /// 外部画像の plane view。画像とメモリは `owner` の最後の参照が破棄する。
    ExternalTexture {
        texture_handle: TextureHandle,
        views: TextureViews,
        owner: std::sync::Arc<ExternalImageOwner>,
    },
    Buffer {
        buffer_handle: BufferHandle,
        buffer: sys::Buffer,
        memory: sys::DeviceMemory,
        staging_buffer: Option<sys::Buffer>,
        staging_memory: Option<sys::DeviceMemory>,
        /// When set, unbind sparse tiles and recycle before destroying `buffer`.
        sparse_teardown: Option<SparseBufferTeardown>,
    },
    /// A buffer view whose Vk resources belong to the parent buffer; only the
    /// bindless descriptor index needs deregistration.
    BufferView {
        buffer_handle: BufferHandle,
    },
    /// Previous Vk allocation after [`super::buffer::resize`]; the logical
    /// [`BufferHandle`] stays registered — destroy GPU objects only.
    ReplacedBufferGpu {
        buffer: sys::Buffer,
        memory: sys::DeviceMemory,
        staging_buffer: Option<sys::Buffer>,
        staging_memory: Option<sys::DeviceMemory>,
    },
    /// Previous sparse buffer after resize / migration: unbind pages, recycle pool memory, destroy.
    ReplacedSparseBufferGpu {
        buffer: sys::Buffer,
        allocation_size: u64,
        block_size: u64,
        binds: Vec<(u64, sys::DeviceMemory, sys::VkDeviceSize)>,
        staging_buffer: Option<sys::Buffer>,
        staging_memory: Option<sys::DeviceMemory>,
    },
    Texture {
        texture_handle: TextureHandle,
        image: sys::Image,
        views: TextureViews,
        memory: sys::DeviceMemory,
        heap_slot: Option<super::image_heap::Slot>,
        staging_buffer: Option<sys::Buffer>,
        staging_memory: Option<sys::DeviceMemory>,
    },
    Sampler {
        sampler: sys::Sampler,
    },
    Accel {
        accel_handle: AccelerationStructureHandle,
        as_handle: sys::AccelerationStructureHandle,
        buffer: sys::Buffer,
        memory: sys::DeviceMemory,
        scratch: sys::Buffer,
        scratch_memory: sys::DeviceMemory,
    },
}

/// Deferred deletion queue for a device.
/// Tracks resources waiting to be deleted after GPU work completes.
pub struct DeletionQueue {
    inner: super::super::shared::DeferredQueue<TimelineValue, PendingDeletion>,
}

impl DeletionQueue {
    pub const fn new() -> Self {
        Self {
            inner: super::super::shared::DeferredQueue::new(),
        }
    }

    /// Queue a resource for deferred deletion once the device timeline reaches `barrier`.
    pub fn queue(&mut self, barrier: TimelineValue, resource: PendingDeletion) {
        self.inner.push(barrier, resource);
    }

    pub fn drain_up_to(&mut self, completed: TimelineValue) -> Vec<PendingDeletion> {
        self.inner.drain_up_to(completed)
    }

    /// Drain all pending deletions (device teardown).
    pub fn flush_all_drain(&mut self) -> Vec<PendingDeletion> {
        self.inner.flush_all().collect()
    }

    /// Number of resources currently pending deletion.
    pub const fn len(&self) -> usize {
        self.inner.len()
    }
}

/// Runtime-level deferred deletion queue for resources whose destroy could touch more than
/// one context (bindless-registry-tracked buffers/textures/views).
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

    pub(crate) fn drain_ready(
        &mut self,
        completed_values: &HashMap<super::ContextHandle, u64>,
    ) -> Vec<PendingDeletion> {
        self.inner
            .drain_where(|reqs| slot_requirements_met(reqs, completed_values))
    }

    pub(crate) fn drain_everything(&mut self) -> Vec<PendingDeletion> {
        self.inner.flush_all().collect()
    }

    pub(crate) const fn pending_len(&self) -> usize {
        self.inner.len()
    }
}

/// Deferred-delete one entry ([`SparseBufferTeardown`] needs [`LogicalDevice`] for the page pool).
///
/// `registry` must be the already-locked `DescriptorRegistry` from `ld.descriptors`; passing it separately
/// avoids holding the descriptors lock while the caller re-locks it (double-lock hazard).
pub fn destroy_pending_deletion(
    ld: &LogicalDevice,
    registry: &mut DescriptorRegistry,
    resource: PendingDeletion,
) {
    match resource {
        PendingDeletion::Buffer {
            buffer_handle,
            buffer,
            memory,
            staging_buffer,
            staging_memory,
            sparse_teardown,
        } => {
            registry.reclaim_buffer_slots(buffer_handle);
            ld.pending_buffer_gpu_releases
                .lock_unpoisoned()
                .push(PendingBufferGpuRelease {
                    buffer,
                    memory,
                    staging_buffer,
                    staging_memory,
                    sparse_teardown,
                });
        }
        PendingDeletion::BufferView { buffer_handle } => {
            registry.reclaim_buffer_slots(buffer_handle);
        }
        PendingDeletion::Texture { texture_handle, .. }
        | PendingDeletion::ExternalTexture { texture_handle, .. } => {
            registry.reclaim_texture_slots(texture_handle);
            destroy_pending_deletion_gpu(ld, resource);
        }
        PendingDeletion::Accel { accel_handle, .. } => {
            registry.reclaim_accel_slots(accel_handle);
            destroy_pending_deletion_gpu(ld, resource);
        }
        other => destroy_pending_deletion_gpu(ld, other),
    }
}

/// Destroys the optional staging buffer and frees the optional staging memory.
///
/// # Safety
/// Each present handle was created on `device`, is unused by pending GPU work,
/// and is not destroyed elsewhere.
unsafe fn destroy_staging(
    device: &sys::Device,
    staging_buffer: Option<sys::Buffer>,
    staging_memory: Option<sys::DeviceMemory>,
) {
    unsafe {
        if let Some(buf) = staging_buffer {
            device.destroy_buffer(buf);
        }
        if let Some(mem) = staging_memory {
            device.free_memory(mem);
        }
    }
}

fn destroy_pending_deletion_gpu(ld: &LogicalDevice, resource: PendingDeletion) {
    let device = &ld.device;
    let bind_queue = ld.sparse_binding_queue;

    unsafe {
        match resource {
            PendingDeletion::Buffer { .. } | PendingDeletion::BufferView { .. } => {}
            PendingDeletion::ReplacedBufferGpu {
                buffer,
                memory,
                staging_buffer,
                staging_memory,
            } => {
                device.destroy_buffer(buffer);
                device.free_memory(memory);
                destroy_staging(device, staging_buffer, staging_memory);
            }
            PendingDeletion::ReplacedSparseBufferGpu {
                buffer,
                allocation_size: _,
                block_size,
                binds,
                staging_buffer,
                staging_memory,
            } => {
                if !binds.is_empty() {
                    let mut sparse_binds = Vec::with_capacity(binds.len());
                    for (res_off, _mem, _mem_off) in &binds {
                        sparse_binds.push(sys::vk_plain!(sys::VkSparseMemoryBind {
                            resourceOffset: *res_off,
                            size: block_size,
                            memory: (sys::DeviceMemory::default()).raw(),
                            memoryOffset: 0,
                            flags: (sys::SparseMemoryBind::empty()).bits()
                        }));
                    }
                    if let Err(e) = super::sparse::queue_bind_sparse_sync(
                        device,
                        &ld.queue_lock,
                        bind_queue,
                        buffer,
                        &sparse_binds,
                    ) {
                        tracing::warn!(?e, "sparse unbind on replaced buffer failed");
                    }
                }
                device.destroy_buffer(buffer);
                destroy_staging(device, staging_buffer, staging_memory);
            }
            PendingDeletion::ExternalTexture { views, owner, .. } => {
                views.destroy_all(device);
                drop(owner);
            }
            PendingDeletion::Texture {
                texture_handle: _,
                image,
                views,
                memory,
                heap_slot,
                staging_buffer,
                staging_memory,
            } => {
                views.destroy_all(device);
                device.destroy_image(image);
                ld.image_heaps.release_memory(device, memory, heap_slot);
                destroy_staging(device, staging_buffer, staging_memory);
            }
            PendingDeletion::Sampler { sampler } => {
                device.destroy_sampler(sampler);
            }
            PendingDeletion::Accel {
                accel_handle: _,
                as_handle,
                buffer,
                memory,
                scratch,
                scratch_memory,
            } => {
                if let Some(khr) = ld.accel_khr.as_ref() {
                    khr.destroy_acceleration_structure(as_handle);
                }
                device.destroy_buffer(buffer);
                device.free_memory(memory);
                device.destroy_buffer(scratch);
                device.free_memory(scratch_memory);
            }
        }
    }
}

fn release_buffer_gpu_resources(ld: &LogicalDevice, entry: PendingBufferGpuRelease) {
    let PendingBufferGpuRelease {
        buffer,
        memory,
        staging_buffer,
        staging_memory,
        sparse_teardown,
    } = entry;
    let device = &ld.device;
    let bind_queue = ld.sparse_binding_queue;

    unsafe {
        if let Some(td) = sparse_teardown {
            if !td.binds.is_empty() {
                let mut sparse_binds = Vec::with_capacity(td.binds.len());
                for (res_off, _mem, _mem_off) in &td.binds {
                    sparse_binds.push(sys::vk_plain!(sys::VkSparseMemoryBind {
                        resourceOffset: *res_off,
                        size: td.block_size,
                        memory: (sys::DeviceMemory::default()).raw(),
                        memoryOffset: 0,
                        flags: (sys::SparseMemoryBind::empty()).bits()
                    }));
                }
                if let Err(e) = super::sparse::queue_bind_sparse_sync(
                    device,
                    &ld.queue_lock,
                    bind_queue,
                    buffer,
                    &sparse_binds,
                ) {
                    tracing::warn!(?e, "sparse unbind on buffer destroy failed");
                }
            }
            device.destroy_buffer(buffer);
        } else {
            device.destroy_buffer(buffer);
            device.free_memory(memory);
        }
        if let Some(buf) = staging_buffer {
            device.destroy_buffer(buf);
        }
        if let Some(mem) = staging_memory {
            device.free_memory(mem);
        }
    }
}

impl LogicalDevice {
    /// Drain ready device-level deletions without locking the descriptor registry.
    pub(crate) fn drain_deletion_queue_ready(
        &self,
        completed_values: &HashMap<super::ContextHandle, u64>,
    ) -> Vec<PendingDeletion> {
        self.deletion_queue
            .lock_unpoisoned()
            .drain_ready(completed_values)
    }

    /// Drop deferred resources once every listed context requirement has retired.
    ///
    /// Locks the deletion queue and descriptor registry internally; takes `&self` so this
    /// can be called through an `Arc<LogicalDevice>` (Phase 5a).
    pub(crate) fn process_deletion_queue_up_to(
        &self,
        completed_values: &HashMap<super::ContextHandle, u64>,
    ) {
        let drained = self.drain_deletion_queue_ready(completed_values);
        if !drained.is_empty() {
            let descriptors_arc = Arc::clone(&self.descriptors);
            let mut registry = descriptors_arc.lock_unpoisoned();
            for r in drained {
                destroy_pending_deletion(self, &mut registry, r);
            }
        }
        let pending = std::mem::take(&mut *self.pending_buffer_gpu_releases.lock_unpoisoned());
        for entry in pending {
            release_buffer_gpu_resources(self, entry);
        }
    }

    /// Snapshot live context semaphores and drain the device deletion queue.
    pub(crate) fn process_deletion_queue_for_device(
        &self,
        contexts: &SharedContextMap,
        device_handle: super::DeviceHandle,
    ) {
        let completed_values =
            snapshot_context_completed_values(&self.device, contexts, device_handle);
        self.process_deletion_queue_up_to(&completed_values);
    }

    /// Drain all pending deletions (device teardown).
    pub(crate) fn flush_deletion_queue(&self) {
        let batch = self.deletion_queue.lock_unpoisoned().drain_everything();
        if !batch.is_empty() {
            let descriptors_arc = Arc::clone(&self.descriptors);
            let mut registry = descriptors_arc.lock_unpoisoned();
            for r in batch {
                destroy_pending_deletion(self, &mut registry, r);
            }
        }
        let all = std::mem::take(&mut *self.pending_buffer_gpu_releases.lock_unpoisoned());
        for entry in all {
            release_buffer_gpu_resources(self, entry);
        }
    }
}

/// `Arc`-wrapped logical device — cloned out of `VulkanState` before dropping the
/// global backend lock so submit paths can hold per-device state without borrowing
/// all of `VulkanState` (Phase 5).
pub type SharedLogicalDevice = Arc<LogicalDevice>;

/// `Arc<Mutex>`-wrapped per-context state — allows submit paths to lock only the
/// submitting context rather than all of `VulkanState` (Phase 5).
pub type SharedSubmissionContext = Arc<Mutex<SubmissionContext>>;

/// Per-submit fence and optional command-buffer kept alive until completion.
pub(super) type ComputeFencePoolEntry = (DeviceHandle, sys::Fence, Option<sys::CommandBuffer>);

/// Per-backend non-blocking compute fence pool keyed by submission token.
pub(super) type ComputeFencePool = Mutex<HashMap<u64, ComputeFencePoolEntry>>;

/// Cloned into lock-free submit sessions (Phase 5b-iv).
pub(super) type SharedComputeFencePool = Arc<ComputeFencePool>;

/// Per-context map — read/write independently of the global backend mutex (Phase 5b-iii).
pub type SharedContextMap = Arc<RwLock<HashMap<super::ContextHandle, SharedSubmissionContext>>>;

/// Per-context frame-table GPU resources — cloned into submit sessions at context creation.
pub type SharedContextFrameTable = Arc<super::frame_table::ContextFrameTable>;

/// Map plus monotonic handle allocator for a single resource kind.
///
/// Wrapped in [`Arc<RwLock<_>>`] on [`VulkanState`] so submit recording can take read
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
    /// Synthetic context per device for device-queue render epoch stamps.
    pub owners: HashMap<DeviceHandle, super::ContextHandle>,
}

/// Submission-context table.
pub(super) struct ContextState {
    pub map: SharedContextMap,
    pub next_id: super::ContextHandle,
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

/// Staging-side submission state.
pub(super) struct StagingState {
    /// Per-submission fences for non-blocking compute; token -> (device, `VkFence`, `Option<VkCommandBuffer>`).
    /// The command buffer is kept alive until the fence signals (Vulkan spec: must not free a pending CB).
    pub compute_fences: SharedComputeFencePool,
}

/// Consolidated Vulkan backend state.
///
/// Bindless descriptors are per device: see [`LogicalDevice::descriptors`] and
/// [`LogicalDevice::resource_registry`].
pub(super) struct VulkanState {
    /// The validation this backend was created with.
    pub validation: crate::validation_env::Validation,
    pub instance: sys::Instance,
    pub physical_devices: Vec<PhysicalDeviceInfo>,
    pub devices: DeviceState,
    pub contexts: ContextState,
    pub resources: ResourceTables,
    pub staging: StagingState,
    /// Per-backend Slang compiler instance (avoids global state issues in tests)
    pub slang_compiler: crate::slang::SlangCompiler,
    /// Set to `true` when any Vulkan call returns `VK_ERROR_DEVICE_LOST`.
    /// Polled by [`GpuBackendMut::is_device_lost`] without holding any lock.
    pub device_lost: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// `true` when `VK_EXT_debug_utils` was loaded (i.e. validation layers are
    /// active).  Guards `set_texture_debug_name` so we never call a null fp.
    pub enable_validation: bool,
    /// Instance-level debug-utils loader (validation messenger).
    pub debug_utils: Option<sys::ext::DebugUtils>,
    pub debug_messenger: sys::DebugUtilsMessenger,
    pub validation_sink: Option<std::sync::Arc<super::debug_utils::ValidationSink>>,
    /// `VK_KHR_surface` and the platform surface extension were enabled.
    pub surface_extensions: bool,
}
