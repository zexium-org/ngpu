//! Bindless via descriptor indexing: one global set, resources registered at
//! creation, update-after-bind descriptor writes.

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

pub const MAX_BINDLESS_RESOURCES: u32 = 16384;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotKey {
    StorageBuffer(u32),
    UniformBuffer(u32),
    SampledTexture(u32),
    StorageImage(u32),
    Sampler(u32),
    Accel(u32),
}

pub struct PendingSlotReclamation {
    pub slot: SlotKey,
    /// `(context_handle, min_seq_that_must_retire)` pairs.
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

/// Shared bindless state behind `Arc<Mutex<_>>`, so submit paths can lock it
/// independently of the global backend mutex.
pub struct DescriptorRegistry {
    pub resource_registry: Arc<ResourceRegistry>,
    /// Per-context last-submitted seq referencing each slot; entry removed when
    /// the slot is queued for reclamation.
    pub slot_last_seen: FxHashMap<SlotKey, SmallContextMap<u64>>,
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
        slots: impl IntoIterator<Item = SlotKey>,
    ) {
        for slot in slots {
            self.slot_last_seen
                .entry(slot)
                .or_default()
                .mark_max(ctx, seq);
        }
    }

    pub(crate) fn queue_slot_reclamation(&mut self, slot: SlotKey) {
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
            self.queue_slot_reclamation(slot);
        }
    }

    pub(crate) fn reclaim_texture_slots(&mut self, handle: TextureHandle) {
        let slots = self.resource_registry.extract_texture_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(slot);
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
            self.queue_slot_reclamation(slot);
        }
    }

    pub(crate) fn bindless_retirement_requirements_for_accel(
        &self,
        handle: AccelerationStructureHandle,
        base: Vec<(super::ContextHandle, u64)>,
    ) -> Vec<(super::ContextHandle, u64)> {
        let slots = self.resource_registry.accel_slot_keys(handle);
        self.merge_slot_requirements(&slots, base)
    }

    /// Takes a pre-snapshotted completion map, so no semaphore query happens under
    /// the descriptors lock. Missing entry: context destroyed, fully retired.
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

    /// `base` merged with live `slot_last_seen` entries for this buffer's slots.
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

/// Call before locking the descriptors, so draining needs no live context
/// state under that lock.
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

/// Binding indices in the global bindless set, by access pattern.
pub mod bindless_bindings {
    /// `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`.
    pub const SCATTERED: u32 = 0;

    /// `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER`.
    pub const BROADCAST: u32 = 1;

    /// `VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE`.
    pub const INTERPOLATED: u32 = 2;

    /// `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE`.
    pub const DIRECT_SPATIAL: u32 = 3;

    /// `VK_DESCRIPTOR_TYPE_SAMPLER`.
    pub const FILTER_CONFIG: u32 = 4;
    /// `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR`.
    pub const ACCEL: u32 = 5;

    pub const STORAGE_BUFFERS: u32 = SCATTERED;
    pub const UNIFORM_BUFFERS: u32 = BROADCAST;
    pub const SAMPLED_IMAGES: u32 = INTERPOLATED;
    pub const STORAGE_IMAGES: u32 = DIRECT_SPATIAL;
    pub const SAMPLERS: u32 = FILTER_CONFIG;
}

pub use super::super::shared::{PushLayout, TOTAL_PUSH_BYTES};

use super::super::shared::SlotAllocator;

/// `sampled` covers all mips; `storage[mip]` covers one mip.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TextureSlots {
    pub sampled: Option<u32>,
    pub storage: Vec<u32>,
}

impl TextureSlots {
    /// Sampled first, then storage in mip order.
    fn keys(&self) -> Vec<SlotKey> {
        self.sampled
            .map(SlotKey::SampledTexture)
            .into_iter()
            .chain(self.storage.iter().copied().map(SlotKey::StorageImage))
            .collect()
    }
}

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

/// Recycled slots are preferred, bounding the counter under churn. Handle maps
/// are sharded by multiplicative hash. Lock order: a shard lock is a leaf; no
/// method holds two shards at once.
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

    /// Index is the top hash bits, below the shard count; shard-0 fallback is unreachable.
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

    /// Reserves `[0, min)` for frame-table protocol slots.
    pub fn ensure_storage_start(&self, min: u32) {
        self.storage_buffer.ensure_minimum_next(min);
    }

    /// A texture holds at most one sampled slot.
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

    /// Next mip level, in `storage[mip]` order.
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

    /// Removes the mapping without recycling the slot(s).
    pub fn extract_accel_slots(&self, handle: AccelerationStructureHandle) -> Vec<SlotKey> {
        self.shard(handle)
            .accels
            .remove(&handle)
            .map_or_default(|index| vec![SlotKey::Accel(index)])
    }

    /// Slot keys without removing the registry entry.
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

    /// Slot keys without removing the registry entry.
    pub fn texture_slot_keys(&self, handle: TextureHandle) -> Vec<SlotKey> {
        self.shard(handle)
            .textures
            .get(&handle)
            .map_or_default(TextureSlots::keys)
    }

    /// Removes the mapping without recycling the slot(s).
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

    /// Removes the mapping without recycling the slot(s).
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

    /// Removes the mapping without recycling the slot(s).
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

    /// Churn must keep the counter bounded, far below the heap limit.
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

    /// Uniform slots recycle independently.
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

    /// Sampled indices recycle.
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

    /// Storage-image indices recycle.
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

    /// Dual-access textures hold UAV and SRV slots; extraction returns both.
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

    /// Dual-access churn keeps both counters bounded.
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

    /// Each mip owns a UAV slot; all are extracted together.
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

    /// Sampler slots recycle independently.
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

    /// Live resources receive distinct indices.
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

    /// Freed slots are reused before fresh ones are minted.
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

pub struct PhysicalDeviceInfo {
    pub handle: sys::PhysicalDevice,
    pub properties: sys::VkPhysicalDeviceProperties,
    pub adapter_id: u32,
    /// Fixed at enumeration.
    pub supports_sparse_buffer: bool,
    pub vk_timestamp_compute_and_graphics: bool,
    pub vk_timestamp_period_ns: f32,
    pub rt_mesh: super::device::RtMeshFeatures,
    /// All four dma-buf import extensions available.
    pub external_texture: bool,
    pub subgroup_width: Option<u32>,
    pub sample_support: crate::types::SampleSupport,
}

pub const MAX_CONTEXT_COMPUTE_QUEUES: u32 = 8;

pub struct SubmissionContext {
    pub device: super::DeviceHandle,
    /// Synthetic owner context; no compute queue.
    pub is_device_owner: bool,
    /// Compute queue, or the graphics queue for the device owner.
    pub queue: sys::Queue,
    #[expect(dead_code)]
    pub queue_family: u32,
    /// `None` for the device owner.
    pub queue_index: Option<usize>,
    /// Serialises submits on this context's queue.
    pub queue_lock: std::sync::Arc<std::sync::Mutex<()>>,
    pub timeline_semaphore: sys::Semaphore,
    pub last_submitted_seq: u64,
    pub signal_queue: std::sync::Arc<crate::signal::SignalQueue>,
    pub fence_shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub fence_thread: Option<std::thread::JoinHandle<()>>,
    pub command_pool: sys::CommandPool,
    pub free_cmd_buffers: Vec<sys::CommandBuffer>,
    pub timeline_cmd_buffers: std::collections::HashMap<u64, Vec<sys::CommandBuffer>>,
    /// Runtime-queue render buffers, keyed by timeline value.
    pub graphics_timeline_cmd_buffers: std::collections::HashMap<u64, Vec<sys::CommandBuffer>>,
    /// Pooled chunks are never reused before their GPU copy finishes.
    pub staging_belt: super::staging::StagingBelt,
    pub texture_staging_pool: super::staging::TextureStagingPool,
    /// Only this context's timeline bounds these lifetimes; drained by it, never
    /// via `device_retired`, so other contexts cannot block reclaim.
    pub deletion_queue: DeletionQueue,
    /// Frame-table resources (bindless slots 0/1).
    pub frame_table: SharedContextFrameTable,
    pub pending_gpu_profiles: Vec<(u64, super::pending_submit::VulkanGpuProfileWork)>,
}

/// Which semaphore must reach a global value before it counts as retired;
/// per-context queues share no single completion horizon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimelineWaitTarget {
    Context(super::ContextHandle),
    DeviceOwner,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeQueueTopology {
    /// Contexts own queues distinct from the graphics queue.
    Dedicated,
    /// One graphics-family queue: contexts share it and its lock.
    SharedWithGraphics,
}

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct EnabledDeviceExtensions: u8 {
        /// Presentation is refused without it.
        const SWAPCHAIN = 1 << 0;
        /// Robustness info is chained only when set.
        const PIPELINE_ROBUSTNESS = 1 << 1;
    }
}

pub struct LogicalDevice {
    pub device: sys::Device,
    pub physical_device: sys::PhysicalDevice,
    pub adapter_id: u32,
    pub queue: sys::Queue,
    pub queue_family: u32,
    /// May equal the graphics family.
    pub compute_queue_family: u32,
    /// When shared with graphics, every entry is the graphics queue handle.
    pub compute_queues: Vec<sys::Queue>,
    pub compute_queue_topology: ComputeQueueTopology,
    pub free_compute_queue_indices: std::sync::Mutex<std::collections::VecDeque<usize>>,
    /// Also serialises allocate/free against the shared command pool.
    pub free_device_cmd_buffers: std::sync::Mutex<Vec<sys::CommandBuffer>>,
    pub sparse_binding_queue: sys::Queue,
    /// Externally synchronised via the free-list mutex.
    pub command_pool: sys::CommandPool,

    pub enabled_extensions: EnabledDeviceExtensions,

    pub map_memory2: sys::ext::MapMemory2,
    pub rt_mesh: super::device::RtMeshFeatures,
    /// dma-buf import extensions enabled (import is unix-only).
    #[cfg(unix)]
    pub external_texture: bool,
    pub accel_khr: Option<sys::ext::AccelerationStructure>,
    pub rtp_khr: Option<sys::ext::RayTracingPipeline>,
    pub mesh_ext: Option<sys::ext::MeshShader>,
    pub rt_shader_group_handle_size: u32,
    pub rt_shader_group_handle_alignment: u32,
    pub rt_shader_group_base_alignment: u32,

    pub bindless_descriptor_pool: Option<sys::DescriptorPool>,
    pub bindless_descriptor_set_layout: Option<sys::DescriptorSetLayout>,
    pub bindless_descriptor_set: Option<sys::DescriptorSet>,
    /// Bytes one storage descriptor addresses; larger buffers bind by windows.
    pub storage_binding_range: std::sync::atomic::AtomicU64,
    pub bindless_pipeline_layout: Option<sys::PipelineLayout>,
    /// `Arc` so submit paths can clone it out from under the global lock.
    pub descriptors: Arc<Mutex<DescriptorRegistry>>,
    /// Registration uses this directly and never takes the descriptors lock.
    pub resource_registry: Arc<ResourceRegistry>,
    /// Destroys that may span contexts, keyed by requirement snapshots.
    pub deletion_queue: Mutex<DeviceDeletionQueue>,
    pub image_heaps: super::image_heap::ImageHeaps,
    /// Run after the descriptor registry lock is dropped.
    pub pending_buffer_gpu_releases: Mutex<Vec<PendingBufferGpuRelease>>,
    /// Shared value space; contexts signal their own semaphores. `Arc` lets submit
    /// paths clone it out before dropping borrows.
    pub timeline_next: Arc<AtomicU64>,
    /// Never lowers `device_retired`; updated with `fetch_max`.
    pub retired_floor: AtomicU64,
    pub timeline_wait_targets: Mutex<BTreeMap<u64, TimelineWaitTarget>>,
    /// Cached contiguous retired value, at least the floor.
    pub timeline_retired: AtomicU64,

    /// Persisted under `~/.cache/ngpu/`.
    pub pipeline_cache: sys::PipelineCache,

    /// Graphics/present queue only; compute contexts have their own locks.
    pub queue_lock: Arc<Mutex<()>>,
    /// Idle calls acquire these with the graphics lock, avoiding submit races.
    pub active_context_queue_locks: Mutex<Vec<Arc<Mutex<()>>>>,

    pub vk_timestamp_compute_and_graphics: bool,
    pub vk_timestamp_period_ns: f32,

    /// Legacy `render_to_target` only (no submission context).
    pub legacy_frame_table: Mutex<Option<SharedContextFrameTable>>,
    /// Render thread enqueues; the worker runs submits.
    pub submission_worker: Arc<super::super::submission_worker::SubmissionWorker>,
}

impl LogicalDevice {
    /// Cross-family resources are `CONCURRENT`, so timeline waits alone order
    /// access; `None` when one family suffices (`EXCLUSIVE`).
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

    /// Returns a result, unlike legacy `vkUnmapMemory`.
    pub unsafe fn unmap_memory2(&self, memory: sys::DeviceMemory) -> sys::Result<()> {
        let info = sys::vk_struct!(sys::VkMemoryUnmapInfo {
            memory: memory.raw()
        });
        unsafe { self.map_memory2.unmap_memory2(&info) }
    }

    /// Externally synchronized like queue submits, under all queue locks.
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

    /// Prefer over graphics-only idle when per-context work may reference resources.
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

    pub(crate) fn synchronized_device_wait_idle(&self) -> sys::Result<()> {
        let _ = self.submission_worker.flush();
        let _ = self.submission_worker.check_error();
        self.device_wait_idle_locked()
    }

    pub(crate) fn synchronized_queue_wait_idle(&self) -> sys::Result<()> {
        let _ = self.submission_worker.flush();
        let _ = self.submission_worker.check_error();
        let _guard = self.queue_lock.lock_unpoisoned();
        unsafe { self.device.queue_wait_idle(self.queue) }
    }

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

    /// Free-list and allocation share one mutex, so one-shot paths cannot race
    /// allocate/free on the shared pool (Vulkan external synchronisation).
    pub(crate) fn acquire_device_cmd_buffer(&self) -> anyhow::Result<sys::CommandBuffer> {
        let mut out = self.allocate_device_cmd_buffers(1)?;
        out.pop()
            .ok_or_else(|| anyhow::anyhow!("command buffer allocation returned no buffer"))
    }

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

    /// Pool has `RESET_COMMAND_BUFFER`.
    pub(crate) fn recycle_device_cmd_buffer(&self, cb: sys::CommandBuffer) {
        self.free_device_cmd_buffers.lock_unpoisoned().push(cb);
    }

    pub(crate) fn recycle_device_cmd_buffers(&self, cbs: &[sys::CommandBuffer]) {
        self.free_device_cmd_buffers
            .lock_unpoisoned()
            .extend_from_slice(cbs);
    }

    /// Under the same lock as allocate/recycle.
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
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct BufferStateFlags: u8 {
        const STORAGE = 1 << 0;
        /// View: `VkBuffer`/memory belong to the parent, not freed on destroy.
        const VIEW = 1 << 1;
        /// Sub-allocated; `memory` is shared.
        const TRANSIENT_HEAP_SUBALLOC = 1 << 2;
        /// Sparse binding; no single `memory`.
        const SPARSE = 1 << 3;
        /// Host-visible, persistently mapped; no bindless slot.
        const WITHDRAW_STAGING = 1 << 4;
    }
}

impl BufferStateFlags {
    #[must_use]
    pub const fn owned(is_storage: bool) -> Self {
        if is_storage {
            Self::STORAGE
        } else {
            Self::empty()
        }
    }
}

#[derive(Clone)]
pub struct BufferState {
    pub device_handle: DeviceHandle,
    pub buffer: sys::Buffer,
    pub memory: sys::DeviceMemory,
    /// Logical size (descriptor range, bounds checks).
    pub size: u64,
    /// Reserved bytes, at least `size`.
    pub allocation_size: u64,
    pub bindless_index: Option<u32>,
    pub state: BufferStateFlags,
    /// Retained for future validation.
    pub element_stride: Option<u32>,
    pub staging_buffer: Option<sys::Buffer>,
    pub staging_memory: Option<sys::DeviceMemory>,
    /// Persistent host mapping, stored as `usize` so the state stays `Send`/`Sync`.
    pub host_mapped: Option<usize>,
    pub flags: crate::types::BufferFlags,
    /// Sparse alignment; `0` otherwise.
    pub sparse_block_size: u64,
    /// Per page: backing, or `None` for an unbound tile.
    pub sparse_pages: Vec<Option<(sys::DeviceMemory, sys::VkDeviceSize)>>,
    pub texture_copy_footprint: Option<crate::backend::TextureCopyFootprint>,
}

pub struct ShaderState {
    pub device_handle: DeviceHandle,
    pub slang_source: String,
    pub search_paths: Vec<String>,
    pub defines: Vec<(String, String)>,
    pub optimization_level: crate::types::OptimizationLevel,
    pub vertex_module: Option<sys::ShaderModule>,
    pub fragment_module: Option<sys::ShaderModule>,
    pub compute_module: Option<sys::ShaderModule>,
    pub extra_modules: HashMap<crate::slang::SlangStage, sys::ShaderModule>,
    pub reflection: Option<crate::slang::ShaderReflection>,
    /// Cleared after successful validation.
    pub layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    pub stage_slot_remaps: HashMap<crate::slang::SlangStage, HashMap<String, u32>>,
    pub remapped_modules: HashMap<(u32, u64), sys::ShaderModule>,
}

#[expect(dead_code)]
pub struct PipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline: sys::Pipeline,
    pub layout: sys::PipelineLayout,
    /// False when using the shared bindless layout.
    pub owns_layout: bool,
    pub parameter_block_layouts: Vec<crate::slang::ParameterBlockLayout>,
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
    pub is_mesh: bool,
}

#[expect(dead_code)]
pub struct ComputePipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline: sys::Pipeline,
    pub layout: sys::PipelineLayout,
    /// False when using the shared bindless layout.
    pub owns_layout: bool,
    pub parameter_block_layouts: Vec<crate::slang::ParameterBlockLayout>,
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
}

/// Includes the internally allocated shader-binding table.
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

/// Rests in `COLOR_ATTACHMENT_OPTIMAL` once initialized.
pub struct MsaaAttachment {
    pub image: sys::Image,
    pub memory: sys::DeviceMemory,
    pub view: sys::ImageView,
    pub initialized: std::sync::atomic::AtomicBool,
}

pub struct RenderTargetState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    /// In attachment order; owned by and destroyed with this target.
    pub colors: Vec<TextureHandle>,
    /// Resolved into `colors`; empty without MSAA.
    pub msaa: Vec<MsaaAttachment>,
    pub depth_format: Option<DepthFormat>,
    pub depth_image: Option<sys::Image>,
    pub depth_memory: Option<sys::DeviceMemory>,
    pub depth_view: Option<sys::ImageView>,
    /// True once a pass left depth in `DEPTH_STENCIL_ATTACHMENT_OPTIMAL` with
    /// defined contents; false while it rests in `UNDEFINED`.
    pub depth_initialized: std::sync::atomic::AtomicBool,
    /// Legacy `render_to_target` path.
    #[cfg_attr(
        not(any(test, target_os = "macos", target_os = "ios")),
        expect(dead_code, reason = "read by the legacy render_to_target path")
    )]
    pub command_buffer: sys::CommandBuffer,
}

/// Created/destroyed as one unit so no view leaks. `sampled` covers all mips;
/// `storage[mip]` one mip, storage images only.
#[derive(Debug, Clone)]
pub struct TextureViews {
    pub sampled: sys::ImageView,
    pub storage: Vec<sys::ImageView>,
}

impl TextureViews {
    /// # Safety
    /// `device` created the views, no pending work references them, and `self` is
    /// not used afterwards.
    pub unsafe fn destroy_all(&self, device: &sys::Device) {
        unsafe {
            device.destroy_image_view(self.sampled);
            for &view in &self.storage {
                device.destroy_image_view(view);
            }
        }
    }
}

pub struct TextureState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub image: sys::Image,
    pub memory: sys::DeviceMemory,
    pub views: TextureViews,
    pub mip_levels: u32,
    pub staging_buffer: Option<sys::Buffer>,
    pub staging_memory: Option<sys::DeviceMemory>,
    /// UAV slots by mip level; empty for sampled-only textures.
    pub storage_indices: Vec<u32>,
    /// SRV slot covering all mips, if any.
    pub sampled_bindless_index: Option<u32>,
    /// One layout shared by every mip level.
    pub current_layout: AtomicI32,
    /// Storage images must never transition to `SHADER_READ_ONLY_OPTIMAL`
    /// (VUID-VkImageMemoryBarrier2-oldLayout-01211); they settle in `GENERAL`.
    pub is_storage_image: bool,
    /// Heap slot; `memory` is the shared heap block.
    pub heap_slot: Option<super::image_heap::Slot>,
    /// External owner; when set, this state does not destroy image/memory.
    pub external_owner: Option<std::sync::Arc<ExternalImageOwner>>,
    pub debug_name: Mutex<Option<String>>,
}

impl TextureState {
    /// All transitions use this range: the image keeps a single layout.
    pub const fn full_range() -> sys::VkImageSubresourceRange {
        sys::VkImageSubresourceRange {
            aspectMask: sys::ImageAspect::COLOR.bits(),
            baseMipLevel: 0,
            levelCount: sys::VK_REMAINING_MIP_LEVELS,
            baseArrayLayer: 0,
            layerCount: 1,
        }
    }

    pub fn mip_extent(&self, mip_level: u32) -> Option<(u32, u32)> {
        (mip_level < self.mip_levels).then(|| {
            (
                (self.width >> mip_level).max(1),
                (self.height >> mip_level).max(1),
            )
        })
    }

    /// UAV of that mip, or the SRV at mip 0 when there are no storage slots.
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

    /// Storage and dual-access images settle in `GENERAL` (sampled descriptor
    /// layout; `SHADER_READ_ONLY_OPTIMAL` would violate
    /// VUID-VkImageMemoryBarrier2-oldLayout-01211); sampled-only images settle in
    /// `SHADER_READ_ONLY_OPTIMAL`.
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

pub struct SamplerState {
    pub device_handle: DeviceHandle,
    pub sampler: sys::Sampler,
    pub bindless_index: Option<u32>,
}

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

pub const MAX_FRAMES_IN_FLIGHT: usize = 3;

pub struct FrameSync {
    pub command_buffer: sys::CommandBuffer,
    /// Recorded fresh each present (`ONE_TIME_SUBMIT`) for the scratch copy.
    pub copy_command_buffer: sys::CommandBuffer,
    pub image_available_semaphore: sys::Semaphore,
    /// Graphics present path only.
    pub work_done_semaphore: sys::Semaphore,
    pub render_finished_semaphore: sys::Semaphore,
    pub in_flight_fence: sys::Fence,
    /// Only the render path submits this fence; check before waiting, or a slot
    /// last used by compute would hang `acquire`.
    pub fence_pending: bool,
    /// Set by the graphics path; compute presentation uses the scratch copy.
    pub render_pass_submitted: bool,
    /// Consumed when presenting.
    pub frame_timeline_value: Option<u64>,
    /// Not consumed when presenting.
    pub last_compute_timeline_value: u64,
    /// Gates scratch-slot reuse until the copy read completes.
    pub copy_timeline_value: Option<u64>,
}

/// Per-slot compute target, copied to the swapchain at present; decouples
/// rendering from WSI availability.
pub struct ScratchTextureSlot {
    pub image: sys::Image,
    pub memory: sys::DeviceMemory,
    /// Equals the texture-table index, so shaders need no WSI knowledge.
    pub texture_handle: super::TextureHandle,
}

pub struct SurfaceState {
    pub device_handle: DeviceHandle,
    pub surface: sys::Surface,
    pub swapchain: sys::Swapchain,
    pub swapchain_images: Vec<sys::Image>,
    pub swapchain_image_views: Vec<sys::ImageView>,
    /// `UNDEFINED` old layout discards prior contents; rebuilt on recreation.
    pub swapchain_prep_command_buffers: Vec<sys::CommandBuffer>,
    /// Second submit in the compute path, so the fence can fire first.
    pub swapchain_compute_present_command_buffers: Vec<sys::CommandBuffer>,
    /// Second submit in the graphics path.
    pub swapchain_render_present_command_buffers: Vec<sys::CommandBuffer>,
    /// Persistent per image, avoiding per-frame view/descriptor churn; rebuilt on resize.
    pub swapchain_texture_handles: Vec<super::TextureHandle>,
    pub width: u32,
    pub height: u32,
    pub format: sys::VkFormat,
    /// Reused when the swapchain is recreated.
    pub color_space: sys::VkColorSpaceKHR,
    /// Reused when the swapchain is recreated.
    pub composite_alpha: sys::CompositeAlpha,
    /// Cleared by `surface_take_suboptimal`.
    pub suboptimal: bool,
    /// `present_mode_dirty` forces recreation even at unchanged size.
    pub present_mode: sys::VkPresentModeKHR,
    pub present_mode_dirty: bool,
    pub depth_format: Option<DepthFormat>,
    pub depth_image: Option<sys::Image>,
    pub depth_memory: Option<sys::DeviceMemory>,
    pub depth_view: Option<sys::ImageView>,
    pub current_frame: usize,
    pub current_image_index: Option<u32>,
    pub frame_sync: Vec<FrameSync>,
    /// Lazily created on first acquire, reused every frame.
    pub scratch_texture_slots: Vec<Option<ScratchTextureSlot>>,
    /// Cleared at present; the slot persists.
    pub current_texture_handle: Option<super::TextureHandle>,
    pub frame_pending_gpu_commands: Vec<super::GpuCommand>,
    pub pending_acquire_count: u32,
    /// Waiting for GPU completion before `SwapchainReturned`.
    pub pending_swapchain_returns: Vec<(u32, crate::timeline::TimelineValue)>,
}

#[derive(Clone)]
#[expect(dead_code)]
pub struct PendingBuffer {
    pub buffer: BufferHandle,
    pub slot: u32,
    pub offset: u64,
}

/// Released after the descriptor registry lock is dropped.
pub struct PendingBufferGpuRelease {
    pub buffer: sys::Buffer,
    pub memory: sys::DeviceMemory,
    pub staging_buffer: Option<sys::Buffer>,
    pub staging_memory: Option<sys::DeviceMemory>,
    pub sparse_teardown: Option<SparseBufferTeardown>,
}

/// Unbind, recycle, and destroy after the timeline barrier.
#[expect(dead_code)]
pub struct SparseBufferTeardown {
    pub allocation_size: u64,
    pub block_size: u64,
    pub binds: Vec<(u64, sys::DeviceMemory, sys::VkDeviceSize)>,
}

/// Shared by every plane state; the last reference (after deferred deletion
/// retires) destroys the image and frees importer-side memory only.
pub struct ExternalImageOwner {
    device: sys::Device,
    image: sys::Image,
    memories: Vec<sys::DeviceMemory>,
    aspects: sys::ImageAspect,
}

#[cfg(unix)]
impl ExternalImageOwner {
    /// Takes ownership of `image`; add memory via `push_memory`.
    ///
    /// # Safety
    /// `image` was created on `device` and is destroyed nowhere else.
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

    /// Takes ownership of `memory` (allocated on `device`).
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
    /// All plane aspects; the ownership-barrier range.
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

/// Kept alive until the timeline reaches the queued barrier.
#[expect(dead_code)]
pub enum PendingDeletion {
    /// Plane view; the owner's last reference destroys image and memory.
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
        /// Unbind and recycle sparse tiles before destroying.
        sparse_teardown: Option<SparseBufferTeardown>,
    },
    /// Parent owns the Vk resources; only the descriptor index deregisters.
    BufferView {
        buffer_handle: BufferHandle,
    },
    /// Logical handle stays registered; destroy GPU objects only.
    ReplacedBufferGpu {
        buffer: sys::Buffer,
        memory: sys::DeviceMemory,
        staging_buffer: Option<sys::Buffer>,
        staging_memory: Option<sys::DeviceMemory>,
    },
    /// Unbind pages, recycle pool memory, destroy.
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

pub struct DeletionQueue {
    inner: super::super::shared::DeferredQueue<TimelineValue, PendingDeletion>,
}

impl DeletionQueue {
    pub const fn new() -> Self {
        Self {
            inner: super::super::shared::DeferredQueue::new(),
        }
    }

    pub fn queue(&mut self, barrier: TimelineValue, resource: PendingDeletion) {
        self.inner.push(barrier, resource);
    }

    pub fn drain_up_to(&mut self, completed: TimelineValue) -> Vec<PendingDeletion> {
        self.inner.drain_up_to(completed)
    }

    pub fn flush_all_drain(&mut self) -> Vec<PendingDeletion> {
        self.inner.flush_all().collect()
    }

    pub const fn len(&self) -> usize {
        self.inner.len()
    }
}

/// Destroys that may touch more than one context.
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

/// `registry` is the already-locked registry; passing it separately avoids
/// re-locking it (double-lock hazard).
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

/// # Safety
/// Handles were created on `device`, are unused by pending work, and are not
/// destroyed elsewhere.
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
    /// Without locking the descriptor registry.
    pub(crate) fn drain_deletion_queue_ready(
        &self,
        completed_values: &HashMap<super::ContextHandle, u64>,
    ) -> Vec<PendingDeletion> {
        self.deletion_queue
            .lock_unpoisoned()
            .drain_ready(completed_values)
    }

    /// Locks queue and registry internally; callable through `Arc<LogicalDevice>`.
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

    pub(crate) fn process_deletion_queue_for_device(
        &self,
        contexts: &SharedContextMap,
        device_handle: super::DeviceHandle,
    ) {
        let completed_values =
            snapshot_context_completed_values(&self.device, contexts, device_handle);
        self.process_deletion_queue_up_to(&completed_values);
    }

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

/// Cloned out before dropping the global backend lock.
pub type SharedLogicalDevice = Arc<LogicalDevice>;

/// Lets submit paths lock one context, not all state.
pub type SharedSubmissionContext = Arc<Mutex<SubmissionContext>>;

/// Kept alive until completion.
pub(super) type ComputeFencePoolEntry = (DeviceHandle, sys::Fence, Option<sys::CommandBuffer>);

pub(super) type ComputeFencePool = Mutex<HashMap<u64, ComputeFencePoolEntry>>;

/// Cloned into submit sessions.
pub(super) type SharedComputeFencePool = Arc<ComputeFencePool>;

/// Read/written independently of the global backend mutex.
pub type SharedContextMap = Arc<RwLock<HashMap<super::ContextHandle, SharedSubmissionContext>>>;

/// Cloned into submit sessions at context creation.
pub type SharedContextFrameTable = Arc<super::frame_table::ContextFrameTable>;

/// `Arc<RwLock<_>>` so recording takes read guards without the global mutex.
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

pub(super) struct StagingState {
    /// Command buffer kept alive until the fence signals (must not free pending).
    pub compute_fences: SharedComputeFencePool,
}

/// Bindless descriptors are per device.
pub(super) struct VulkanState {
    pub validation: crate::validation_env::Validation,
    pub instance: sys::Instance,
    pub physical_devices: Vec<PhysicalDeviceInfo>,
    pub devices: DeviceState,
    pub contexts: ContextState,
    pub resources: ResourceTables,
    pub staging: StagingState,
    /// Per-backend instance, avoiding global state in tests.
    pub slang_compiler: crate::slang::SlangCompiler,
    /// Set on `VK_ERROR_DEVICE_LOST`; polled without locks.
    pub device_lost: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Guards debug naming so a null function pointer is never called.
    pub enable_validation: bool,
    pub debug_utils: Option<sys::ext::DebugUtils>,
    pub debug_messenger: sys::DebugUtilsMessenger,
    pub validation_sink: Option<std::sync::Arc<super::debug_utils::ValidationSink>>,
    /// Surface extensions were enabled.
    pub surface_extensions: bool,
}
