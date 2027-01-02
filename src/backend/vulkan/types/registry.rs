use super::super::super::shared::{RequirementQueue, SlotAllocator};
use super::super::super::{
    AccelerationStructureHandle, BufferHandle, SamplerHandle, TextureHandle,
};
use super::state::SharedContextMap;
use crate::backend::vulkan::sys;
use crate::sync::{MutexExt, RwLockExt};
use crate::timeline::SmallContextMap;
use rustc_hash::FxHashMap;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SlotKey {
    StorageBuffer(u32),
    UniformBuffer(u32),
    SampledTexture(u32),
    StorageImage(u32),
    Sampler(u32),
    Accel(u32),
}

/// Shared bindless state behind `Arc<Mutex<_>>`, so submit paths can lock it
/// independently of the global backend mutex.
pub struct DescriptorRegistry {
    pub resource_registry: Arc<ResourceRegistry>,
    /// Per-context last-submitted seq referencing each slot; entry removed when
    /// the slot is queued for reclamation.
    pub slot_last_seen: FxHashMap<SlotKey, SmallContextMap<u64>>,
    pub pending_slot_reclamations: RequirementQueue<super::super::ContextHandle, SlotKey>,
}

impl DescriptorRegistry {
    pub(crate) fn new(resource_registry: Arc<ResourceRegistry>) -> Self {
        Self {
            resource_registry,
            slot_last_seen: FxHashMap::default(),
            // Empty requirements: no context could reference the slot.
            pending_slot_reclamations: RequirementQueue::new(false),
        }
    }

    pub(crate) fn record_slot_usage(
        &mut self,
        ctx: super::super::ContextHandle,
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

    /// `fallback` (all-context last submissions at destroy) merges into the
    /// recorded requirements, covering uses that escaped recording. Empty
    /// only where retirement is already gated elsewhere or the resource was
    /// never published to a submission.
    pub(crate) fn queue_slot_reclamation(
        &mut self,
        slot: SlotKey,
        fallback: &[(super::super::ContextHandle, u64)],
    ) {
        let mut merged: HashMap<super::super::ContextHandle, u64> =
            fallback.iter().copied().collect();
        if let Some(map) = self.slot_last_seen.remove(&slot) {
            for (ctx, seq) in map.iter() {
                merged
                    .entry(ctx)
                    .and_modify(|v| *v = (*v).max(seq))
                    .or_insert(seq);
            }
        }
        self.pending_slot_reclamations
            .push(merged.into_iter().collect(), slot);
    }

    pub(crate) fn reclaim_buffer_slots(
        &mut self,
        handle: BufferHandle,
        fallback: &[(super::super::ContextHandle, u64)],
    ) {
        let slots = self.resource_registry.extract_buffer_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(slot, fallback);
        }
    }

    pub(crate) fn reclaim_texture_slots(
        &mut self,
        handle: TextureHandle,
        fallback: &[(super::super::ContextHandle, u64)],
    ) {
        let slots = self.resource_registry.extract_texture_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(slot, fallback);
        }
    }

    pub(crate) fn reclaim_sampler_slots(
        &mut self,
        handle: SamplerHandle,
        fallback: &[(super::super::ContextHandle, u64)],
    ) {
        let slots = self.resource_registry.extract_sampler_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(slot, fallback);
        }
    }

    pub(crate) fn reclaim_accel_slots(
        &mut self,
        handle: AccelerationStructureHandle,
        fallback: &[(super::super::ContextHandle, u64)],
    ) {
        let slots = self.resource_registry.extract_accel_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(slot, fallback);
        }
    }

    pub(crate) fn bindless_retirement_requirements_for_accel(
        &self,
        handle: AccelerationStructureHandle,
        base: Vec<(super::super::ContextHandle, u64)>,
    ) -> Vec<(super::super::ContextHandle, u64)> {
        let slots = self.resource_registry.accel_slot_keys(handle);
        self.merge_slot_requirements(&slots, base)
    }

    /// Takes a pre-snapshotted completion map, so no semaphore query happens under
    /// the descriptors lock. Missing entry: context destroyed, fully retired.
    /// Epoch-bucketed: cost is `O(retired + contexts with pending slots)`,
    /// independent of how many slots are still pending.
    pub(crate) fn drain_ready_slot_reclamations(
        &mut self,
        completed_values: &HashMap<super::super::ContextHandle, u64>,
    ) {
        for (_, slot) in self.pending_slot_reclamations.drain_ready(completed_values) {
            self.resource_registry.free_slot(slot);
        }
    }

    /// Unfulfilled slot-reclamation requirements; exhaustion scan only.
    pub(crate) fn pending_slot_requirements(
        &self,
        completed_values: &HashMap<super::super::ContextHandle, u64>,
    ) -> Vec<(super::super::ContextHandle, u64)> {
        self.pending_slot_reclamations
            .pending_requirements(completed_values)
    }

    /// `base` merged with live `slot_last_seen` entries for this buffer's slots.
    pub(crate) fn bindless_retirement_requirements_for_buffer(
        &self,
        handle: BufferHandle,
        base: Vec<(super::super::ContextHandle, u64)>,
    ) -> Vec<(super::super::ContextHandle, u64)> {
        let slots = self.resource_registry.buffer_slot_keys(handle);
        self.merge_slot_requirements(&slots, base)
    }

    pub(crate) fn bindless_retirement_requirements_for_texture(
        &self,
        handle: TextureHandle,
        base: Vec<(super::super::ContextHandle, u64)>,
    ) -> Vec<(super::super::ContextHandle, u64)> {
        let slots = self.resource_registry.texture_slot_keys(handle);
        self.merge_slot_requirements(&slots, base)
    }

    fn merge_slot_requirements(
        &self,
        slots: &[SlotKey],
        base: Vec<(super::super::ContextHandle, u64)>,
    ) -> Vec<(super::super::ContextHandle, u64)> {
        // Single-epoch fast path: base and every slot map name at most
        // one context (the common destroy), so fold the maximum in
        // place with no HashMap allocation.
        if base.len() <= 1 {
            let mut single = base.first().copied();
            let mut multi = false;
            for &slot in slots {
                if let Some(map) = self.slot_last_seen.get(&slot) {
                    for (ctx, seq) in map.iter() {
                        match single {
                            None => single = Some((ctx, seq)),
                            Some((held, value)) if held == ctx => {
                                single = Some((held, value.max(seq)));
                            }
                            Some(_) => multi = true,
                        }
                    }
                }
            }
            if !multi {
                let mut base = base;
                base.clear();
                base.extend(single);
                return base;
            }
        }
        let mut merged: HashMap<super::super::ContextHandle, u64> = base.into_iter().collect();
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
pub(in super::super) fn snapshot_context_completed_values(
    device: &sys::Device,
    contexts: &SharedContextMap,
    for_device: super::super::DeviceHandle,
) -> HashMap<super::super::ContextHandle, u64> {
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
pub struct ResourceRegistry {
    pub(super) storage_buffer: SlotAllocator,
    pub(super) uniform_buffer: SlotAllocator,
    pub(super) sampled_texture: SlotAllocator,
    pub(super) storage_image: SlotAllocator,
    pub(super) sampler: SlotAllocator,
    accel: SlotAllocator,
    shards: [Mutex<HandleShard>; REGISTRY_SHARD_COUNT],
}

/// Exhaustion is an error, never a panic or an out-of-heap descriptor
/// write. The typed marker lets the frontend wait for retirement or
/// report `SlotExhausted`; blockers come from its backend scan.
fn try_alloc_slot(
    allocator: &SlotAllocator,
    category: crate::error::SlotCategory,
) -> anyhow::Result<u32> {
    allocator
        .try_alloc()
        .ok_or_else(|| anyhow::Error::new(crate::error::SlotExhaustion::new(category)))
}

impl ResourceRegistry {
    /// Every category draws from `0..capacity`, the effective
    /// per-category bindless capacity resolved at device creation.
    pub fn new(capacity: u32) -> Self {
        Self {
            storage_buffer: SlotAllocator::with_capacity(0, capacity),
            uniform_buffer: SlotAllocator::with_capacity(0, capacity),
            sampled_texture: SlotAllocator::with_capacity(0, capacity),
            storage_image: SlotAllocator::with_capacity(0, capacity),
            sampler: SlotAllocator::with_capacity(0, capacity),
            accel: SlotAllocator::with_capacity(0, capacity),
            shards: std::array::from_fn(|_| Mutex::default()),
        }
    }

    /// Effective per-category capacity (all categories share it).
    pub const fn capacity(&self) -> u32 {
        self.storage_buffer.capacity()
    }

    /// Exhaustion in any category drains retired slot reclamations once
    /// and retries; see `SlotAllocator::set_reclaim_hook`.
    pub fn set_reclaim_hook(&self, hook: &Arc<dyn Fn() + Send + Sync>) {
        for allocator in [
            &self.storage_buffer,
            &self.uniform_buffer,
            &self.sampled_texture,
            &self.storage_image,
            &self.sampler,
            &self.accel,
        ] {
            allocator.set_reclaim_hook(Arc::clone(hook));
        }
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

    pub fn register_buffer(&self, handle: BufferHandle, is_storage: bool) -> anyhow::Result<u32> {
        let (allocator, category) = if is_storage {
            (&self.storage_buffer, crate::error::SlotCategory::Scattered)
        } else {
            (&self.uniform_buffer, crate::error::SlotCategory::Broadcast)
        };
        let index = try_alloc_slot(allocator, category)?;
        self.shard(handle.raw())
            .buffers
            .insert(handle, (index, is_storage));
        Ok(index)
    }

    /// Reserves `[0, min)` for frame-table protocol slots.
    pub fn ensure_storage_start(&self, min: u32) {
        self.storage_buffer.ensure_minimum_next(min);
    }

    /// A texture holds at most one sampled slot.
    pub fn register_sampled_texture(&self, handle: TextureHandle) -> anyhow::Result<u32> {
        let index = try_alloc_slot(&self.sampled_texture, crate::error::SlotCategory::Texture)?;
        let previous = self
            .shard(handle.raw())
            .textures
            .entry(handle)
            .or_default()
            .sampled
            .replace(index);
        debug_assert!(
            previous.is_none(),
            "texture {handle} registered a second sampled slot"
        );
        Ok(index)
    }

    /// Next mip level, in `storage[mip]` order.
    pub fn register_storage_texture(&self, handle: TextureHandle) -> anyhow::Result<u32> {
        let index = try_alloc_slot(
            &self.storage_image,
            crate::error::SlotCategory::StorageImage,
        )?;
        self.shard(handle.raw())
            .textures
            .entry(handle)
            .or_default()
            .storage
            .push(index);
        Ok(index)
    }

    pub fn register_sampler(&self, handle: SamplerHandle) -> anyhow::Result<u32> {
        let index = try_alloc_slot(&self.sampler, crate::error::SlotCategory::Sampler)?;
        self.shard(handle.raw()).samplers.insert(handle, index);
        Ok(index)
    }

    pub fn register_accel(&self, handle: AccelerationStructureHandle) -> anyhow::Result<u32> {
        let index = try_alloc_slot(&self.accel, crate::error::SlotCategory::Accel)?;
        self.shard(handle.raw()).accels.insert(handle, index);
        Ok(index)
    }

    pub fn accel_slot_keys(&self, handle: AccelerationStructureHandle) -> Vec<SlotKey> {
        self.shard(handle.raw())
            .accels
            .get(&handle)
            .copied()
            .map_or_default(|index| vec![SlotKey::Accel(index)])
    }

    /// Removes the mapping without recycling the slot(s).
    pub fn extract_accel_slots(&self, handle: AccelerationStructureHandle) -> Vec<SlotKey> {
        self.shard(handle.raw())
            .accels
            .remove(&handle)
            .map_or_default(|index| vec![SlotKey::Accel(index)])
    }

    /// Slot keys without removing the registry entry.
    pub fn buffer_slot_keys(&self, handle: BufferHandle) -> Vec<SlotKey> {
        self.shard(handle.raw()).buffers.get(&handle).map_or_else(
            Vec::new,
            |&(index, is_storage)| {
                vec![if is_storage {
                    SlotKey::StorageBuffer(index)
                } else {
                    SlotKey::UniformBuffer(index)
                }]
            },
        )
    }

    /// Slot keys without removing the registry entry.
    pub fn texture_slot_keys(&self, handle: TextureHandle) -> Vec<SlotKey> {
        self.shard(handle.raw())
            .textures
            .get(&handle)
            .map_or_default(TextureSlots::keys)
    }

    /// Removes the mapping without recycling the slot(s).
    pub fn extract_buffer_slots(&self, handle: BufferHandle) -> Vec<SlotKey> {
        let removed = self.shard(handle.raw()).buffers.remove(&handle);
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
        self.shard(handle.raw())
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
        self.shard(handle.raw())
            .samplers
            .remove(&handle)
            .map_or_else(Vec::new, |index| vec![SlotKey::Sampler(index)])
    }

    #[cfg(test)]
    pub fn unregister_sampler(&self, handle: SamplerHandle) {
        let removed = self.shard(handle.raw()).samplers.remove(&handle);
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
        allocator.capacity().saturating_sub(allocator.live_count())
    }
}
