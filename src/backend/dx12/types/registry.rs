use super::{
    AccelerationStructureHandle, BufferHandle, DeferredSlot, HashMap, MAX_BINDLESS_SAMPLERS, Mutex,
    MutexExt, SamplerHandle, TextureHandle,
};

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
pub struct ResourceRegistry {
    /// Unified allocator: all CBV/SRV/UAV descriptors share one heap.
    pub(super) cbv_srv_uav: super::super::super::shared::SlotAllocator,
    pub(super) sampler: super::super::super::shared::SlotAllocator,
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
    /// `capacity` is the effective CBV/SRV/UAV heap size; the sampler
    /// heap always uses the D3D12 sampler limit.
    pub fn new(capacity: u32) -> Self {
        Self {
            cbv_srv_uav: super::super::super::shared::SlotAllocator::with_capacity(0, capacity),
            sampler: super::super::super::shared::SlotAllocator::with_capacity(
                0,
                MAX_BINDLESS_SAMPLERS,
            ),
            shards: std::array::from_fn(|_| Mutex::default()),
        }
    }

    /// Effective CBV/SRV/UAV heap capacity.
    pub const fn capacity(&self) -> u32 {
        self.cbv_srv_uav.capacity()
    }

    /// Exhaustion in either heap drains retired slot reclamations once
    /// and retries; see `SlotAllocator::set_reclaim_hook`.
    pub fn set_reclaim_hook(&self, hook: std::sync::Arc<dyn Fn() + Send + Sync>) {
        self.cbv_srv_uav
            .set_reclaim_hook(std::sync::Arc::clone(&hook));
        self.sampler.set_reclaim_hook(hook);
    }

    fn alloc_cbv_srv_uav(&self) -> anyhow::Result<u32> {
        self.cbv_srv_uav.try_alloc().ok_or_else(|| {
            anyhow::Error::new(crate::error::SlotExhaustion::new(
                crate::error::SlotCategory::CbvSrvUav,
            ))
        })
    }

    fn alloc_sampler(&self) -> anyhow::Result<u32> {
        self.sampler.try_alloc().ok_or_else(|| {
            anyhow::Error::new(crate::error::SlotExhaustion::new(
                crate::error::SlotCategory::Sampler,
            ))
        })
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

    pub fn register_buffer_cbv(&self, handle: BufferHandle) -> anyhow::Result<u32> {
        let offset = self.alloc_cbv_srv_uav()?;
        self.shard(handle.raw())
            .buffer_offsets
            .insert(handle, offset);
        Ok(offset)
    }

    pub fn register_buffer_srv(&self, handle: BufferHandle) -> anyhow::Result<u32> {
        let offset = self.alloc_cbv_srv_uav()?;
        self.shard(handle.raw())
            .buffer_srv_offsets
            .insert(handle, offset);
        Ok(offset)
    }

    pub fn register_buffer_uav(&self, handle: BufferHandle) -> anyhow::Result<u32> {
        let offset = self.alloc_cbv_srv_uav()?;
        self.shard(handle.raw())
            .buffer_offsets
            .insert(handle, offset);
        Ok(offset)
    }

    pub fn register_texture_sampled(&self, handle: TextureHandle) -> anyhow::Result<u32> {
        let offset = self.alloc_cbv_srv_uav()?;
        self.shard(handle.raw())
            .texture_slots
            .entry(handle)
            .or_default()
            .sampled = Some(offset);
        Ok(offset)
    }

    /// Call once per mip level, in order.
    pub fn register_texture_storage(&self, handle: TextureHandle) -> anyhow::Result<u32> {
        let offset = self.alloc_cbv_srv_uav()?;
        self.shard(handle.raw())
            .texture_slots
            .entry(handle)
            .or_default()
            .storage
            .push(offset);
        Ok(offset)
    }

    pub fn texture_slot_keys(&self, handle: TextureHandle) -> Vec<u32> {
        self.shard(handle.raw())
            .texture_slots
            .get(&handle)
            .map_or_default(TextureSlotSet::all)
    }

    pub fn register_sampler(&self, handle: SamplerHandle) -> anyhow::Result<u32> {
        let offset = self.alloc_sampler()?;
        self.shard(handle.raw())
            .sampler_offsets
            .insert(handle, offset);
        Ok(offset)
    }

    pub fn register_accel(&self, handle: AccelerationStructureHandle) -> anyhow::Result<u32> {
        let offset = self.alloc_cbv_srv_uav()?;
        self.shard(handle.raw())
            .accel_offsets
            .insert(handle, offset);
        Ok(offset)
    }

    pub fn extract_accel_slots(&self, handle: AccelerationStructureHandle) -> Vec<u32> {
        self.shard(handle.raw())
            .accel_offsets
            .remove(&handle)
            .into_iter()
            .collect()
    }

    pub fn accel_offset(&self, handle: AccelerationStructureHandle) -> Option<u32> {
        self.shard(handle.raw()).accel_offsets.get(&handle).copied()
    }

    pub fn buffer_slot_keys(&self, handle: BufferHandle) -> Vec<u32> {
        let shard = self.shard(handle.raw());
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
        self.shard(handle.raw())
            .buffer_srv_offsets
            .get(&handle)
            .copied()
    }

    /// For permanent device-lifetime slots.
    pub fn alloc_cbv_srv_uav_slot(&self) -> anyhow::Result<u32> {
        self.alloc_cbv_srv_uav()
    }

    /// Caller must queue reclamation; slots are not recycled here.
    pub fn extract_buffer_slots(&self, handle: BufferHandle) -> Vec<u32> {
        let mut shard = self.shard(handle.raw());
        shard
            .buffer_offsets
            .remove(&handle)
            .into_iter()
            .chain(shard.buffer_srv_offsets.remove(&handle))
            .collect()
    }

    /// Caller must queue reclamation; slots are not recycled here.
    pub fn extract_texture_slots(&self, handle: TextureHandle) -> Vec<u32> {
        self.shard(handle.raw())
            .texture_slots
            .remove(&handle)
            .map_or_default(|set| set.all())
    }

    pub fn free_cbv_srv_uav_slot(&self, slot: u32) {
        self.cbv_srv_uav.free(slot);
    }

    /// Caller must queue reclamation; slot is not recycled here.
    pub fn extract_sampler_slots(&self, handle: SamplerHandle) -> Vec<DeferredSlot> {
        let removed = self.shard(handle.raw()).sampler_offsets.remove(&handle);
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
        let removed = self.shard(handle.raw()).sampler_offsets.remove(&handle);
        if let Some(offset) = removed {
            self.sampler.free(offset);
        }
    }

    /// All non-sampler categories share the unified heap pool.
    pub fn available_slots(&self, category: crate::types::ResourceCategory) -> u32 {
        match category {
            crate::types::ResourceCategory::Sampler => self
                .sampler
                .capacity()
                .saturating_sub(self.sampler.live_count()),
            _ => self
                .cbv_srv_uav
                .capacity()
                .saturating_sub(self.cbv_srv_uav.live_count()),
        }
    }

    pub const fn max_slots(&self, category: crate::types::ResourceCategory) -> u32 {
        match category {
            crate::types::ResourceCategory::Sampler => self.sampler.capacity(),
            _ => self.cbv_srv_uav.capacity(),
        }
    }
}
