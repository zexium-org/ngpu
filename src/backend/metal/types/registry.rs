use super::*;

#[derive(Default)]
struct HandleShard {
    /// Kind selects the free list on release.
    buffers: HashMap<BufferHandle, (u32, BufferKind)>,
    textures: HashMap<TextureHandle, MetalTextureSlots>,
    samplers: HashMap<SamplerHandle, u32>,
    accels: HashMap<AccelerationStructureHandle, u32>,
}

/// Test path only; production uses [`DescriptorRegistry::slot_last_seen`].
#[derive(Default)]
struct PendingFree {
    storage_buffer: Vec<(u32, TimelineValue)>,
    uniform_buffer: Vec<(u32, TimelineValue)>,
    texture: Vec<(u32, TimelineValue)>,
    storage_image: Vec<(u32, TimelineValue)>,
    sampler: Vec<(u32, TimelineValue)>,
}

const REGISTRY_SHARD_BITS: u32 = 4;
const REGISTRY_SHARD_COUNT: usize = 1 << REGISTRY_SHARD_BITS;
/// 2^64 / golden ratio, spreading handles across shards.
const SHARD_HASH_MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;

/// Bindless registry; layout matches `NgpuBindlessResources` in
/// `bindless_resources.slang`: six categories of `capacity` slots
/// (storage, uniform, sampled, storage-image, sampler, accel), LOCAL
/// indices recycled via free lists, global offset = category base + local.
/// Sharded by handle hash; shard/`pending` locks are leaves, never nested.
pub struct ResourceRegistry {
    storage_buffer: SlotAllocator,
    uniform_buffer: SlotAllocator,
    texture: SlotAllocator,
    storage_image: SlotAllocator,
    sampler: SlotAllocator,
    accel: SlotAllocator,
    pending: Mutex<PendingFree>,
    shards: [Mutex<HandleShard>; REGISTRY_SHARD_COUNT],
    /// Reverse slot -> owner map for residency declaration: a compute
    /// bind names slots, and the encoder must `useResources` the bound
    /// buffers/textures whether or not the caller declared uses
    /// (explicit-barrier style declares nothing). Sampler/accel slots
    /// are absent (samplers are not `MTLResource`s; accels are declared
    /// wholesale). Leaf lock, never nested with shard locks.
    by_slot: Mutex<HashMap<MetalSlotKey, BarrierResource>>,
}

impl ResourceRegistry {
    /// Every category draws local indices from `0..capacity`, the
    /// effective per-category capacity resolved at device creation.
    pub fn new(capacity: u32) -> Self {
        Self {
            storage_buffer: SlotAllocator::with_capacity(0, capacity),
            uniform_buffer: SlotAllocator::with_capacity(0, capacity),
            texture: SlotAllocator::with_capacity(0, capacity),
            storage_image: SlotAllocator::with_capacity(0, capacity),
            sampler: SlotAllocator::with_capacity(0, capacity),
            accel: SlotAllocator::with_capacity(0, capacity),
            pending: Mutex::default(),
            shards: std::array::from_fn(|_| Mutex::default()),
            by_slot: Mutex::default(),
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
            &self.texture,
            &self.storage_image,
            &self.sampler,
            &self.accel,
        ] {
            allocator.set_reclaim_hook(Arc::clone(hook));
        }
    }

    fn bind_slot(&self, key: MetalSlotKey, resource: BarrierResource) {
        self.by_slot.lock_unpoisoned().insert(key, resource);
    }

    fn unbind_slot(&self, key: MetalSlotKey) {
        self.by_slot.lock_unpoisoned().remove(&key);
    }

    /// Owners of `keys`, aligned with the input; `None` for sampler/accel
    /// slots and slots with no live owner.
    pub fn resolve_slots(&self, keys: &[MetalSlotKey]) -> Vec<Option<BarrierResource>> {
        let by_slot = self.by_slot.lock_unpoisoned();
        keys.iter().map(|key| by_slot.get(key).copied()).collect()
    }

    /// Top hash bits index the shard; fallback to shard 0 is unreachable.
    fn shard(&self, handle: u64) -> std::sync::MutexGuard<'_, HandleShard> {
        let hash = handle.wrapping_mul(SHARD_HASH_MULTIPLIER) >> (u64::BITS - REGISTRY_SHARD_BITS);
        let [first, ..] = &self.shards;
        self.shards
            .get(usize::try_from(hash).unwrap_or(0))
            .unwrap_or(first)
            .lock_unpoisoned()
    }

    /// Diagnostic only; visits shards one at a time.
    fn live_buffer_counts(&self) -> (usize, usize) {
        self.shards
            .iter()
            .fold((0, 0), |(scattered, broadcast), shard| {
                let guard = shard.lock_unpoisoned();
                let s = guard
                    .buffers
                    .values()
                    .filter(|(_, kind)| *kind == BufferKind::Scattered)
                    .count();
                (scattered + s, broadcast + guard.buffers.len() - s)
            })
    }

    /// Reserve low storage slots (frame-table selector + device table).
    pub fn ensure_storage_start(&self, min: u32) {
        self.storage_buffer.ensure_minimum_next(min);
    }

    /// Exhaustion is an error, never a panic or an out-of-category slot:
    /// overflow would bleed into the next category and corrupt shader reads.
    fn try_alloc_slot(
        category: crate::error::SlotCategory,
        allocator: &SlotAllocator,
    ) -> anyhow::Result<u32> {
        allocator
            .try_alloc()
            .ok_or_else(|| anyhow::Error::new(crate::error::SlotExhaustion::new(category)))
    }

    /// LOCAL storage index, reusing freed slots.
    ///
    /// # Errors
    /// On exhaustion, with leak diagnostics in the message.
    pub fn register_storage_buffer(&self, handle: BufferHandle) -> anyhow::Result<u32> {
        let local_index =
            Self::try_alloc_slot(crate::error::SlotCategory::Scattered, &self.storage_buffer)
                .map_err(|error| {
                    error.context(format!(
                        "next_index={} free={} pending_free={} \
                     live (Scattered, Broadcast)={:?}. Likely a per-frame leak in \
                     bind_map; check that all transient buffers (config_buf, \
                     scene_buf, indirect_buf, etc.) are explicitly freed via \
                     `recording.free_buffer(...)` and that `run_recording` evicts \
                     them at the end of the frame",
                        self.storage_buffer.next_fresh(),
                        self.storage_buffer.free_count(),
                        self.pending.lock_unpoisoned().storage_buffer.len(),
                        self.live_buffer_counts(),
                    ))
                })?;
        self.shard(handle.raw())
            .buffers
            .insert(handle, (local_index, BufferKind::Scattered));
        self.bind_slot(
            MetalSlotKey::StorageBuffer(local_index),
            BarrierResource::Buffer(handle),
        );
        Ok(local_index)
    }

    /// LOCAL uniform index; global offset via `uniform_global_index`.
    ///
    /// # Errors
    /// On exhaustion, as in [`Self::register_storage_buffer`].
    pub fn register_uniform_buffer(&self, handle: BufferHandle) -> anyhow::Result<u32> {
        let local_index =
            Self::try_alloc_slot(crate::error::SlotCategory::Broadcast, &self.uniform_buffer)
                .map_err(|error| {
                    error.context("Likely a per-frame leak in bind_map for Broadcast buffers")
                })?;
        self.shard(handle.raw())
            .buffers
            .insert(handle, (local_index, BufferKind::Broadcast));
        self.bind_slot(
            MetalSlotKey::UniformBuffer(local_index),
            BarrierResource::Buffer(handle),
        );
        Ok(local_index)
    }

    pub const fn uniform_global_index(&self, local_index: u32) -> u32 {
        local_index + self.capacity()
    }

    /// LOCAL sampled index; global offset via `texture_global_index`.
    ///
    /// # Errors
    /// On exhaustion.
    pub fn register_texture(&self, handle: TextureHandle) -> anyhow::Result<u32> {
        let local_index = Self::try_alloc_slot(crate::error::SlotCategory::Texture, &self.texture)?;
        let replaced = self
            .shard(handle.raw())
            .textures
            .entry(handle)
            .or_default()
            .sampled
            .replace(local_index);
        if let Some(old) = replaced
            && old != local_index
        {
            self.unbind_slot(MetalSlotKey::Texture(old));
        }
        self.bind_slot(
            MetalSlotKey::Texture(local_index),
            BarrierResource::Texture(handle),
        );
        Ok(local_index)
    }

    /// `Some(barrier)` parks the slot until `drain_pending_slots_up_to` promotes it;
    /// `None` only when the GPU is idle.
    #[cfg_attr(not(test), expect(dead_code))]
    pub fn release_texture_slot(
        &self,
        local_index: u32,
        barrier: Option<TimelineValue>,
        slot_pinned: bool,
    ) {
        self.unbind_slot(MetalSlotKey::Texture(local_index));
        release_slot(
            local_index,
            barrier,
            slot_pinned,
            &mut self.pending.lock_unpoisoned().texture,
            &self.texture,
        );
    }

    pub const fn texture_global_index(&self, local_index: u32) -> u32 {
        local_index + 2 * self.capacity()
    }

    /// LOCAL storage-image index; call once per mip level, in order.
    ///
    /// # Errors
    /// On exhaustion.
    pub fn register_storage_image(&self, handle: TextureHandle) -> anyhow::Result<u32> {
        let local_index = Self::try_alloc_slot(
            crate::error::SlotCategory::StorageImage,
            &self.storage_image,
        )?;
        self.shard(handle.raw())
            .textures
            .entry(handle)
            .or_default()
            .storage
            .push(local_index);
        self.bind_slot(
            MetalSlotKey::StorageImage(local_index),
            BarrierResource::Texture(handle),
        );
        Ok(local_index)
    }

    /// Reserve a storage-buffer slot owned by a long-lived entity (a
    /// frame-table row); owner releases via [`Self::free_slot`] once
    /// no in-flight submission can read it.
    ///
    /// # Errors
    /// On exhaustion.
    pub fn reserve_storage_buffer_slot(&self) -> anyhow::Result<u32> {
        Self::try_alloc_slot(crate::error::SlotCategory::Scattered, &self.storage_buffer)
    }

    /// Reserve a slot owned by a long-lived entity (e.g. surface drawable); owner
    /// releases via [`DescriptorRegistry::release_storage_image_slot`].
    ///
    /// # Errors
    /// On exhaustion.
    pub fn reserve_storage_image_slot(&self) -> anyhow::Result<u32> {
        Self::try_alloc_slot(
            crate::error::SlotCategory::StorageImage,
            &self.storage_image,
        )
    }

    /// Bind handle to a reserved slot; bumps no counters.
    pub fn bind_storage_image_slot(&self, handle: TextureHandle, local_index: u32) {
        let replaced = std::mem::replace(
            &mut self
                .shard(handle.raw())
                .textures
                .entry(handle)
                .or_default()
                .storage,
            vec![local_index],
        );
        for old in replaced {
            if old != local_index {
                self.unbind_slot(MetalSlotKey::StorageImage(old));
            }
        }
        self.bind_slot(
            MetalSlotKey::StorageImage(local_index),
            BarrierResource::Texture(handle),
        );
    }

    pub const fn storage_image_global_index(&self, local_index: u32) -> u32 {
        local_index + 3 * self.capacity()
    }

    /// # Errors
    /// On exhaustion.
    pub fn register_sampler(&self, handle: SamplerHandle) -> anyhow::Result<u32> {
        let local_index = Self::try_alloc_slot(crate::error::SlotCategory::Sampler, &self.sampler)?;
        self.shard(handle.raw())
            .samplers
            .insert(handle, local_index);
        Ok(local_index)
    }

    pub const fn sampler_global_index(&self, local_index: u32) -> u32 {
        local_index + 4 * self.capacity()
    }

    /// # Errors
    /// On exhaustion.
    pub fn register_accel(&self, handle: AccelerationStructureHandle) -> anyhow::Result<u32> {
        let local_index = Self::try_alloc_slot(crate::error::SlotCategory::Accel, &self.accel)?;
        self.shard(handle.raw()).accels.insert(handle, local_index);
        Ok(local_index)
    }

    pub const fn accel_global_index(&self, local_index: u32) -> u32 {
        local_index + 5 * self.capacity()
    }

    pub fn accel_slot_keys(&self, handle: AccelerationStructureHandle) -> Vec<MetalSlotKey> {
        self.shard(handle.raw())
            .accels
            .get(&handle)
            .copied()
            .map_or_default(|index| vec![MetalSlotKey::Accel(index)])
    }

    pub fn extract_accel_slots(&self, handle: AccelerationStructureHandle) -> Vec<MetalSlotKey> {
        self.shard(handle.raw())
            .accels
            .remove(&handle)
            .map_or_default(|index| vec![MetalSlotKey::Accel(index)])
    }

    /// Return the slot for reuse; `Some(barrier)` parks it pending GPU retirement,
    /// `None` only when idle.
    #[cfg_attr(not(test), expect(dead_code))]
    pub fn unregister_buffer(
        &self,
        handle: BufferHandle,
        barrier: Option<TimelineValue>,
        slot_pinned: bool,
    ) {
        let removed = self.shard(handle.raw()).buffers.remove(&handle);
        let Some((local_index, access)) = removed else {
            return;
        };
        self.unbind_slot(MetalSlotKey::from_buffer(access, local_index));
        let mut pending = self.pending.lock_unpoisoned();
        match access {
            BufferKind::Scattered => release_slot(
                local_index,
                barrier,
                slot_pinned,
                &mut pending.storage_buffer,
                &self.storage_buffer,
            ),
            BufferKind::Broadcast => release_slot(
                local_index,
                barrier,
                slot_pinned,
                &mut pending.uniform_buffer,
                &self.uniform_buffer,
            ),
        }
    }

    pub fn unregister_texture(&self, handle: TextureHandle) {
        let removed = self.shard(handle.raw()).textures.remove(&handle);
        if let Some(slots) = removed {
            for key in slots
                .sampled
                .map(MetalSlotKey::Texture)
                .into_iter()
                .chain(slots.storage.into_iter().map(MetalSlotKey::StorageImage))
            {
                self.unbind_slot(key);
            }
        }
    }

    /// Remove the handle mapping and return its slots; caller gates reuse.
    pub fn extract_texture_slots(&self, handle: TextureHandle) -> Vec<MetalSlotKey> {
        let keys: Vec<MetalSlotKey> = self
            .shard(handle.raw())
            .textures
            .remove(&handle)
            .map_or_default(|slots| {
                slots
                    .sampled
                    .map(MetalSlotKey::Texture)
                    .into_iter()
                    .chain(slots.storage.into_iter().map(MetalSlotKey::StorageImage))
                    .collect()
            });
        for key in &keys {
            self.unbind_slot(*key);
        }
        keys
    }

    pub fn texture_slot_keys(&self, handle: TextureHandle) -> Vec<MetalSlotKey> {
        self.shard(handle.raw())
            .textures
            .get(&handle)
            .map_or_default(|slots| {
                slots
                    .sampled
                    .map(MetalSlotKey::Texture)
                    .into_iter()
                    .chain(
                        slots
                            .storage
                            .iter()
                            .copied()
                            .map(MetalSlotKey::StorageImage),
                    )
                    .collect()
            })
    }

    /// Remove the handle mapping and return its slot; caller gates reuse.
    pub fn extract_sampler_slots(&self, handle: SamplerHandle) -> Vec<MetalSlotKey> {
        self.shard(handle.raw())
            .samplers
            .remove(&handle)
            .map_or_default(|index| vec![MetalSlotKey::Sampler(index)])
    }

    pub fn buffer_slot_keys(&self, handle: BufferHandle) -> Vec<MetalSlotKey> {
        self.shard(handle.raw())
            .buffers
            .get(&handle)
            .map_or_default(|&(local_index, access)| {
                vec![MetalSlotKey::from_buffer(access, local_index)]
            })
    }

    pub fn extract_buffer_slots(&self, handle: BufferHandle) -> Vec<MetalSlotKey> {
        let keys: Vec<MetalSlotKey> = self
            .shard(handle.raw())
            .buffers
            .remove(&handle)
            .map_or_default(|(local_index, access)| {
                vec![MetalSlotKey::from_buffer(access, local_index)]
            });
        for key in &keys {
            self.unbind_slot(*key);
        }
        keys
    }

    pub fn free_slot(&self, key: MetalSlotKey) {
        match key {
            MetalSlotKey::StorageBuffer(i) => self.storage_buffer.free(i),
            MetalSlotKey::UniformBuffer(i) => self.uniform_buffer.free(i),
            MetalSlotKey::Texture(i) => self.texture.free(i),
            MetalSlotKey::StorageImage(i) => self.storage_image.free(i),
            MetalSlotKey::Sampler(i) => self.sampler.free(i),
            MetalSlotKey::Accel(i) => self.accel.free(i),
        }
    }

    #[cfg_attr(not(test), expect(dead_code))]
    pub fn drain_pending_slots_up_to<F>(&self, signaled: TimelineValue, can_free: F)
    where
        F: Fn(MetalSlotKey) -> bool,
    {
        let ready = {
            let mut pending = self.pending.lock_unpoisoned();
            [
                take_ready(&mut pending.storage_buffer, signaled, |slot| {
                    can_free(MetalSlotKey::StorageBuffer(slot))
                }),
                take_ready(&mut pending.uniform_buffer, signaled, |slot| {
                    can_free(MetalSlotKey::UniformBuffer(slot))
                }),
                take_ready(&mut pending.texture, signaled, |slot| {
                    can_free(MetalSlotKey::Texture(slot))
                }),
                take_ready(&mut pending.storage_image, signaled, |slot| {
                    can_free(MetalSlotKey::StorageImage(slot))
                }),
                take_ready(&mut pending.sampler, signaled, |slot| {
                    can_free(MetalSlotKey::Sampler(slot))
                }),
            ]
        };
        let allocators = [
            &self.storage_buffer,
            &self.uniform_buffer,
            &self.texture,
            &self.storage_image,
            &self.sampler,
        ];
        for (slots, allocator) in ready.into_iter().zip(allocators) {
            for slot in slots {
                allocator.free(slot);
            }
        }
    }

    #[cfg(test)]
    pub fn drain_pending_slots_up_to_unpinned(&self, signaled: TimelineValue) {
        self.drain_pending_slots_up_to(signaled, |_| true);
    }

    /// Only after GPU idle is confirmed; per-frame path drains by signal instead.
    #[cfg(test)]
    pub fn drain_pending_slots(&self) {
        self.drain_pending_slots_up_to_unpinned(TimelineValue::MAX);
    }

    /// Allocatable slots; pending-free counts as occupied.
    pub fn available_slots(&self, category: crate::types::ResourceCategory) -> u32 {
        let allocator = match category {
            crate::types::ResourceCategory::Scattered => &self.storage_buffer,
            crate::types::ResourceCategory::Broadcast => &self.uniform_buffer,
            crate::types::ResourceCategory::Texture => &self.texture,
            crate::types::ResourceCategory::StorageImage => &self.storage_image,
            crate::types::ResourceCategory::Sampler => &self.sampler,
            crate::types::ResourceCategory::Accel => &self.accel,
        };
        allocator.capacity().saturating_sub(allocator.live_count())
    }

    #[cfg(test)]
    pub fn pending_buffer_slot_count(&self) -> usize {
        let pending = self.pending.lock_unpoisoned();
        pending.storage_buffer.len() + pending.uniform_buffer.len()
    }

    #[cfg(test)]
    pub fn free_storage_buffer_count(&self) -> usize {
        self.storage_buffer.free_count()
    }

    #[cfg(test)]
    pub fn free_uniform_buffer_count(&self) -> usize {
        self.uniform_buffer.free_count()
    }
}

#[cfg_attr(not(test), expect(dead_code))]
fn take_ready(
    pending: &mut Vec<(u32, TimelineValue)>,
    signaled: TimelineValue,
    can_free: impl Fn(u32) -> bool,
) -> Vec<u32> {
    pending
        .extract_if(.., |&mut (slot, barrier)| {
            barrier <= signaled && can_free(slot)
        })
        .map(|(slot, _)| slot)
        .collect()
}

#[cfg_attr(not(test), expect(dead_code))]
fn release_slot(
    local_index: u32,
    barrier: Option<TimelineValue>,
    slot_pinned: bool,
    pending: &mut Vec<(u32, TimelineValue)>,
    alloc: &SlotAllocator,
) {
    if slot_pinned || barrier.is_some() {
        let b = barrier.unwrap_or(0);
        pending.push((local_index, b));
    } else {
        alloc.free(local_index);
    }
}
