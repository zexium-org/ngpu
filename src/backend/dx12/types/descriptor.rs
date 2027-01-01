use super::{
    AccelerationStructureHandle, Arc, BufferHandle, ContextHandle, DeferredSlot, FxHashMap,
    HashMap, ResourceRegistry, SamplerHandle, SmallContextMap, TextureHandle,
};

/// Shared bindless state behind `Arc<Mutex<>>` on [`LogicalDevice`].
pub struct DescriptorRegistry {
    pub resource_registry: Arc<ResourceRegistry>,
    /// Slot to per-context last-submitted seq; removed when reclamation is queued.
    pub slot_last_seen: FxHashMap<DeferredSlot, SmallContextMap<u64>>,
    pub pending_slot_reclamations:
        super::super::super::shared::RequirementQueue<ContextHandle, DeferredSlot>,
}

impl DescriptorRegistry {
    pub(crate) fn new(resource_registry: Arc<ResourceRegistry>) -> Self {
        Self {
            resource_registry,
            slot_last_seen: FxHashMap::default(),
            // Empty requirements: no context could reference the slot.
            pending_slot_reclamations: super::super::super::shared::RequirementQueue::new(false),
        }
    }

    pub(crate) fn record_slot_usage(
        &mut self,
        ctx: super::super::ContextHandle,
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

    /// `fallback` snapshots every context that could have referenced the slot
    /// through a path that records no usage (sampler binds before category
    /// recording, the frame table, copy-only uses). Without it such slots
    /// queued with no requirements and never recycled while a context lived.
    pub(crate) fn queue_slot_reclamation(
        &mut self,
        slot: DeferredSlot,
        fallback: &[(ContextHandle, u64)],
    ) {
        let mut merged: HashMap<ContextHandle, u64> = fallback.iter().copied().collect();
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
        fallback: &[(ContextHandle, u64)],
    ) {
        let slots = self.resource_registry.extract_buffer_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(DeferredSlot::CbvSrvUav(slot), fallback);
        }
    }

    pub(crate) fn reclaim_texture_slots(
        &mut self,
        handle: TextureHandle,
        fallback: &[(ContextHandle, u64)],
    ) {
        let slots = self.resource_registry.extract_texture_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(DeferredSlot::CbvSrvUav(slot), fallback);
        }
    }

    pub(crate) fn reclaim_sampler_slots(
        &mut self,
        handle: SamplerHandle,
        fallback: &[(ContextHandle, u64)],
    ) {
        let slots = self.resource_registry.extract_sampler_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(slot, fallback);
        }
    }

    pub(crate) fn reclaim_accel_slots(
        &mut self,
        handle: AccelerationStructureHandle,
        fallback: &[(ContextHandle, u64)],
    ) {
        let slots = self.resource_registry.extract_accel_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(DeferredSlot::CbvSrvUav(slot), fallback);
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
        base: Vec<(super::super::ContextHandle, u64)>,
    ) -> Vec<(super::super::ContextHandle, u64)> {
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

    /// Takes a pre-snapshotted completion map, so no fence query happens
    /// under the descriptors lock. Empty requirements mean the queue-time
    /// snapshot found no context that could reference the slot, so it is
    /// ready immediately. (The device deletion queue keeps the stricter
    /// empty-means-wait rule: its snapshots are taken differently.)
    /// Epoch-bucketed: cost is `O(retired + contexts with pending slots)`.
    pub(crate) fn drain_ready_slot_reclamations(
        &mut self,
        completed: &HashMap<ContextHandle, u64>,
    ) {
        for (_, slot) in self.pending_slot_reclamations.drain_ready(completed) {
            self.resource_registry.free_deferred_slot(slot);
        }
    }

    /// Unfulfilled slot-reclamation requirements; exhaustion scan only.
    pub(crate) fn pending_slot_requirements(
        &self,
        completed: &HashMap<ContextHandle, u64>,
    ) -> Vec<(ContextHandle, u64)> {
        self.pending_slot_reclamations
            .pending_requirements(completed)
    }

    /// Base requirements merged with `slot_last_seen`, as per-context pairs:
    /// contexts share no fence value space, so counters cannot be maxed together.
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
        slots: &[u32],
        base: Vec<(super::super::ContextHandle, u64)>,
    ) -> Vec<(super::super::ContextHandle, u64)> {
        // Single-epoch fast path: base and every slot map name at most
        // one context (the common destroy), so fold the maximum in
        // place with no HashMap allocation.
        if base.len() <= 1 {
            let mut single = base.first().copied();
            let mut multi = false;
            for &slot in slots {
                if let Some(map) = self.slot_last_seen.get(&DeferredSlot::CbvSrvUav(slot)) {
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
