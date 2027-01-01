use super::{
    AccelerationStructureHandle, Arc, BufferHandle, ContextFenceEntry, ContextHandle, DeferredSlot,
    FxHashMap, HashMap, PendingSlotReclamation, ResourceRegistry, SamplerHandle, SmallContextMap,
    TextureHandle, slot_requirements_met,
};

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
        self.pending_slot_reclamations.push(PendingSlotReclamation {
            slot,
            requirements: merged.into_iter().collect(),
        });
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

    /// Takes `context_fences`, not the context map, to avoid lock-order deadlock.
    pub(crate) fn drain_ready_slot_reclamations(
        &mut self,
        context_fences: &HashMap<ContextHandle, ContextFenceEntry>,
    ) {
        // Empty requirements mean the queue-time snapshot found no context
        // that could reference the slot, so it is ready immediately. (The
        // device deletion queue keeps the stricter empty-means-wait rule:
        // its snapshots are taken differently.)
        for entry in self.pending_slot_reclamations.extract_if(.., |entry| {
            slot_requirements_met(&entry.requirements, context_fences)
        }) {
            self.resource_registry.free_deferred_slot(entry.slot);
        }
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
