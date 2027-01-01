use super::{
    AccelerationStructureHandle, Arc, BufferHandle, HashMap, MetalSlotKey, PendingSlotReclamation,
    ResourceRegistry, SamplerHandle, TextureHandle,
};

/// Slot recycling: submits stamp `slot_last_seen`, destroy queues reclamation,
/// slots free only after every referencing context retires. Never recycle
/// from `timeline_scheduled_max` or `TimelineValue::MAX`.
pub struct DescriptorRegistry {
    /// Registration never needs this lock.
    pub resource_registry: Arc<ResourceRegistry>,
    /// Slot to per-context last referencing seq.
    pub slot_last_seen: HashMap<MetalSlotKey, HashMap<super::super::ContextHandle, u64>>,
    pub pending_slot_reclamations: Vec<PendingSlotReclamation>,
}

impl DescriptorRegistry {
    pub(crate) fn new(resource_registry: Arc<ResourceRegistry>) -> Self {
        Self {
            resource_registry,
            slot_last_seen: HashMap::new(),
            pending_slot_reclamations: Vec::new(),
        }
    }

    pub(crate) fn record_slot_usage(
        &mut self,
        ctx: super::super::ContextHandle,
        seq: u64,
        slots: impl IntoIterator<Item = MetalSlotKey>,
    ) {
        for slot in slots {
            self.slot_last_seen
                .entry(slot)
                .or_default()
                .entry(ctx)
                .and_modify(|v| *v = (*v).max(seq))
                .or_insert(seq);
        }
    }

    /// `fallback` snapshots every context that could have referenced the slot
    /// through a path that records no usage (sampler binds without category
    /// metadata, dispatch batches). Without it such slots would recycle while
    /// an unrecorded submission still reads them. Empty merged requirements
    /// mean no context could reference the slot, so it drains immediately.
    pub(crate) fn queue_slot_reclamation(
        &mut self,
        slot: MetalSlotKey,
        fallback: &[(super::super::ContextHandle, u64)],
    ) {
        let mut merged: HashMap<super::super::ContextHandle, u64> =
            fallback.iter().copied().collect();
        if let Some(map) = self.slot_last_seen.remove(&slot) {
            for (ctx, seq) in map {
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
        fallback: &[(super::super::ContextHandle, u64)],
    ) {
        let slots = self.resource_registry.extract_buffer_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(slot, fallback);
        }
    }

    pub(crate) fn reclaim_texture_slot(
        &mut self,
        key: MetalSlotKey,
        fallback: &[(super::super::ContextHandle, u64)],
    ) {
        self.queue_slot_reclamation(key, fallback);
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

    /// Missing context entry means destroyed, treated as retired.
    pub(crate) fn drain_ready_slot_reclamations(
        &mut self,
        completed_values: &HashMap<super::super::ContextHandle, u64>,
    ) {
        while let Some(i) = self.pending_slot_reclamations.iter().position(|entry| {
            entry.requirements.iter().all(|(ctx_id, required_seq)| {
                completed_values
                    .get(ctx_id)
                    .is_none_or(|&v| v >= *required_seq)
            })
        }) {
            let entry = self.pending_slot_reclamations.swap_remove(i);
            self.resource_registry.free_slot(entry.slot);
        }
    }

    /// `base` merged with live `slot_last_seen` entries for this buffer's slots.
    pub(crate) fn bindless_retirement_requirements_for_buffer(
        &self,
        handle: BufferHandle,
        base: Vec<(super::super::ContextHandle, u64)>,
    ) -> Vec<(super::super::ContextHandle, u64)> {
        let slots = self.resource_registry.buffer_slot_keys(handle);
        let mut merged: HashMap<super::super::ContextHandle, u64> = base.into_iter().collect();
        for &slot in &slots {
            if let Some(map) = self.slot_last_seen.get(&slot) {
                for (ctx, seq) in map {
                    merged
                        .entry(*ctx)
                        .and_modify(|v| *v = (*v).max(*seq))
                        .or_insert(*seq);
                }
            }
        }
        merged.into_iter().collect()
    }

    /// GPU known idle.
    pub(crate) fn drain_pending_slots(&mut self) {
        self.drain_ready_slot_reclamations(&HashMap::new());
        #[cfg(test)]
        self.resource_registry.drain_pending_slots();
    }

    #[cfg_attr(not(test), expect(dead_code))]
    pub(crate) fn unregister_buffer(&mut self, handle: BufferHandle) {
        let () = self.reclaim_buffer_slots(handle, &[]);
    }

    pub(crate) fn unregister_texture(&self, handle: TextureHandle) {
        self.resource_registry.unregister_texture(handle);
    }

    #[expect(dead_code)]
    pub(crate) fn release_texture_slot(&mut self, local_index: u32) {
        self.reclaim_texture_slot(MetalSlotKey::Texture(local_index), &[]);
    }

    pub(crate) fn release_storage_image_slot(
        &mut self,
        local_index: u32,
        fallback: &[(super::super::ContextHandle, u64)],
    ) {
        self.reclaim_texture_slot(MetalSlotKey::StorageImage(local_index), fallback);
    }

    pub(crate) fn reclaim_accel_slots(
        &mut self,
        handle: AccelerationStructureHandle,
        fallback: &[(super::super::ContextHandle, u64)],
    ) -> Vec<MetalSlotKey> {
        let slots = self.resource_registry.extract_accel_slots(handle);
        for slot in slots.iter().copied() {
            self.queue_slot_reclamation(slot, fallback);
        }
        slots
    }

    pub(crate) fn bindless_retirement_requirements_for_accel(
        &self,
        handle: AccelerationStructureHandle,
        base: Vec<(super::super::ContextHandle, u64)>,
    ) -> Vec<(super::super::ContextHandle, u64)> {
        let slots = self.resource_registry.accel_slot_keys(handle);
        let mut merged: std::collections::HashMap<super::super::ContextHandle, u64> =
            base.into_iter().collect();
        for &slot in &slots {
            if let Some(map) = self.slot_last_seen.get(&slot) {
                for (ctx, seq) in map {
                    merged
                        .entry(*ctx)
                        .and_modify(|v| *v = (*v).max(*seq))
                        .or_insert(*seq);
                }
            }
        }
        merged.into_iter().collect()
    }
}
