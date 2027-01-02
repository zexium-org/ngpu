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
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    for i in 0..50_000u64 {
        let handle = BufferHandle::from_raw(i + 1);
        reg.register_buffer_uav(handle).expect("slot available");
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
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    for i in 0..1_000u64 {
        let handle = BufferHandle::from_raw(i + 1);
        reg.register_buffer_uav(handle).expect("slot available");
        reg.register_buffer_srv(handle).expect("slot available");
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
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    for i in 0..1_000u64 {
        let handle = TextureHandle::from_raw(i + 1);
        reg.register_texture_sampled(handle)
            .expect("slot available");
        reg.register_texture_storage(handle)
            .expect("slot available");
        free_texture_slots(&reg, handle);
    }
    assert_eq!(reg.cbv_srv_uav.next_fresh(), 2);
    assert_eq!(reg.cbv_srv_uav.free_count(), 2);
}

#[test]
fn texture_mip_slots_recycled_and_reported() {
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    for i in 0..1_000u64 {
        let handle = TextureHandle::from_raw(i + 1);
        for _ in 0..4 {
            reg.register_texture_storage(handle)
                .expect("slot available");
        }
        reg.register_texture_sampled(handle)
            .expect("slot available");
        assert_eq!(reg.texture_slot_keys(handle).len(), 5);
        free_texture_slots(&reg, handle);
    }
    assert_eq!(reg.cbv_srv_uav.next_fresh(), 5);
    assert_eq!(reg.cbv_srv_uav.free_count(), 5);
}

#[test]
fn sampler_slots_recycled() {
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    for i in 0..5_000u64 {
        let handle = SamplerHandle::from_raw(i + 1);
        reg.register_sampler(handle).expect("slot available");
        reg.unregister_sampler(handle);
    }
    assert_eq!(reg.sampler.next_fresh(), 1);
    assert_eq!(reg.sampler.free_count(), 1);
}

#[test]
fn live_resources_get_distinct_slots() {
    const N: usize = 64;
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    let mut slots: Vec<u32> = (0..N)
        .map(|i| {
            reg.register_buffer_uav(BufferHandle::from_raw(i as u64 + 1))
                .expect("slot available")
        })
        .collect();
    slots.sort_unstable();
    slots.dedup();
    assert_eq!(slots.len(), N, "duplicate slots assigned to live resources");
}

#[test]
fn high_water_mark_bounded_by_live_count() {
    const LIVE: u32 = 8;
    const ROUNDS: u32 = 10_000;
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    let live = u64::from(LIVE);

    for handle in 1..=live {
        reg.register_buffer_uav(BufferHandle::from_raw(handle))
            .expect("slot available");
    }
    for handle in live + 1..=live + u64::from(ROUNDS) {
        free_buffer_slots(&reg, BufferHandle::from_raw(handle - live));
        reg.register_buffer_uav(BufferHandle::from_raw(handle))
            .expect("slot available");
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
    const CTX_A: ContextHandle = ContextHandle::from_raw(10);
    const SEQ: u64 = 5;
    let reg = Arc::new(ResourceRegistry::new(
        crate::runtime::DEFAULT_BINDLESS_CAPACITY.get(),
    ));
    let mut descriptors = DescriptorRegistry::new(Arc::clone(&reg));
    let handle = BufferHandle::from_raw(1);
    reg.register_buffer_uav(handle).expect("slot available");

    descriptors.reclaim_buffer_slots(handle, &[(CTX_A, SEQ)]);
    assert_eq!(
        reg.cbv_srv_uav.free_count(),
        0,
        "slot must not be freed yet"
    );

    descriptors.drain_ready_slot_reclamations(&HashMap::from([(CTX_A, SEQ - 1)]));
    assert_eq!(reg.cbv_srv_uav.free_count(), 0, "still in flight at seq 4");

    descriptors.drain_ready_slot_reclamations(&HashMap::from([(CTX_A, SEQ)]));
    assert_eq!(
        reg.cbv_srv_uav.free_count(),
        1,
        "slot freed after context retires"
    );
}

#[test]
fn slot_waits_for_all_referencing_contexts() {
    use crate::backend::ContextHandle;
    const CTX_A: ContextHandle = ContextHandle::from_raw(1);
    const CTX_B: ContextHandle = ContextHandle::from_raw(2);
    let reg = Arc::new(ResourceRegistry::new(
        crate::runtime::DEFAULT_BINDLESS_CAPACITY.get(),
    ));
    let mut descriptors = DescriptorRegistry::new(Arc::clone(&reg));
    let handle = BufferHandle::from_raw(2);
    reg.register_buffer_uav(handle).expect("slot available");

    descriptors.reclaim_buffer_slots(handle, &[(CTX_A, 3), (CTX_B, 7)]);

    descriptors.drain_ready_slot_reclamations(&HashMap::from([(CTX_A, 0), (CTX_B, 0)]));
    assert_eq!(reg.cbv_srv_uav.free_count(), 0);

    descriptors.drain_ready_slot_reclamations(&HashMap::from([(CTX_A, 3), (CTX_B, 0)]));
    assert_eq!(reg.cbv_srv_uav.free_count(), 0, "CTX_B still in flight");

    descriptors.drain_ready_slot_reclamations(&HashMap::from([(CTX_A, 3), (CTX_B, 7)]));
    assert_eq!(reg.cbv_srv_uav.free_count(), 1);
}

/// A context absent from the snapshot was destroyed: its requirement
/// counts as retired, so the slot frees on the next drain.
#[test]
fn slot_frees_when_referencing_context_destroyed() {
    use crate::backend::ContextHandle;
    const CTX_A: ContextHandle = ContextHandle::from_raw(10);
    let reg = Arc::new(ResourceRegistry::new(
        crate::runtime::DEFAULT_BINDLESS_CAPACITY.get(),
    ));
    let mut descriptors = DescriptorRegistry::new(Arc::clone(&reg));
    let handle = BufferHandle::from_raw(3);
    reg.register_buffer_uav(handle).expect("slot available");

    descriptors.reclaim_buffer_slots(handle, &[(CTX_A, 5)]);
    descriptors.drain_ready_slot_reclamations(&HashMap::new());
    assert_eq!(reg.cbv_srv_uav.free_count(), 1);
}

#[test]
fn sampler_registration_stops_at_heap_capacity() {
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    for handle in 1..=u64::from(MAX_BINDLESS_SAMPLERS) {
        reg.register_sampler(SamplerHandle::from_raw(handle))
            .expect("within capacity");
    }
    let error = reg
        .register_sampler(SamplerHandle::from_raw(
            u64::from(MAX_BINDLESS_SAMPLERS) + 1,
        ))
        .expect_err("sampler heap end must not be handed out");
    let marker = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<crate::error::SlotExhaustion>())
        .expect("typed exhaustion marker");
    assert_eq!(marker.category, crate::error::SlotCategory::Sampler);
    assert_eq!(marker.needed, 1);
    reg.unregister_sampler(SamplerHandle::from_raw(1));
    assert_eq!(
        reg.register_sampler(SamplerHandle::from_raw(
            u64::from(MAX_BINDLESS_SAMPLERS) + 1,
        ))
        .expect("freed slot recycles"),
        0
    );
}
