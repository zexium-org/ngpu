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
    let reg = ResourceRegistry::new();
    for i in 0..1_000u64 {
        let handle = i as BufferHandle;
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
    let reg = ResourceRegistry::new();
    for i in 0..1_000u64 {
        let handle = i as TextureHandle;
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
    let reg = ResourceRegistry::new();
    for i in 0..1_000u64 {
        let handle = i as TextureHandle;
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
    let reg = ResourceRegistry::new();
    for i in 0..5_000u64 {
        let handle = i as SamplerHandle;
        reg.register_sampler(handle).expect("slot available");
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
        .map(|handle| reg.register_buffer_uav(handle).expect("slot available"))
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
        reg.register_buffer_uav(handle).expect("slot available");
    }
    for handle in live..live + BufferHandle::from(ROUNDS) {
        free_buffer_slots(&reg, handle - live);
        reg.register_buffer_uav(handle).expect("slot available");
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
    let slot = reg.register_buffer_uav(handle).expect("slot available");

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
    let drain_pending = |retired: &HashMap<ContextHandle, u64>,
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
    let slot = reg.register_buffer_uav(handle).expect("slot available");

    let mut pending = vec![PendingSlotReclamation {
        slot: DeferredSlot::CbvSrvUav(slot),
        requirements: vec![(CTX_A, 3), (CTX_B, 7)],
    }];
    reg.extract_buffer_slots(handle);

    let mut retired = HashMap::from([(CTX_A, 0u64), (CTX_B, 0u64)]);

    let drain_pending = |retired: &HashMap<ContextHandle, u64>,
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

#[test]
fn sampler_registration_stops_at_heap_capacity() {
    let reg = ResourceRegistry::new();
    for handle in 0..u64::from(MAX_BINDLESS_SAMPLERS) {
        reg.register_sampler(handle).expect("within capacity");
    }
    let error = reg
        .register_sampler(u64::from(MAX_BINDLESS_SAMPLERS))
        .expect_err("sampler heap end must not be handed out");
    assert!(
        error
            .to_string()
            .contains("sampler descriptor heap exhausted")
    );
    reg.unregister_sampler(0);
    assert_eq!(
        reg.register_sampler(u64::from(MAX_BINDLESS_SAMPLERS))
            .expect("freed slot recycles"),
        0
    );
}
