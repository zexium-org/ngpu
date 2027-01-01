use super::registry::*;
use crate::backend::{BufferHandle, SamplerHandle, TextureHandle};
use std::collections::HashMap;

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
        reg.register_buffer(handle, true).expect("slot");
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
        reg.register_buffer(handle, false).expect("slot");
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
        reg.register_sampled_texture(handle).expect("slot");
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
        reg.register_storage_texture(handle).expect("slot");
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
    let storage = reg.register_storage_texture(handle).expect("slot");
    let sampled = reg.register_sampled_texture(handle).expect("slot");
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
        reg.register_storage_texture(handle).expect("slot");
        reg.register_sampled_texture(handle).expect("slot");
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
        .map(|_| reg.register_storage_texture(handle).expect("slot"))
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
        reg.register_sampler(handle).expect("slot");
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
        .map(|i| reg.register_buffer(i as BufferHandle, true).expect("slot"))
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
        reg.register_buffer(i as BufferHandle, true).expect("slot");
    }
    for i in LIVE..LIVE + ROUNDS {
        free_buffer_slots(&reg, (i - LIVE) as BufferHandle);
        reg.register_buffer(i as BufferHandle, true).expect("slot");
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
    let slot = reg.register_buffer(handle, true).expect("slot");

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
    let slot = reg.register_buffer(handle, true).expect("slot");

    let mut pending = vec![PendingSlotReclamation {
        slot: SlotKey::StorageBuffer(slot),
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

/// Exhaustion errors instead of panicking, and frees make room again.
#[test]
fn slot_exhaustion_is_an_error() {
    let reg = ResourceRegistry::new();
    for i in 0..u64::from(MAX_BINDLESS_RESOURCES) {
        reg.register_sampler(i as SamplerHandle).expect("slot");
    }
    let error = reg
        .register_sampler(u64::from(MAX_BINDLESS_RESOURCES) as SamplerHandle)
        .expect_err("exhausted");
    assert!(
        format!("{error:#}").contains("bindless slots exhausted"),
        "{error:#}"
    );
    reg.unregister_sampler(0 as SamplerHandle);
    reg.register_sampler(u64::from(MAX_BINDLESS_RESOURCES) as SamplerHandle)
        .expect("slot after free");
}
