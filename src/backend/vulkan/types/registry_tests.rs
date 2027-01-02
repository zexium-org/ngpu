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
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    for i in 0..50_000u64 {
        let handle = BufferHandle::from_raw(i + 1);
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
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    for i in 0..50_000u64 {
        let handle = BufferHandle::from_raw(i + 1);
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
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    for i in 0..50_000u64 {
        let handle = TextureHandle::from_raw(i + 1);
        reg.register_sampled_texture(handle).expect("slot");
        free_texture_slots(&reg, handle);
    }
    assert_eq!(reg.sampled_texture.next_fresh(), 1);
    assert_eq!(reg.sampled_texture.free_count(), 1);
}

/// Storage-image indices recycle.
#[test]
fn storage_image_slots_recycled_under_churn() {
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    for i in 0..50_000u64 {
        let handle = TextureHandle::from_raw(i + 1);
        reg.register_storage_texture(handle).expect("slot");
        free_texture_slots(&reg, handle);
    }
    assert_eq!(reg.storage_image.next_fresh(), 1);
    assert_eq!(reg.storage_image.free_count(), 1);
}

/// Dual-access textures hold UAV and SRV slots; extraction returns both.
#[test]
fn dual_access_texture_extracts_both_slots() {
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    let handle = TextureHandle::from_raw(1);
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
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    for i in 0..50_000u64 {
        let handle = TextureHandle::from_raw(i + 1);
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
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    let handle = TextureHandle::from_raw(1);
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
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    for i in 0..5_000u64 {
        let handle = SamplerHandle::from_raw(i + 1);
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
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());
    let mut indices: Vec<u32> = (0..N)
        .map(|i| {
            reg.register_buffer(BufferHandle::from_raw(i + 1), true)
                .expect("slot")
        })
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
    let reg = ResourceRegistry::new(crate::runtime::DEFAULT_BINDLESS_CAPACITY.get());

    for i in 0..LIVE {
        reg.register_buffer(BufferHandle::from_raw(i + 1), true)
            .expect("slot");
    }
    for i in LIVE..LIVE + ROUNDS {
        free_buffer_slots(&reg, BufferHandle::from_raw(i - LIVE + 1));
        reg.register_buffer(BufferHandle::from_raw(i + 1), true)
            .expect("slot");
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
    const CTX_A: ContextHandle = ContextHandle::from_raw(10);
    use crate::backend::ContextHandle;
    let reg = std::sync::Arc::new(ResourceRegistry::new(
        crate::runtime::DEFAULT_BINDLESS_CAPACITY.get(),
    ));
    let mut descriptors = DescriptorRegistry::new(std::sync::Arc::clone(&reg));
    let handle = BufferHandle::from_raw(1);
    reg.register_buffer(handle, true).expect("slot");

    descriptors.reclaim_buffer_slots(handle, &[(CTX_A, SEQ)]);
    assert_eq!(reg.storage_buffer.free_count(), 0);

    descriptors.drain_ready_slot_reclamations(&HashMap::from([(CTX_A, SEQ - 1)]));
    assert_eq!(reg.storage_buffer.free_count(), 0, "still in flight");

    descriptors.drain_ready_slot_reclamations(&HashMap::from([(CTX_A, SEQ)]));
    assert_eq!(reg.storage_buffer.free_count(), 1, "freed after retire");
}

#[test]
fn slot_waits_for_all_referencing_contexts() {
    const CTX_B: ContextHandle = ContextHandle::from_raw(2);
    const CTX_A: ContextHandle = ContextHandle::from_raw(1);
    use crate::backend::ContextHandle;
    let reg = std::sync::Arc::new(ResourceRegistry::new(
        crate::runtime::DEFAULT_BINDLESS_CAPACITY.get(),
    ));
    let mut descriptors = DescriptorRegistry::new(std::sync::Arc::clone(&reg));
    let handle = BufferHandle::from_raw(2);
    reg.register_buffer(handle, true).expect("slot");

    descriptors.reclaim_buffer_slots(handle, &[(CTX_A, 3), (CTX_B, 7)]);

    descriptors.drain_ready_slot_reclamations(&HashMap::from([(CTX_A, 0), (CTX_B, 0)]));
    assert_eq!(reg.storage_buffer.free_count(), 0);

    descriptors.drain_ready_slot_reclamations(&HashMap::from([(CTX_A, 3), (CTX_B, 0)]));
    assert_eq!(reg.storage_buffer.free_count(), 0, "CTX_B still in flight");

    descriptors.drain_ready_slot_reclamations(&HashMap::from([(CTX_A, 3), (CTX_B, 7)]));
    assert_eq!(reg.storage_buffer.free_count(), 1);
}

/// A context absent from the snapshot was destroyed: its requirement
/// counts as retired, so the slot frees on the next drain.
#[test]
fn slot_frees_when_referencing_context_destroyed() {
    use crate::backend::ContextHandle;
    const CTX_A: ContextHandle = ContextHandle::from_raw(10);
    let reg = std::sync::Arc::new(ResourceRegistry::new(
        crate::runtime::DEFAULT_BINDLESS_CAPACITY.get(),
    ));
    let mut descriptors = DescriptorRegistry::new(std::sync::Arc::clone(&reg));
    let handle = BufferHandle::from_raw(3);
    reg.register_buffer(handle, true).expect("slot");

    descriptors.reclaim_buffer_slots(handle, &[(CTX_A, 5)]);
    descriptors.drain_ready_slot_reclamations(&HashMap::new());
    assert_eq!(reg.storage_buffer.free_count(), 1);
}

/// Exhaustion errors instead of panicking, and frees make room again.
#[test]
fn slot_exhaustion_is_an_error() {
    const CAPACITY: u32 = 64;
    let reg = ResourceRegistry::new(CAPACITY);
    for i in 0..u64::from(CAPACITY) {
        reg.register_sampler(SamplerHandle::from_raw(i + 1))
            .expect("slot");
    }
    let error = reg
        .register_sampler(SamplerHandle::from_raw(u64::from(CAPACITY) + 1))
        .expect_err("exhausted");
    let marker = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<crate::error::SlotExhaustion>())
        .expect("typed exhaustion marker");
    assert_eq!(marker.category, crate::error::SlotCategory::Sampler);
    assert_eq!(marker.needed, 1);
    reg.unregister_sampler(SamplerHandle::from_raw(1));
    reg.register_sampler(SamplerHandle::from_raw(u64::from(CAPACITY) + 1))
        .expect("slot after free");
}
