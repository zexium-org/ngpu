use super::*;

#[test]
fn argument_buffer_layout_matches_category_capacity() {
    assert_eq!(MAX_RESOURCES_PER_CATEGORY, 16_384);
    assert_eq!(
        ARGUMENT_BUFFER_SIZE,
        6 * u64::from(MAX_RESOURCES_PER_CATEGORY) * std::mem::size_of::<u64>() as u64
    );
}

#[test]
fn storage_registry_can_cross_previous_capacity() {
    let reg = ResourceRegistry::new();
    for index in 0..=8192_u32 {
        assert_eq!(reg.register_storage_buffer(u64::from(index)), index);
    }
}

/// Regression: leaked slots bled into other categories after ~540 frames.
#[test]
fn storage_buffer_slots_are_reused_after_unregister() {
    let reg = ResourceRegistry::new();
    let mut all_indices = Vec::new();

    for handle in 0..(u64::from(MAX_RESOURCES_PER_CATEGORY) * 4) {
        let idx = reg.register_storage_buffer(handle);
        all_indices.push(idx);
        reg.unregister_buffer(handle, None, false);
    }

    assert!(
        all_indices.iter().all(|&i| i < MAX_RESOURCES_PER_CATEGORY),
        "storage buffer slots escaped the 0..{} window: {:?}",
        MAX_RESOURCES_PER_CATEGORY,
        all_indices
            .iter()
            .filter(|&&i| i >= MAX_RESOURCES_PER_CATEGORY)
            .collect::<Vec<_>>()
    );
}

#[test]
fn uniform_buffer_slots_are_reused_after_unregister() {
    let reg = ResourceRegistry::new();
    let mut all_indices = Vec::new();
    for handle in 0..(u64::from(MAX_RESOURCES_PER_CATEGORY) * 4) {
        let idx = reg.register_uniform_buffer(handle);
        all_indices.push(idx);
        reg.unregister_buffer(handle, None, false);
    }
    assert!(
        all_indices.iter().all(|&i| i < MAX_RESOURCES_PER_CATEGORY),
        "uniform buffer slots escaped the 0..{} window: {:?}",
        MAX_RESOURCES_PER_CATEGORY,
        all_indices
            .iter()
            .filter(|&&i| i >= MAX_RESOURCES_PER_CATEGORY)
            .collect::<Vec<_>>()
    );
}

/// Freed Broadcast slot must return to the uniform list, not storage.
#[test]
fn unregister_routes_slot_to_correct_category() {
    let reg = ResourceRegistry::new();
    let h_uni: BufferHandle = 10;
    let h_sto: BufferHandle = 20;

    let _ = reg.register_uniform_buffer(h_uni);
    let _ = reg.register_storage_buffer(h_sto);
    reg.unregister_buffer(h_uni, None, false);
    reg.unregister_buffer(h_sto, None, false);

    assert_eq!(
        reg.free_uniform_buffer_count(),
        1,
        "uniform free list should have reclaimed the uniform slot"
    );
    assert_eq!(
        reg.free_storage_buffer_count(),
        1,
        "storage free list should have reclaimed the storage slot"
    );
}

/// LIFO reuse: deterministic, keeps hot slots warm.
#[test]
fn freed_storage_buffer_slot_is_reused_lifo() {
    let reg = ResourceRegistry::new();
    let h0: BufferHandle = 1;
    let h1: BufferHandle = 2;

    let i0 = reg.register_storage_buffer(h0);
    let i1 = reg.register_storage_buffer(h1);
    assert_eq!(i0, 0);
    assert_eq!(i1, 1);

    reg.unregister_buffer(h0, None, false);
    reg.unregister_buffer(h1, None, false);

    let h2: BufferHandle = 3;
    let i2 = reg.register_storage_buffer(h2);
    assert_eq!(i2, 1, "expected LIFO reuse of freed slot");
}

/// Deferred slots must not be reused before drain promotes them.
#[test]
fn deferred_buffer_slot_is_not_reused_until_drain() {
    let reg = ResourceRegistry::new();
    let h0: BufferHandle = 1;

    let i0 = reg.register_storage_buffer(h0);
    assert_eq!(i0, 0);

    reg.unregister_buffer(h0, Some(1), false);
    assert_eq!(
        reg.pending_buffer_slot_count(),
        1,
        "expected slot to land in pending"
    );

    let h1: BufferHandle = 2;
    let i1 = reg.register_storage_buffer(h1);
    assert_eq!(
        i1, 1,
        "register_storage_buffer must not recycle a still-pending slot"
    );

    reg.drain_pending_slots();
    assert_eq!(reg.pending_buffer_slot_count(), 0);

    reg.unregister_buffer(h1, None, false);
    let h2: BufferHandle = 3;
    let i2 = reg.register_storage_buffer(h2);
    assert_eq!(i2, 1, "LIFO pick from free list after drain");
}

/// Drain routes pending slots to the correct category.
#[test]
fn drain_pending_routes_to_correct_category() {
    let reg = ResourceRegistry::new();
    let h_sto: BufferHandle = 10;
    let h_uni: BufferHandle = 20;
    let _ = reg.register_storage_buffer(h_sto);
    let _ = reg.register_uniform_buffer(h_uni);

    reg.unregister_buffer(h_sto, Some(1), false);
    reg.unregister_buffer(h_uni, Some(1), false);
    reg.drain_pending_slots();

    assert_eq!(reg.free_storage_buffer_count(), 1);
    assert_eq!(reg.free_uniform_buffer_count(), 1);
    assert_eq!(reg.pending_buffer_slot_count(), 0);
}

/// Texture slots defer like buffers, else in-flight reads alias.
#[test]
fn deferred_texture_slot_is_not_reused_until_drain() {
    let reg = ResourceRegistry::new();
    let h0: TextureHandle = 100;
    let i0 = reg.register_texture(h0);
    reg.release_texture_slot(i0, Some(1), false);

    let h1: TextureHandle = 101;
    let i1 = reg.register_texture(h1);
    assert_ne!(
        i1, i0,
        "texture slot must not be recycled while still pending"
    );

    reg.drain_pending_slots();
    reg.release_texture_slot(i1, None, false);
    let h2: TextureHandle = 102;
    let i2 = reg.register_texture(h2);
    assert!(
        i2 == i0 || i2 == i1,
        "expected texture slot reuse after drain, got {i2}"
    );
}

#[test]
fn lifo_slot_reuse_after_last_use_retires() {
    let mut dr = DescriptorRegistry::new(Arc::default());
    let h0: BufferHandle = 3;
    let i0 = dr.resource_registry.register_storage_buffer(h0);
    let key = MetalSlotKey::StorageBuffer(i0);
    let ctx = 1u64;

    dr.record_slot_usage(ctx, 1, [key]);
    dr.unregister_buffer(h0);
    let mut completed = HashMap::new();
    completed.insert(ctx, 1);
    dr.drain_ready_slot_reclamations(&completed);

    let h1: BufferHandle = 4;
    let i1 = dr.resource_registry.register_storage_buffer(h1);
    assert_eq!(i1, i0, "LIFO reuse after drain");
}

#[test]
fn slot_last_seen_gates_reclaim_until_context_retires() {
    let mut dr = DescriptorRegistry::new(Arc::default());
    let h0: BufferHandle = 5;
    let i0 = dr.resource_registry.register_storage_buffer(h0);
    let key = MetalSlotKey::StorageBuffer(i0);
    let ctx_a = 10u64;
    let ctx_b = 11u64;

    dr.record_slot_usage(ctx_a, 5, [key]);
    dr.record_slot_usage(ctx_b, 7, [key]);
    dr.unregister_buffer(h0);

    let mut completed = HashMap::new();
    completed.insert(ctx_a, 5);
    completed.insert(ctx_b, 6);
    dr.drain_ready_slot_reclamations(&completed);
    assert_eq!(dr.resource_registry.free_storage_buffer_count(), 0);

    completed.insert(ctx_b, 7);
    dr.drain_ready_slot_reclamations(&completed);
    assert_eq!(dr.resource_registry.free_storage_buffer_count(), 1);
    assert_eq!(
        dr.resource_registry.register_storage_buffer(6),
        i0,
        "reclaimed slot must be reusable"
    );
}
