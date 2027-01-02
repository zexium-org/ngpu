use super::*;

const TEST_CAPACITY: u32 = 1024;

#[test]
fn argument_buffer_layout_matches_category_capacity() {
    for capacity in [3_u32, 1024, crate::runtime::DEFAULT_BINDLESS_CAPACITY.get()] {
        assert_eq!(
            argument_buffer_size(capacity),
            6 * u64::from(capacity) * std::mem::size_of::<u64>() as u64
        );
        let reg = ResourceRegistry::new(capacity);
        assert_eq!(reg.capacity(), capacity);
        assert_eq!(reg.uniform_global_index(0), capacity);
        assert_eq!(reg.accel_global_index(capacity - 1), 6 * capacity - 1);
    }
    assert_eq!(
        resolve_bindless_capacity(None).unwrap(),
        crate::runtime::DEFAULT_BINDLESS_CAPACITY.get()
    );
    assert!(resolve_bindless_capacity(std::num::NonZeroU32::new(2)).is_err());
}

#[test]
fn storage_registry_can_cross_previous_capacity() {
    let reg = ResourceRegistry::new(16_384);
    for index in 0..=8192_u32 {
        assert_eq!(
            reg.register_storage_buffer(BufferHandle::from_raw(u64::from(index) + 1))
                .expect("slot available"),
            index
        );
    }
}

/// Regression: leaked slots bled into other categories after ~540 frames.
#[test]
fn storage_buffer_slots_are_reused_after_unregister() {
    let reg = ResourceRegistry::new(TEST_CAPACITY);
    let mut all_indices = Vec::new();

    for handle in 0..(u64::from(TEST_CAPACITY) * 4) {
        let handle = BufferHandle::from_raw(handle + 1);
        let idx = reg.register_storage_buffer(handle).expect("slot available");
        all_indices.push(idx);
        reg.unregister_buffer(handle, None, false);
    }

    assert!(
        all_indices.iter().all(|&i| i < TEST_CAPACITY),
        "storage buffer slots escaped the 0..{} window: {:?}",
        TEST_CAPACITY,
        all_indices
            .iter()
            .filter(|&&i| i >= TEST_CAPACITY)
            .collect::<Vec<_>>()
    );
}

#[test]
fn uniform_buffer_slots_are_reused_after_unregister() {
    let reg = ResourceRegistry::new(TEST_CAPACITY);
    let mut all_indices = Vec::new();
    for handle in 0..(u64::from(TEST_CAPACITY) * 4) {
        let handle = BufferHandle::from_raw(handle + 1);
        let idx = reg.register_uniform_buffer(handle).expect("slot available");
        all_indices.push(idx);
        reg.unregister_buffer(handle, None, false);
    }
    assert!(
        all_indices.iter().all(|&i| i < TEST_CAPACITY),
        "uniform buffer slots escaped the 0..{} window: {:?}",
        TEST_CAPACITY,
        all_indices
            .iter()
            .filter(|&&i| i >= TEST_CAPACITY)
            .collect::<Vec<_>>()
    );
}

/// Freed Broadcast slot must return to the uniform list, not storage.
#[test]
fn unregister_routes_slot_to_correct_category() {
    let reg = ResourceRegistry::new(TEST_CAPACITY);
    let h_uni = BufferHandle::from_raw(10);
    let h_sto = BufferHandle::from_raw(20);

    let _ = reg.register_uniform_buffer(h_uni).expect("slot available");
    let _ = reg.register_storage_buffer(h_sto).expect("slot available");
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
    let reg = ResourceRegistry::new(TEST_CAPACITY);
    let h0 = BufferHandle::from_raw(1);
    let h1 = BufferHandle::from_raw(2);

    let i0 = reg.register_storage_buffer(h0).expect("slot available");
    let i1 = reg.register_storage_buffer(h1).expect("slot available");
    assert_eq!(i0, 0);
    assert_eq!(i1, 1);

    reg.unregister_buffer(h0, None, false);
    reg.unregister_buffer(h1, None, false);

    let h2 = BufferHandle::from_raw(3);
    let i2 = reg.register_storage_buffer(h2).expect("slot available");
    assert_eq!(i2, 1, "expected LIFO reuse of freed slot");
}

/// Deferred slots must not be reused before drain promotes them.
#[test]
fn deferred_buffer_slot_is_not_reused_until_drain() {
    let reg = ResourceRegistry::new(TEST_CAPACITY);
    let h0 = BufferHandle::from_raw(1);

    let i0 = reg.register_storage_buffer(h0).expect("slot available");
    assert_eq!(i0, 0);

    reg.unregister_buffer(h0, Some(1), false);
    assert_eq!(
        reg.pending_buffer_slot_count(),
        1,
        "expected slot to land in pending"
    );

    let h1 = BufferHandle::from_raw(2);
    let i1 = reg.register_storage_buffer(h1).expect("slot available");
    assert_eq!(
        i1, 1,
        "register_storage_buffer must not recycle a still-pending slot"
    );

    reg.drain_pending_slots();
    assert_eq!(reg.pending_buffer_slot_count(), 0);

    reg.unregister_buffer(h1, None, false);
    let h2 = BufferHandle::from_raw(3);
    let i2 = reg.register_storage_buffer(h2).expect("slot available");
    assert_eq!(i2, 1, "LIFO pick from free list after drain");
}

/// Drain routes pending slots to the correct category.
#[test]
fn drain_pending_routes_to_correct_category() {
    let reg = ResourceRegistry::new(TEST_CAPACITY);
    let h_sto = BufferHandle::from_raw(10);
    let h_uni = BufferHandle::from_raw(20);
    let _ = reg.register_storage_buffer(h_sto).expect("slot available");
    let _ = reg.register_uniform_buffer(h_uni).expect("slot available");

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
    let reg = ResourceRegistry::new(TEST_CAPACITY);
    let h0 = TextureHandle::from_raw(100);
    let i0 = reg.register_texture(h0).expect("slot available");
    reg.release_texture_slot(i0, Some(1), false);

    let h1 = TextureHandle::from_raw(101);
    let i1 = reg.register_texture(h1).expect("slot available");
    assert_ne!(
        i1, i0,
        "texture slot must not be recycled while still pending"
    );

    reg.drain_pending_slots();
    reg.release_texture_slot(i1, None, false);
    let h2 = TextureHandle::from_raw(102);
    let i2 = reg.register_texture(h2).expect("slot available");
    assert!(
        i2 == i0 || i2 == i1,
        "expected texture slot reuse after drain, got {i2}"
    );
}

#[test]
fn lifo_slot_reuse_after_last_use_retires() {
    let mut dr = DescriptorRegistry::new(Arc::new(ResourceRegistry::new(TEST_CAPACITY)));
    let h0 = BufferHandle::from_raw(3);
    let i0 = dr
        .resource_registry
        .register_storage_buffer(h0)
        .expect("slot available");
    let key = MetalSlotKey::StorageBuffer(i0);
    let ctx = ContextHandle::from_raw(1);

    dr.record_slot_usage(ctx, 1, [key]);
    dr.unregister_buffer(h0);
    let mut completed = HashMap::new();
    completed.insert(ctx, 1);
    dr.drain_ready_slot_reclamations(&completed);

    let h1 = BufferHandle::from_raw(4);
    let i1 = dr
        .resource_registry
        .register_storage_buffer(h1)
        .expect("slot available");
    assert_eq!(i1, i0, "LIFO reuse after drain");
}

#[test]
fn slot_last_seen_gates_reclaim_until_context_retires() {
    let mut dr = DescriptorRegistry::new(Arc::new(ResourceRegistry::new(TEST_CAPACITY)));
    let h0 = BufferHandle::from_raw(5);
    let i0 = dr
        .resource_registry
        .register_storage_buffer(h0)
        .expect("slot available");
    let key = MetalSlotKey::StorageBuffer(i0);
    let ctx_a = ContextHandle::from_raw(10);
    let ctx_b = ContextHandle::from_raw(11);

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
        dr.resource_registry
            .register_storage_buffer(BufferHandle::from_raw(6))
            .expect("slot available"),
        i0,
        "reclaimed slot must be reusable"
    );
}

/// Sampler slots recycle only after every fallback context retires, even
/// when no usage was recorded for the bind.
#[test]
fn sampler_slot_reclaim_gates_on_fallback_contexts() {
    let mut dr = DescriptorRegistry::new(Arc::new(ResourceRegistry::new(TEST_CAPACITY)));
    let handle = SamplerHandle::from_raw(7);
    let index = dr
        .resource_registry
        .register_sampler(handle)
        .expect("slot available");
    let ctx = ContextHandle::from_raw(10);
    dr.reclaim_sampler_slots(handle, &[(ctx, 7)]);

    let mut completed = HashMap::new();
    completed.insert(ctx, 6);
    dr.drain_ready_slot_reclamations(&completed);
    assert_eq!(
        dr.resource_registry
            .available_slots(crate::types::ResourceCategory::Sampler),
        TEST_CAPACITY - 1,
        "sampler slot must stay occupied until the fallback context retires"
    );

    completed.insert(ctx, 7);
    dr.drain_ready_slot_reclamations(&completed);
    assert_eq!(
        dr.resource_registry
            .register_sampler(SamplerHandle::from_raw(8))
            .expect("slot available"),
        index,
        "reclaimed sampler slot must be reusable"
    );
}

/// Exhaustion is an error, not a panic, and yields no out-of-category slot.
#[test]
fn sampler_slot_exhaustion_is_an_error() {
    let reg = ResourceRegistry::new(TEST_CAPACITY);
    for handle in 0..u64::from(TEST_CAPACITY) {
        reg.register_sampler(SamplerHandle::from_raw(handle + 1))
            .expect("slot available");
    }
    let error = reg
        .register_sampler(SamplerHandle::from_raw(u64::from(TEST_CAPACITY) + 1))
        .expect_err("exhausted category must error");
    let marker = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<crate::error::SlotExhaustion>())
        .expect("typed exhaustion marker");
    assert_eq!(marker.category, crate::error::SlotCategory::Sampler);
    assert_eq!(marker.needed, 1);
}

/// Mid-creation cleanup: extracted texture slots return to their categories.
#[test]
fn extracted_texture_slots_are_reusable() {
    let reg = ResourceRegistry::new(TEST_CAPACITY);
    let handle = TextureHandle::from_raw(100);
    let storage = reg.register_storage_image(handle).expect("slot available");
    let sampled = reg.register_texture(handle).expect("slot available");
    for key in reg.extract_texture_slots(handle) {
        reg.free_slot(key);
    }
    assert_eq!(
        reg.register_storage_image(TextureHandle::from_raw(101))
            .expect("slot available"),
        storage
    );
    assert_eq!(
        reg.register_texture(TextureHandle::from_raw(101))
            .expect("slot available"),
        sampled
    );
}

/// Residency declaration resolves bound slots to owners; extraction
/// clears the reverse mapping so a reused slot names the new owner.
#[test]
fn resolve_slots_tracks_owner_until_extract() {
    let reg = ResourceRegistry::new(TEST_CAPACITY);
    let buffer = reg
        .register_storage_buffer(BufferHandle::from_raw(7))
        .expect("slot available");
    let texture = reg
        .register_texture(TextureHandle::from_raw(9))
        .expect("slot available");
    let keys = [
        MetalSlotKey::StorageBuffer(buffer),
        MetalSlotKey::Texture(texture),
        MetalSlotKey::Sampler(0),
    ];
    assert_eq!(
        reg.resolve_slots(&keys),
        [
            Some(BarrierResource::Buffer(BufferHandle::from_raw(7))),
            Some(BarrierResource::Texture(TextureHandle::from_raw(9))),
            None,
        ]
    );
    for key in reg.extract_buffer_slots(BufferHandle::from_raw(7)) {
        reg.free_slot(key);
    }
    assert_eq!(reg.resolve_slots(&keys[..1]), [None]);
    let reused = reg
        .register_storage_buffer(BufferHandle::from_raw(8))
        .expect("slot available");
    assert_eq!(reused, buffer);
    assert_eq!(
        reg.resolve_slots(&keys[..1]),
        [Some(BarrierResource::Buffer(BufferHandle::from_raw(8)))]
    );
}

#[test]
fn wait_until_sliced_signaled_returns_immediately() {
    let waiter = TimelineWaiter::new_with_signals(Arc::new(crate::signal::SignalQueue::new()));
    waiter.signal(7);
    super::deletion::wait_until_sliced_with(
        &waiter,
        7,
        std::time::Duration::from_millis(1),
        || Ok(()),
    )
    .expect("already signaled");
    // A latched producer error surfaces even on completion: an
    // errored command buffer signals its waiter too.
    let error = super::deletion::wait_until_sliced_with(
        &waiter,
        7,
        std::time::Duration::from_millis(1),
        || anyhow::bail!("latched command buffer error"),
    )
    .expect_err("latched error must surface");
    assert!(error.to_string().contains("latched"));
}

#[test]
fn wait_until_sliced_lost_latch_errors_instead_of_hanging() {
    let waiter = TimelineWaiter::new_with_signals(Arc::new(crate::signal::SignalQueue::new()));
    // Never signaled; the first slice re-check must abort the wait.
    let error = super::deletion::wait_until_sliced_with(
        &waiter,
        7,
        std::time::Duration::from_millis(1),
        || anyhow::bail!("Metal device is lost"),
    )
    .expect_err("lost latch must abort the wait");
    assert!(error.to_string().contains("lost"));
}

#[test]
fn wait_until_sliced_repeats_slices_until_signaled() {
    let waiter = TimelineWaiter::new_with_signals(Arc::new(crate::signal::SignalQueue::new()));
    let signaler = waiter.clone();
    let handle = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(30));
        signaler.signal(3);
    });
    let mut checks = 0u32;
    super::deletion::wait_until_sliced_with(
        &waiter,
        3,
        std::time::Duration::from_millis(5),
        || {
            checks += 1;
            Ok(())
        },
    )
    .expect("signaled after several slices");
    handle.join().expect("signaler thread");
    assert!(checks > 1, "expected slice re-checks, got {checks}");
}
