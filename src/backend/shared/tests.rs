#[test]
fn slot_allocator_concurrent_alloc_free_yields_unique_live_slots() {
    use super::SlotAllocator;
    const THREADS: usize = 8;
    const ROUNDS: usize = 2_000;
    let allocator = SlotAllocator::with_capacity(0, 16_384);
    let held: Vec<Vec<u32>> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..THREADS)
            .map(|_| {
                scope.spawn(|| {
                    let mut kept = Vec::new();
                    for round in 0..ROUNDS {
                        let slot = allocator.try_alloc().expect("slot");
                        if round % 2 == 0 {
                            allocator.free(slot);
                        } else {
                            kept.push(slot);
                        }
                    }
                    kept
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().expect("worker panicked"))
            .collect()
    });
    let mut live: Vec<u32> = held.into_iter().flatten().collect();
    let live_len = live.len();
    live.sort_unstable();
    live.dedup();
    assert_eq!(live.len(), live_len, "duplicate live slot");
    assert_eq!(allocator.live_count() as usize, live_len);
}

#[test]
fn slot_allocator_never_allocates_at_or_beyond_capacity() {
    use super::SlotAllocator;
    let allocator = SlotAllocator::with_capacity(2, 4);
    assert_eq!(allocator.try_alloc(), Some(2));
    assert_eq!(allocator.try_alloc(), Some(3));
    assert_eq!(
        allocator.try_alloc(),
        None,
        "heap end must not be handed out"
    );
    allocator.free(3);
    assert_eq!(allocator.try_alloc(), Some(3), "freed slot recycles");
    assert_eq!(allocator.try_alloc(), None);
    assert_eq!(allocator.live_count(), 4, "reserved slots count as live");
}

use super::*;

#[test]
fn user_word_count_over_limit_is_validation_error() {
    assert!(check_user_word_count(MAX_USER_SLOTS, "set_bindings").is_ok());
    let error = check_user_word_count(MAX_USER_SLOTS + 1, "set_bindings")
        .expect_err("overflow must be rejected");
    assert!(
        matches!(&error, crate::error::NgpuError::Validation(message)
            if message.contains("set_bindings uses 9 user words")),
        "unexpected error: {error}"
    );
}

#[test]
fn compact_push_layout_keeps_user_and_routing_words_disjoint() {
    assert_eq!(std::mem::size_of::<PushLayout>(), 44);
    assert_eq!(TOTAL_PUSH_BYTES, 44);
    assert_eq!(DISPATCH_BATCH_STRIDE, 56);

    let mut layout = PushLayout::default();
    let mut words = vec![0u32; MAX_USER_SLOTS];
    words[..2].copy_from_slice(&[11, 12]);
    words.extend([21, 22]);
    fill_frame_table_dispatch(&mut layout, 7, &words);
    set_frame_table_slots(&mut layout, 9);
    assert_eq!(&layout.user[..2], &[11, 12]);
    assert_eq!(layout.routing, [7, 0, 9], "_rs1 selector word stays unused");

    let mut batch = vec![0u8; DISPATCH_BATCH_STRIDE * 2];
    for entry in 0..2 {
        let base = entry * DISPATCH_BATCH_STRIDE;
        batch[base..base + TOTAL_PUSH_BYTES].copy_from_slice(bytemuck::bytes_of(&layout));
    }
    patch_dispatch_batch_frame_table_slots(&mut batch, 2, 32);
    for entry in 0..2 {
        let base = entry * DISPATCH_BATCH_STRIDE;
        let patched: &PushLayout = bytemuck::from_bytes(&batch[base..base + TOTAL_PUSH_BYTES]);
        assert_eq!(patched.routing[FRAME_TABLE_SELECTOR_SLOT_WORD], 0);
        assert_eq!(patched.routing[FRAME_TABLE_TABLE_SLOT_WORD], 32);
    }
}

/// Heap allocation is stable across moves, so `mapped_ptr()` survives pushes into a `Vec`.
struct MockChunk {
    backing: Vec<u8>,
    /// Into `backing`, never resized or mutably reborrowed; moving the chunk does not move it.
    ptr: *mut u8,
    offset: u64,
}

impl MockChunk {
    fn new(capacity: u64) -> Self {
        let mut backing = vec![0u8; usize::try_from(capacity).unwrap()];
        Self {
            ptr: backing.as_mut_ptr(),
            backing,
            offset: 0,
        }
    }
}

impl BeltChunk for MockChunk {
    fn capacity(&self) -> u64 {
        self.backing.len() as u64
    }
    fn offset(&self) -> u64 {
        self.offset
    }
    fn offset_mut(&mut self) -> &mut u64 {
        &mut self.offset
    }
    fn mapped_ptr(&self) -> *mut u8 {
        self.ptr
    }
}

fn new_core(copy_align: u64) -> StagingBeltCore<MockChunk> {
    StagingBeltCore::new(
        std::num::NonZeroU64::new(copy_align).expect("non-zero"),
        u64::MAX,
    )
}

#[test]
fn staging_belt_finish_isolates_in_flight_chunk() {
    let mut core = new_core(256);

    let payload_a = b"hello";
    let (idx_a, start_a) = core.write(payload_a, |sz| Ok(MockChunk::new(sz))).unwrap();
    assert_eq!(core.active.len(), 1, "one active chunk after first write");
    assert_eq!(core.in_flight.len(), 0);
    assert_eq!(
        &core.active[idx_a].backing[usize::try_from(start_a).unwrap()..][..payload_a.len()],
        payload_a
    );

    core.finish(42);
    assert_eq!(core.active.len(), 0, "active drained by finish");
    assert_eq!(core.in_flight.len(), 1, "one in-flight batch");
    assert_eq!(core.in_flight[0].0, 42, "token preserved");
    assert_eq!(core.in_flight[0].1.len(), 1, "one chunk in batch");

    let payload_b = b"world";
    let (idx_b, _start_b) = core.write(payload_b, |sz| Ok(MockChunk::new(sz))).unwrap();
    assert_eq!(core.active.len(), 1, "new active chunk opened");
    assert_eq!(core.in_flight.len(), 1, "in-flight batch is untouched");
    assert_eq!(
        idx_b, 0,
        "second write is in a fresh active chunk at index 0"
    );

    let inflight_chunk = &core.in_flight[0].1[0];
    assert_eq!(
        &inflight_chunk.backing[usize::try_from(start_a).unwrap()..][..payload_a.len()],
        payload_a
    );
}

#[test]
fn staging_belt_reclaimed_chunk_is_reused() {
    let mut core = new_core(256);

    core.write(b"first", |sz| Ok(MockChunk::new(sz))).unwrap();
    core.finish(1);
    assert_eq!(core.in_flight.len(), 1);

    let (token, chunks) = core.in_flight.pop_front().unwrap();
    assert_eq!(token, 1);
    for mut ch in chunks {
        ch.reset();
        let capacity = ch.capacity();
        core.free.push(ch, capacity);
    }
    assert_eq!(core.free.len(), 1, "chunk available for reuse");

    let alloc_called = std::cell::Cell::new(false);
    core.write(b"second", |sz| {
        alloc_called.set(true);
        Ok(MockChunk::new(sz))
    })
    .unwrap();

    assert!(
        !alloc_called.get(),
        "free chunk must be reused, not a fresh allocation"
    );
    assert_eq!(core.free.len(), 0, "free list drained");
    assert_eq!(core.active.len(), 1);
}

/// Regression: two parallel submissions staging into one belt must not
/// share a chunk; finishing the first must not make the second's chunk
/// reclaimable while its command buffer still reads it.
#[test]
fn staging_belt_sessions_do_not_reclaim_each_other() {
    let mut core = new_core(256);
    let mut first = StagingBeltSession::new();
    let mut second = StagingBeltSession::new();

    core.write_session(&mut first, b"first", |sz| Ok(MockChunk::new(sz)))
        .unwrap();
    core.write_session(&mut second, b"second", |sz| Ok(MockChunk::new(sz)))
        .unwrap();
    assert_eq!(first.active.len(), 1);
    assert_eq!(second.active.len(), 1);
    assert!(
        !std::ptr::eq(&raw const first.active[0], &raw const second.active[0]),
        "sessions must own distinct chunks"
    );

    // First submission commits and completes; only its chunk recycles.
    core.finish_session(first, 1);
    assert_eq!(core.in_flight.len(), 1);
    assert_eq!(core.in_flight[0].0, 1);
    let (_, chunks) = core.in_flight.pop_front().unwrap();
    for mut ch in chunks {
        ch.reset();
        let capacity = ch.capacity();
        core.free.push(ch, capacity);
    }
    assert_eq!(core.free.len(), 1, "only the finished session recycles");
    assert_eq!(
        &second.active[0].backing[..6],
        b"second",
        "second session bytes survive first reclaim"
    );

    // Aborted session returns its chunk for reuse.
    core.release_session(second);
    assert_eq!(core.free.len(), 2);
}

#[test]
fn deferred_queue_drains_by_epoch_not_push_order() {
    let mut queue = DeferredQueue::new();
    queue.push(10u64, "late");
    queue.push(3, "early");
    queue.push(3, "early-2");
    queue.push(7, "mid");
    assert_eq!(queue.len(), 4);
    assert_eq!(queue.drain_up_to(&2), Vec::<&str>::new());
    assert_eq!(queue.drain_up_to(&3), ["early", "early-2"]);
    assert_eq!(queue.drain_up_to(&9), ["mid"]);
    assert_eq!(queue.len(), 1);
    assert_eq!(queue.flush_all(), ["late"]);
    assert_eq!(queue.len(), 0);
}

#[test]
fn requirement_queue_releases_at_remaining_zero() {
    use std::collections::HashMap;
    let mut queue = RequirementQueue::new(false);
    queue.push(vec![(1u64, 5), (2, 7)], "both");
    queue.push(vec![(1, 3)], "one");
    queue.push(vec![], "empty");
    assert_eq!(queue.len(), 3);

    // Empty requirements retire immediately; (1,3) not yet.
    let ready = queue.drain_ready(&HashMap::from([(1, 2), (2, 0)]));
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].1, "empty");

    let ready = queue.drain_ready(&HashMap::from([(1, 5), (2, 6)]));
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].1, "one");

    // Context 2 absent from the snapshot: destroyed, counts as retired.
    let ready = queue.drain_ready(&HashMap::from([(1, 5)]));
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].1, "both");
    assert_eq!(ready[0].0, [(1, 5), (2, 7)]);
    assert_eq!(queue.len(), 0);
}

#[test]
fn requirement_queue_pending_requirements_are_unfulfilled_union() {
    use std::collections::HashMap;
    let mut queue = RequirementQueue::new(true);
    queue.push(vec![(1u64, 5), (2, 7)], "both");
    queue.push(vec![(1, 9), (3, 4)], "later");
    queue.push(vec![], "empty");
    queue.push(vec![(2, 0)], "zero");
    // Context 3 absent (destroyed counts retired), context 2 done.
    let mut pending = queue.pending_requirements(&HashMap::from([(1, 6), (2, 7)]));
    pending.sort_unstable();
    assert_eq!(pending, [(1, 9)]);
    // Nothing retired: max seq per context, empty/zero excluded.
    let mut pending = queue.pending_requirements(&HashMap::from([(1, 0), (2, 0), (3, 0)]));
    pending.sort_unstable();
    assert_eq!(pending, [(1, 9), (2, 7), (3, 4)]);
    let mut union = union_requirements([vec![(1u64, 3), (2, 2)], vec![(1, 8)]]);
    union.sort_unstable();
    assert_eq!(union, [(1, 8), (2, 2)]);
}

#[test]
fn requirement_queue_empty_waits_for_no_contexts() {
    use std::collections::HashMap;
    let mut queue = RequirementQueue::new(true);
    queue.push(vec![], "orphan");
    queue.push(vec![(1u64, 1)], "gated");
    let ready = queue.drain_ready(&HashMap::from([(1, 1)]));
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].1, "gated");
    assert_eq!(
        queue.drain_ready(&HashMap::from([(1, 9)])),
        Vec::<(Vec<(u64, u64)>, &str)>::new()
    );
    let ready = queue.drain_ready(&HashMap::new());
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].1, "orphan");
}

#[test]
fn requirement_queue_repeated_drains_do_not_double_release() {
    use std::collections::HashMap;
    let mut queue = RequirementQueue::new(false);
    for seq in 0..100u64 {
        queue.push(vec![(1u64, seq), (2, seq)], seq);
    }
    // Drain in steps; each entry releases exactly once, when both
    // contexts pass its epoch.
    let mut released = Vec::new();
    for completed in (0..100u64).step_by(10) {
        for (_, value) in queue.drain_ready(&HashMap::from([(1, completed), (2, completed)])) {
            released.push(value);
        }
    }
    for (_, value) in queue.drain_ready(&HashMap::from([(1, 99), (2, 99)])) {
        released.push(value);
    }
    released.sort_unstable();
    assert_eq!(released, (0..100u64).collect::<Vec<_>>());
    assert_eq!(queue.len(), 0);
    assert_eq!(
        queue.drain_everything(),
        Vec::<(Vec<(u64, u64)>, u64)>::new()
    );
}

#[test]
fn slot_allocator_reclaim_hook_runs_only_on_exhaustion() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let allocator = std::sync::Arc::new(SlotAllocator::with_capacity(0, 2));
    let calls = std::sync::Arc::new(AtomicUsize::new(0));
    let hook_allocator = std::sync::Arc::clone(&allocator);
    let hook_calls = std::sync::Arc::clone(&calls);
    allocator.set_reclaim_hook(std::sync::Arc::new(move || {
        hook_calls.fetch_add(1, Ordering::Relaxed);
        hook_allocator.free(1);
    }));
    assert_eq!(allocator.try_alloc(), Some(0));
    assert_eq!(allocator.try_alloc(), Some(1));
    assert_eq!(calls.load(Ordering::Relaxed), 0, "no speculative drain");
    // Exhausted: hook frees slot 1, retry succeeds.
    assert_eq!(allocator.try_alloc(), Some(1));
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    // Hook frees 1 again each time; still exactly one call per failure.
    assert_eq!(allocator.try_alloc(), Some(1));
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

#[test]
fn deferred_queues_track_pending_bytes_and_oldest_epoch() {
    use std::collections::HashMap;
    let mut queue = DeferredQueue::new();
    queue.push_sized(10u64, "late", 100);
    queue.push_sized(3, "early", 40);
    queue.push(7, "unsized");
    assert_eq!(queue.pending_bytes(), 140);
    assert_eq!(queue.oldest_epoch(), Some(&3));
    assert_eq!(queue.drain_up_to(&3), ["early"]);
    assert_eq!(queue.pending_bytes(), 100);
    assert_eq!(queue.oldest_epoch(), Some(&7));
    assert_eq!(queue.flush_all().len(), 2);
    assert_eq!(queue.pending_bytes(), 0);
    assert_eq!(queue.oldest_epoch(), None);

    let mut queue = RequirementQueue::new(false);
    queue.push_sized(vec![(1u64, 5)], "gated", 64);
    queue.push_sized(vec![], "empty", 8);
    assert_eq!(queue.pending_bytes(), 72);
    let ready = queue.drain_ready(&HashMap::from([(1, 0)]));
    assert_eq!(ready.len(), 1);
    assert_eq!(queue.pending_bytes(), 64);
    let ready = queue.drain_ready(&HashMap::from([(1, 5)]));
    assert_eq!(ready.len(), 1);
    assert_eq!(queue.pending_bytes(), 0);
}

#[test]
fn staging_belt_first_chunk_exact_then_doubles_and_trim_decays() {
    let mut core = StagingBeltCore::<MockChunk>::new(
        std::num::NonZeroU64::new(16).expect("non-zero"),
        1 << 20,
    );
    let mut sizes = Vec::new();
    // Each write fills its chunk exactly, so every write allocates:
    // 16 (exact), then doubling 32, 64, 128.
    for len in [16_usize, 17, 33, 65] {
        let data = vec![7_u8; len];
        core.write(&data, |sz| {
            sizes.push(sz);
            Ok(MockChunk::new(sz))
        })
        .unwrap();
        core.finish(len as u64);
    }
    assert_eq!(sizes, vec![16, 32, 64, 128]);
    // Reclaim all into the free pool, then trim: growth target
    // 256 -> 128, so no chunk is oversized yet; second trim decays
    // to 64 and destroys the 128 chunk.
    while let Some((_, chunks)) = core.in_flight.pop_front() {
        for mut ch in chunks {
            ch.reset();
            let capacity = ch.capacity();
            core.free.push(ch, capacity);
        }
    }
    let mut destroyed = Vec::new();
    core.trim_free(|ch| destroyed.push(ch.capacity()));
    assert_eq!(destroyed, Vec::<u64>::new());
    core.trim_free(|ch| destroyed.push(ch.capacity()));
    assert_eq!(destroyed, vec![128]);
}

#[test]
fn staging_belt_grown_alloc_failure_retries_exact() {
    let mut core = StagingBeltCore::<MockChunk>::new(
        std::num::NonZeroU64::new(16).expect("non-zero"),
        1 << 20,
    );
    core.write(&[1_u8; 16], |sz| Ok(MockChunk::new(sz)))
        .unwrap();
    core.finish(1);
    // Next grown size would be 32; refuse anything above exact 16.
    let mut attempts = Vec::new();
    core.write(&[2_u8; 16], |sz| {
        attempts.push(sz);
        anyhow::ensure!(sz <= 16, "out of memory");
        Ok(MockChunk::new(sz))
    })
    .unwrap();
    assert_eq!(attempts, vec![32, 16]);
}

#[test]
fn staging_belt_enforce_retained_uses_budget() {
    let mut core =
        StagingBeltCore::<MockChunk>::new(std::num::NonZeroU64::new(16).expect("non-zero"), 48);
    for capacity in [16_u64, 32, 64] {
        let chunk = MockChunk::new(capacity);
        core.free.push(chunk, capacity);
    }
    let mut destroyed = Vec::new();
    core.enforce_retained(|ch| destroyed.push(ch.capacity()));
    destroyed.sort_unstable();
    assert_eq!(destroyed, vec![16, 32]);
    assert_eq!(core.free.len(), 1);
}
