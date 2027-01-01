#[test]
fn slot_allocator_concurrent_alloc_free_yields_unique_live_slots() {
    use super::SlotAllocator;
    const THREADS: usize = 8;
    const ROUNDS: usize = 2_000;
    let allocator = SlotAllocator::default();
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
    set_frame_table_slots(&mut layout, 8, 9);
    assert_eq!(&layout.user[..2], &[11, 12]);
    assert_eq!(layout.routing, [7, 8, 9]);

    let mut batch = vec![0u8; DISPATCH_BATCH_STRIDE * 2];
    for entry in 0..2 {
        let base = entry * DISPATCH_BATCH_STRIDE;
        batch[base..base + TOTAL_PUSH_BYTES].copy_from_slice(bytemuck::bytes_of(&layout));
    }
    patch_dispatch_batch_frame_table_slots(&mut batch, 2, 31, 32);
    for entry in 0..2 {
        let base = entry * DISPATCH_BATCH_STRIDE;
        let patched: &PushLayout = bytemuck::from_bytes(&batch[base..base + TOTAL_PUSH_BYTES]);
        assert_eq!(patched.routing[FRAME_TABLE_SELECTOR_SLOT_WORD], 31);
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

fn new_core(chunk_size: u64) -> StagingBeltCore<MockChunk> {
    StagingBeltCore::new(chunk_size)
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

    let (token, mut chunks) = core.in_flight.remove(0);
    assert_eq!(token, 1);
    for ch in &mut chunks {
        ch.reset();
    }
    core.free.extend(chunks);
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
    let (_, mut chunks) = core.in_flight.remove(0);
    for ch in &mut chunks {
        ch.reset();
    }
    core.free.extend(chunks);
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
