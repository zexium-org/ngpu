use super::*;

/// Null-handle dummy for pool tests; must never be destroyed.
fn dummy_entry(capacity: u64) -> TextureStagingEntry {
    TextureStagingEntry {
        buffer: sys::Buffer::NULL,
        memory: sys::DeviceMemory::NULL,
        capacity,
        mapped: 0,
    }
}

#[test]
fn pool_reclaim_moves_entries_to_free_list() {
    let mut pool = TextureStagingPool::new(u64::MAX);
    pool.release(10, vec![dummy_entry(256), dummy_entry(512)]);
    pool.release(20, vec![dummy_entry(1024)]);

    assert_eq!(pool.free.len(), 0);
    assert_eq!(pool.in_flight.len(), 2);

    pool.reclaim_to_free(10);
    assert_eq!(
        pool.free.len(),
        2,
        "two entries from timeline 10 should be free"
    );
    assert_eq!(pool.in_flight.len(), 1, "timeline 20 batch still in-flight");

    pool.reclaim_to_free(20);
    assert_eq!(pool.free.len(), 3, "all three entries should now be free");
    assert_eq!(pool.in_flight.len(), 0);
}

#[test]
fn pool_acquire_reuses_free_entries() {
    let mut pool = TextureStagingPool::new(u64::MAX);
    pool.free.push(dummy_entry(512), 512);
    pool.free.push(dummy_entry(256), 256);

    let entry_256 = pool.acquire_from_free_only(256);
    assert!(entry_256.is_some());
    assert_eq!(entry_256.unwrap().capacity, 256);
    assert_eq!(pool.free.len(), 1);

    let entry_512 = pool.acquire_from_free_only(512);
    assert!(entry_512.is_some());
    assert_eq!(entry_512.unwrap().capacity, 512);
    assert_eq!(pool.free.len(), 0);

    let miss = pool.acquire_from_free_only(1);
    assert!(miss.is_none());
}

#[test]
fn pool_acquire_requires_sufficient_capacity() {
    let mut pool = TextureStagingPool::new(u64::MAX);
    pool.free.push(dummy_entry(128), 128);

    let miss = pool.acquire_from_free_only(256);
    assert!(
        miss.is_none(),
        "entry with capacity 128 should not satisfy 256"
    );
    assert_eq!(
        pool.free.len(),
        1,
        "entry should remain in free list on miss"
    );
}

#[test]
fn pool_reclaim_partial_timeline() {
    let mut pool = TextureStagingPool::new(u64::MAX);
    pool.release(5, vec![dummy_entry(64)]);
    pool.release(15, vec![dummy_entry(64)]);
    pool.release(25, vec![dummy_entry(64)]);

    pool.reclaim_to_free(14);
    assert_eq!(pool.free.len(), 1, "only timeline 5 should be reclaimed");
    assert_eq!(pool.in_flight.len(), 2);
}

#[test]
fn excess_retained_evicts_smallest_until_cap() {
    // Total 100, cap 70: evict 10 and 20 (smallest first), keep 30+40.
    let mut pool = TextureStagingPool::new(70);
    for capacity in [40, 10, 30, 20] {
        pool.free.push(dummy_entry(capacity), capacity);
    }
    let mut drained: Vec<u64> = pool
        .drain_excess_free()
        .iter()
        .map(|entry| entry.capacity)
        .collect();
    drained.sort_unstable();
    assert_eq!(drained, vec![10, 20]);
    assert_eq!(pool.free.len(), 2);
    std::mem::forget(pool);
}

#[test]
fn excess_retained_always_keeps_one_oversized_entry() {
    // One entry is always kept, so only the small entries past the
    // cap are excess.
    let mut pool = TextureStagingPool::new(64);
    for capacity in [128, 16, 16] {
        pool.free.push(dummy_entry(capacity), capacity);
    }
    assert_eq!(pool.drain_excess_free().len(), 2);
    assert_eq!(pool.free.len(), 1);
    assert!(pool.drain_excess_free().is_empty());
    std::mem::forget(pool);
}

#[test]
fn pool_drain_excess_free_respects_cap() {
    let mut pool = TextureStagingPool::new(96);
    pool.free.push(dummy_entry(48), 48);
    pool.free.push(dummy_entry(48), 48);
    pool.free.push(dummy_entry(48), 48);
    let drained = pool.drain_excess_free();
    assert_eq!(drained.len(), 1);
    assert_eq!(pool.free.len(), 2);
    // Drained dummies hold null handles; forget them instead of dropping
    // (dropping is harmless, but they must never be destroyed).
    std::mem::forget(drained);
    std::mem::forget(pool);
}
