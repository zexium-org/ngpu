use super::{ObservableTable, RefCountedSet, Signal, Subscription, TableEvent};
use crate::sync::MutexExt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[test]
fn signal_connect_emit_and_drop_disconnect() {
    let sig = Signal::<u32>::new();
    let sum = Arc::new(AtomicUsize::new(0));
    let sum_slot = Arc::clone(&sum);
    let sub = sig.connect(move |v| {
        sum_slot.fetch_add(*v as usize, Ordering::SeqCst);
    });

    sig.emit(&3);
    sig.emit(&4);
    assert_eq!(sum.load(Ordering::SeqCst), 7);
    assert_eq!(sig.slot_count(), 1);

    drop(sub);
    sig.emit(&10);
    assert_eq!(sum.load(Ordering::SeqCst), 7);
    assert_eq!(sig.slot_count(), 0);
}

#[test]
fn subscription_drop_inside_emit_does_not_deadlock() {
    let sig = Signal::<u32>::new();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_slot = Arc::clone(&hits);
    let holder: Arc<Mutex<Option<Subscription>>> = Arc::new(Mutex::new(None));
    let holder_slot = Arc::clone(&holder);

    let sub = sig.connect(move |_| {
        hits_slot.fetch_add(1, Ordering::SeqCst);
        let _ = holder_slot.lock_unpoisoned().take();
    });
    *holder.lock_unpoisoned() = Some(sub);

    sig.emit(&1);
    sig.emit(&2);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    assert_eq!(sig.slot_count(), 0);
}

#[test]
fn weak_slot_auto_prunes_when_subscriber_drops() {
    let sig = Signal::<u32>::new();
    let target = Arc::new(AtomicUsize::new(0));
    sig.connect_weak(&target, |t, v| {
        t.fetch_add(*v as usize, Ordering::SeqCst);
    })
    .detach();

    sig.emit(&5);
    assert_eq!(target.load(Ordering::SeqCst), 5);
    assert_eq!(sig.slot_count(), 1);

    drop(target);
    sig.emit(&5);
    assert_eq!(sig.slot_count(), 0);
}

#[test]
fn observable_table_routes_events_only_to_matching_scope() {
    #[derive(Clone, Debug)]
    struct Entry {
        device: u32,
    }

    let mut table = ObservableTable::<u64, Entry, u32>::with_scope(|e| e.device);
    let dev1_events = Arc::new(AtomicUsize::new(0));
    let dev2_events = Arc::new(AtomicUsize::new(0));

    let _s1 = {
        let c = Arc::clone(&dev1_events);
        table.connect_scoped(1, move |_| {
            c.fetch_add(1, Ordering::SeqCst);
        })
    };
    let _s2 = {
        let c = Arc::clone(&dev2_events);
        table.connect_scoped(2, move |_| {
            c.fetch_add(1, Ordering::SeqCst);
        })
    };

    table.insert(&10, Entry { device: 1 });
    table.insert(&20, Entry { device: 2 });
    table.insert(&21, Entry { device: 2 });
    table.remove(&20);

    assert_eq!(
        dev1_events.load(Ordering::SeqCst),
        1,
        "device 1 must not see device 2 churn"
    );
    assert_eq!(dev2_events.load(Ordering::SeqCst), 3);

    table.retain(|_, e| e.device != 2);
    assert_eq!(dev1_events.load(Ordering::SeqCst), 1);
    assert_eq!(dev2_events.load(Ordering::SeqCst), 4);
}

#[test]
fn refcounted_set_absorbs_shared_backing_views_and_patches_swap_remove() {
    let mut set = RefCountedSet::<usize>::new();

    assert!(set.insert(0xA000));
    assert!(
        !set.insert(0xA000),
        "sub-view on resident backing must not mutate dense set"
    );
    assert!(!set.insert(0xA000));
    assert_eq!(set.as_slice(), &[0xA000]);

    assert!(set.insert(0xB000));
    assert!(set.insert(0xC000));
    assert_eq!(set.len(), 3);

    assert!(!set.remove(0xA000));
    assert!(!set.remove(0xA000));
    assert_eq!(set.len(), 3);

    assert!(set.remove(0xA000));
    assert_eq!(set.as_slice(), &[0xC000, 0xB000]);

    assert!(set.remove(0xC000));
    assert_eq!(set.as_slice(), &[0xB000]);
    assert!(
        !set.replace(Some(0xB000), Some(0xB000)),
        "same-backing replace is a no-op"
    );
    assert!(set.replace(Some(0xB000), Some(0xD000)));
    assert_eq!(set.as_slice(), &[0xD000]);
    assert!(set.remove(0xD000));
    assert_eq!(set.as_slice(), []);
}

#[test]
fn two_level_table_to_cache_to_context_avoids_spurious_invalidation() {
    #[derive(Clone)]
    struct Buf {
        device: u32,
        ptr: usize,
        staging_only: bool,
    }

    struct DerivedCache {
        ptrs: Mutex<RefCountedSet<usize>>,
        changed: Signal<()>,
    }

    let mut buffers = ObservableTable::<u64, Buf, u32>::with_scope(|b| b.device);
    let dev1_cache = Arc::new(DerivedCache {
        ptrs: Mutex::new(RefCountedSet::new()),
        changed: Signal::new(),
    });

    let _table_sub = buffers.connect_scoped_weak(1, &dev1_cache, |cache, ev| {
        let ptr_of = |b: &Buf| (!b.staging_only).then_some(b.ptr);
        let changed = {
            let mut set = cache.ptrs.lock_unpoisoned();
            match ev {
                TableEvent::Inserted { value, .. } => ptr_of(value).is_some_and(|p| set.insert(p)),
                TableEvent::Removed { value, .. } => ptr_of(value).is_some_and(|p| set.remove(p)),
                TableEvent::Replaced { old, new, .. } => set.replace(ptr_of(old), ptr_of(new)),
            }
        };
        if changed {
            cache.changed.emit(&());
        }
    });

    let ctx_a_dirty = Arc::new(AtomicBool::new(false));
    let dirty_flag_b = Arc::new(AtomicBool::new(false));
    let _sub_a = dev1_cache.changed.connect_weak(&ctx_a_dirty, |dirty, ()| {
        dirty.store(true, Ordering::Release);
    });
    let _sub_b = dev1_cache.changed.connect_weak(&dirty_flag_b, |dirty, ()| {
        dirty.store(true, Ordering::Release);
    });

    buffers.insert(
        &1,
        Buf {
            device: 1,
            ptr: 0x1000,
            staging_only: false,
        },
    );
    assert!(ctx_a_dirty.swap(false, Ordering::AcqRel));
    assert!(dirty_flag_b.swap(false, Ordering::AcqRel));

    buffers.insert(
        &2,
        Buf {
            device: 1,
            ptr: 0x1000,
            staging_only: false,
        },
    );
    buffers.remove(&2);
    assert!(!ctx_a_dirty.load(Ordering::Acquire));
    assert!(!dirty_flag_b.load(Ordering::Acquire));

    assert!(buffers.replace_with(&1, std::clone::Clone::clone));
    assert!(!ctx_a_dirty.load(Ordering::Acquire));

    buffers.insert(
        &3,
        Buf {
            device: 1,
            ptr: 0x9000,
            staging_only: true,
        },
    );
    buffers.remove(&3);
    assert!(!ctx_a_dirty.load(Ordering::Acquire));

    buffers.insert(
        &4,
        Buf {
            device: 2,
            ptr: 0x2000,
            staging_only: false,
        },
    );
    assert!(!ctx_a_dirty.load(Ordering::Acquire));
    assert!(!dirty_flag_b.load(Ordering::Acquire));
}
