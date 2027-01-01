use super::{Arc, AtomicU64, Condvar, Mutex, MutexExt, Ordering, SamplerState, TimelineValue, mtl};

/// Payloads held only for `Drop`: dropped once the timeline signals, releasing
/// the MTL object. Nothing reads the fields.
#[expect(dead_code)]
pub enum PendingDeletion {
    Buffer {
        buffer: mtl::Buffer,
    },
    Texture {
        texture: mtl::Texture,
        /// Argument buffer references these until retirement.
        views: Vec<mtl::Texture>,
    },
    Sampler {
        sampler: SamplerState,
    },
    Accel {
        accel: mtl::AccelerationStructure,
        scratch: mtl::Buffer,
    },
    /// Kept until the command buffer completes.
    AccelUpload {
        buffer: mtl::Buffer,
    },
}

pub struct DeletionQueue {
    inner: super::super::super::shared::DeferredQueue<TimelineValue, PendingDeletion>,
}

impl DeletionQueue {
    pub const fn new() -> Self {
        Self {
            inner: super::super::super::shared::DeferredQueue::new(),
        }
    }

    pub fn queue(&mut self, barrier: TimelineValue, resource: PendingDeletion) {
        self.inner.push(barrier, resource);
    }

    pub fn queue_sized(
        &mut self,
        barrier: TimelineValue,
        resource: PendingDeletion,
        estimated_bytes: u64,
    ) {
        self.inner.push_sized(barrier, resource, estimated_bytes);
    }

    pub const fn pending_bytes(&self) -> u64 {
        self.inner.pending_bytes()
    }

    pub fn oldest_epoch(&self) -> Option<TimelineValue> {
        self.inner.oldest_epoch().copied()
    }

    /// Drop resources whose barrier signaled, releasing MTL objects.
    pub fn process_up_to(&mut self, signaled: TimelineValue) {
        drop(self.inner.drain_up_to(&signaled));
    }

    pub fn flush_all(&mut self) {
        drop(self.inner.flush_all());
    }

    pub(crate) const fn pending_len(&self) -> usize {
        self.inner.len()
    }
}

/// Waiter signaled from the shared-event listener; no polling.
#[derive(Clone)]
pub struct TimelineWaiter {
    inner: Arc<(Mutex<u64>, Condvar)>,
    signal_queue: Option<Arc<crate::signal::SignalQueue>>,
    last_emitted: Arc<AtomicU64>,
}

impl TimelineWaiter {
    pub fn new_with_signals(signal_queue: Arc<crate::signal::SignalQueue>) -> Self {
        Self {
            inner: Arc::new((Mutex::new(0), Condvar::new())),
            signal_queue: Some(signal_queue),
            last_emitted: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn signal(&self, value: u64) {
        if let Some(queue) = &self.signal_queue
            && self.last_emitted.fetch_max(value, Ordering::AcqRel) < value
        {
            // One push per advance: the queue coalesces
            // BoundaryCrossed to the maximum epoch, so enumerating
            // every crossed epoch would only churn the slot, and
            // concurrent signal() calls may push out of order safely.
            queue.push_boundary_crossed(value);
        }
        let (lock, cvar) = &*self.inner;
        let mut signaled = lock.lock_unpoisoned();
        if value > *signaled {
            *signaled = value;
        }
        drop(signaled);
        cvar.notify_all();
    }

    pub fn completed_value(&self) -> u64 {
        *self.inner.0.lock_unpoisoned()
    }

    /// Block until `target` signals; `false` on timeout.
    pub fn wait_until(&self, target: u64, timeout: std::time::Duration) -> bool {
        let (lock, cvar) = &*self.inner;
        let mut signaled = lock.lock_unpoisoned();
        if *signaled >= target {
            return true;
        }
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                return *signaled >= target;
            }
            let (guard, result) = cvar
                .wait_timeout(signaled, remaining)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            signaled = guard;
            if *signaled >= target {
                return true;
            }
            if result.timed_out() {
                return *signaled >= target;
            }
        }
    }
}
