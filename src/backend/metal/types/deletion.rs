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

    /// Block until `target` signals; `false` on timeout. Callers
    /// needing an unbounded wait use [`wait_until_sliced`], which
    /// re-checks the device-lost latch between slices; a single
    /// slice here is a re-check interval, never a total cap.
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

/// Re-check interval for unbounded timeline waits: long enough not
/// to churn, short enough that a latched command-buffer error
/// surfaces promptly. Not a total timeout; waits repeat slices
/// until the value signals or the device is lost.
pub const WAIT_SLICE: std::time::Duration = std::time::Duration::from_millis(5000);

/// Block until `waiter` reaches `value`, with no total timeout: a
/// legitimate long kernel is not a lost device. Between slices (and
/// on completion) the producer device's latched command-buffer
/// error is checked, so work that will never signal surfaces as an
/// error instead of hanging or reporting plain success.
pub fn wait_until_sliced(
    waiter: &TimelineWaiter,
    value: u64,
    ld: &super::LogicalDevice,
) -> anyhow::Result<()> {
    wait_until_sliced_with(waiter, value, WAIT_SLICE, || {
        if let Some(error) = ld.take_cb_error() {
            return Err(error);
        }
        anyhow::ensure!(
            !ld.is_device_lost(),
            "Metal device is lost (earlier command buffer error)"
        );
        Ok(())
    })
}

/// [`wait_until_sliced`] core with the latch check injected, so the
/// slice loop is testable without a Metal device. `check` runs
/// after every slice and once on completion.
pub(super) fn wait_until_sliced_with(
    waiter: &TimelineWaiter,
    value: u64,
    slice: std::time::Duration,
    mut check: impl FnMut() -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    loop {
        if waiter.wait_until(value, slice) {
            return check();
        }
        check()?;
    }
}
