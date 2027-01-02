//! Backend signals for [`crate::api::device::Queue::poll_signals`]: async signals
//! queue per-device from callback threads; synchronous ones accumulate
//! on the calling thread and merge at drain.
//!
//! Both queues coalesce by slot instead of accumulating every event:
//! one `BoundaryCrossed` slot holding the maximum epoch, one
//! `Oversubscribed` slot per reason holding the latest `size_hint`
//! (with an internal repeat count), and one swapchain slot per
//! `image_index` holding the latest acquired/returned state. Drain
//! therefore delivers at most one signal per slot, in the order each
//! slot was first occupied since the previous drain; intermediate
//! epochs, repeated oversubscription, and acquire/return transitions
//! for an image that are superseded before the drain are not
//! delivered individually. Consumers must treat drained signals as
//! latest state per slot, not as an event log or count.

use crate::timeline::TimelineValue;
use std::cell::RefCell;
use std::sync::Mutex;

/// Reason reported with [`Signal::Oversubscribed`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OversubscribedReason {
    /// The buffer heap grew past its retained-memory budget.
    BufferHeap,
    /// The texture heap grew past its retained-memory budget.
    TextureHeap,
    /// Reserved, not yet emitted; slot exhaustion currently panics.
    BindlessSlots,
}

/// Non-blocking backend notification. `BoundaryCrossed` is serviced in
/// [`crate::api::device::Queue::poll_signals`], not returned to clients.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Signal {
    /// A swapchain drawable was handed to the client (`Surface::begin` / acquire).
    SwapchainAcquired {
        /// Index of the acquired swapchain image.
        image_index: u32,
    },
    /// Compositor / WSI released a drawable back to the swapchain pool.
    SwapchainReturned {
        /// Index of the returned swapchain image.
        image_index: u32,
    },
    /// An internal pool/heap could not satisfy an allocation without growing past budget.
    Oversubscribed {
        /// Which pool or heap is oversubscribed.
        reason: OversubscribedReason,
        /// Bytes the allocation needed beyond budget (latest report per reason).
        size_hint: u64,
    },
}

/// Internal + client signals carried on the backend queue before filtering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueuedSignal {
    /// GPU completion handler advanced the monotonic timeline to `epoch`.
    BoundaryCrossed {
        epoch: TimelineValue,
    },
    Client(Signal),
}

impl From<Signal> for QueuedSignal {
    fn from(signal: Signal) -> Self {
        Self::Client(signal)
    }
}

/// One coalescing slot; see the module docs for the drain semantics.
#[derive(Debug)]
enum SignalSlot {
    BoundaryCrossed {
        epoch: TimelineValue,
    },
    Oversubscribed {
        reason: OversubscribedReason,
        size_hint: u64,
        /// Pushes coalesced into this slot since the last drain.
        /// Internal only: the public [`Signal`] carries no count, so
        /// drain delivers one signal per reason regardless.
        count: u64,
    },
    /// Latest swapchain state for one `image_index`
    /// (`SwapchainAcquired` or `SwapchainReturned`).
    Swapchain(Signal),
}

impl SignalSlot {
    const fn image_index(&self) -> Option<u32> {
        match self {
            Self::Swapchain(
                Signal::SwapchainAcquired { image_index }
                | Signal::SwapchainReturned { image_index },
            ) => Some(*image_index),
            _ => None,
        }
    }

    const fn into_queued(self) -> QueuedSignal {
        match self {
            Self::BoundaryCrossed { epoch } => QueuedSignal::BoundaryCrossed { epoch },
            Self::Oversubscribed {
                reason, size_hint, ..
            } => QueuedSignal::Client(Signal::Oversubscribed { reason, size_hint }),
            Self::Swapchain(signal) => QueuedSignal::Client(signal),
        }
    }
}

/// Slot-coalescing signal store shared by the async [`SignalQueue`]
/// and the thread-local synchronous queue. Slot count is bounded by
/// 1 + oversubscription reasons + swapchain images, so push scans
/// linearly and updates the matching slot in place, keeping its
/// first-occupied position for drain order.
#[derive(Debug, Default)]
struct CoalescedSignals {
    slots: Vec<SignalSlot>,
}

impl CoalescedSignals {
    const fn new() -> Self {
        Self { slots: Vec::new() }
    }

    fn push_queued(&mut self, signal: QueuedSignal) {
        match signal {
            QueuedSignal::BoundaryCrossed { epoch } => self.push_boundary_crossed(epoch),
            QueuedSignal::Client(signal) => self.push(signal),
        }
    }

    fn push_boundary_crossed(&mut self, epoch: TimelineValue) {
        for slot in &mut self.slots {
            if let SignalSlot::BoundaryCrossed { epoch: held } = slot {
                *held = (*held).max(epoch);
                return;
            }
        }
        self.slots.push(SignalSlot::BoundaryCrossed { epoch });
    }

    fn push(&mut self, signal: Signal) {
        match signal {
            Signal::Oversubscribed { reason, size_hint } => {
                for slot in &mut self.slots {
                    if let SignalSlot::Oversubscribed {
                        reason: held_reason,
                        size_hint: held_hint,
                        count,
                    } = slot
                        && *held_reason == reason
                    {
                        *held_hint = size_hint;
                        *count = count.saturating_add(1);
                        return;
                    }
                }
                self.slots.push(SignalSlot::Oversubscribed {
                    reason,
                    size_hint,
                    count: 1,
                });
            }
            Signal::SwapchainAcquired { image_index }
            | Signal::SwapchainReturned { image_index } => {
                for slot in &mut self.slots {
                    if slot.image_index() == Some(image_index) {
                        *slot = SignalSlot::Swapchain(signal);
                        return;
                    }
                }
                self.slots.push(SignalSlot::Swapchain(signal));
            }
        }
    }

    fn drain_queued(&mut self) -> Vec<QueuedSignal> {
        std::mem::take(&mut self.slots)
            .into_iter()
            .map(SignalSlot::into_queued)
            .collect()
    }
}

/// Thread-safe queue for async signals (producer: driver callback / fence thread).
/// Coalesces by slot; see the module docs.
#[derive(Debug, Default)]
pub struct SignalQueue {
    inner: Mutex<CoalescedSignals>,
}

impl SignalQueue {
    #[must_use]
    /// Empty signal queue.
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn push_queued(&self, signal: QueuedSignal) {
        if let Ok(mut q) = self.inner.lock() {
            q.push_queued(signal);
        }
    }

    /// Enqueue a signal, coalescing by reason.
    pub fn push(&self, signal: Signal) {
        self.push_queued(QueuedSignal::Client(signal));
    }

    #[cfg_attr(
        all(
            not(any(test, feature = "mock")),
            not(any(
                feature = "vulkan",
                all(feature = "dx12", target_os = "windows"),
                all(feature = "metal", any(target_os = "macos", target_os = "ios"))
            ))
        ),
        expect(
            dead_code,
            reason = "boundary signals are produced by GPU backends and the mock"
        )
    )]
    pub(crate) fn push_boundary_crossed(&self, epoch: TimelineValue) {
        self.push_queued(QueuedSignal::BoundaryCrossed { epoch });
    }

    /// Drain coalesced slots in first-occupied order (module docs).
    pub(crate) fn drain_queued(&self) -> Vec<QueuedSignal> {
        self.inner.lock().map_or_default(|mut q| q.drain_queued())
    }

    /// Remove and return all queued signals.
    pub fn drain(&self) -> Vec<Signal> {
        self.drain_queued()
            .into_iter()
            .filter_map(|s| match s {
                QueuedSignal::Client(c) => Some(c),
                QueuedSignal::BoundaryCrossed { .. } => None,
            })
            .collect()
    }
}

// Same slot coalescing as the async queue (module docs).
thread_local! {
    // Clippy 1.100 false positive on the windows-gnu target: it fires
    // with and without the const initializer it suggests.
    #[cfg_attr(
        all(target_os = "windows", target_env = "gnu"),
        expect(
            clippy::missing_const_for_thread_local,
            reason = "initializer is already const; lint fires regardless on windows-gnu"
        )
    )]
    static SYNC_SIGNALS: RefCell<CoalescedSignals> =
        const { RefCell::new(CoalescedSignals::new()) };
}

/// Push a synchronous signal (e.g. [`Signal::Oversubscribed`]) on the current thread.
pub fn push_sync_signal(signal: Signal) {
    SYNC_SIGNALS.with(|s| s.borrow_mut().push(signal));
}

fn drain_sync_signals() -> Vec<Signal> {
    SYNC_SIGNALS.with(|s| {
        s.borrow_mut()
            .drain_queued()
            .into_iter()
            .filter_map(|queued| match queued {
                QueuedSignal::Client(c) => Some(c),
                QueuedSignal::BoundaryCrossed { .. } => None,
            })
            .collect()
    })
}

/// Drain async then thread-local signals, each coalesced by slot in
/// first-occupied order (module docs). Synchronous signals trail the
/// async snapshot: they fire on the calling thread after it. The two
/// stores coalesce independently, so a slot present in both (in
/// practice producers keep them disjoint) drains once from each.
pub fn drain_all_queued_signals(queue: &SignalQueue) -> Vec<QueuedSignal> {
    let mut out = queue.drain_queued();
    out.extend(drain_sync_signals().into_iter().map(QueuedSignal::Client));
    out
}

/// Drain async queue first, then thread-local synchronous signals (client-visible only).
pub fn drain_all_signals(queue: &SignalQueue) -> Vec<Signal> {
    drain_all_queued_signals(queue)
        .into_iter()
        .filter_map(|s| match s {
            QueuedSignal::Client(c) => Some(c),
            QueuedSignal::BoundaryCrossed { .. } => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signal_queue_drains_in_first_occupied_order() {
        let q = SignalQueue::new();
        q.push_boundary_crossed(1);
        q.push(Signal::SwapchainAcquired { image_index: 0 });
        let drained = q.drain_queued();
        assert_eq!(drained.len(), 2);
        assert!(matches!(
            drained[0],
            QueuedSignal::BoundaryCrossed { epoch: 1 }
        ));
    }

    #[test]
    fn oversubscribed_ordering() {
        let q = SignalQueue::new();
        push_sync_signal(Signal::Oversubscribed {
            reason: OversubscribedReason::BufferHeap,
            size_hint: 512,
        });
        q.push_boundary_crossed(3);
        let all = drain_all_queued_signals(&q);
        assert_eq!(all.len(), 2);
        assert!(matches!(all[0], QueuedSignal::BoundaryCrossed { epoch: 3 }));
        assert!(matches!(
            all[1],
            QueuedSignal::Client(Signal::Oversubscribed {
                reason: OversubscribedReason::BufferHeap,
                size_hint: 512,
            })
        ));
    }

    #[test]
    fn client_drain_filters_boundary_crossed() {
        let q = SignalQueue::new();
        q.push_boundary_crossed(3);
        q.push(Signal::SwapchainReturned { image_index: 1 });
        let client = drain_all_signals(&q);
        assert_eq!(client.len(), 1);
        assert!(matches!(
            client[0],
            Signal::SwapchainReturned { image_index: 1 }
        ));
    }

    #[test]
    fn boundary_crossed_coalesces_to_max_epoch() {
        let q = SignalQueue::new();
        q.push_boundary_crossed(3);
        q.push(Signal::SwapchainAcquired { image_index: 0 });
        q.push_boundary_crossed(7);
        q.push_boundary_crossed(5);
        let drained = q.drain_queued();
        assert_eq!(drained.len(), 2);
        // Slot keeps its first-occupied position, value is the max.
        assert!(matches!(
            drained[0],
            QueuedSignal::BoundaryCrossed { epoch: 7 }
        ));
        assert!(matches!(
            drained[1],
            QueuedSignal::Client(Signal::SwapchainAcquired { image_index: 0 })
        ));
        assert_eq!(q.drain_queued(), Vec::new());
    }

    #[test]
    fn oversubscribed_coalesces_per_reason_with_internal_count() {
        let q = SignalQueue::new();
        for size_hint in [128, 256, 512] {
            q.push(Signal::Oversubscribed {
                reason: OversubscribedReason::BufferHeap,
                size_hint,
            });
        }
        q.push(Signal::Oversubscribed {
            reason: OversubscribedReason::TextureHeap,
            size_hint: 64,
        });
        let counts: Vec<u64> = q
            .inner
            .lock()
            .expect("lock")
            .slots
            .iter()
            .filter_map(|slot| match slot {
                SignalSlot::Oversubscribed { count, .. } => Some(*count),
                _ => None,
            })
            .collect();
        assert_eq!(counts, vec![3, 1]);
        assert_eq!(
            q.drain(),
            vec![
                Signal::Oversubscribed {
                    reason: OversubscribedReason::BufferHeap,
                    size_hint: 512,
                },
                Signal::Oversubscribed {
                    reason: OversubscribedReason::TextureHeap,
                    size_hint: 64,
                },
            ]
        );
    }

    #[test]
    fn swapchain_coalesces_to_latest_state_per_image() {
        let q = SignalQueue::new();
        q.push(Signal::SwapchainAcquired { image_index: 1 });
        q.push(Signal::SwapchainAcquired { image_index: 2 });
        q.push(Signal::SwapchainReturned { image_index: 1 });
        q.push(Signal::SwapchainReturned { image_index: 2 });
        q.push(Signal::SwapchainAcquired { image_index: 2 });
        assert_eq!(
            q.drain(),
            vec![
                Signal::SwapchainReturned { image_index: 1 },
                Signal::SwapchainAcquired { image_index: 2 },
            ]
        );
    }

    #[test]
    fn sync_signals_coalesce_like_async() {
        let q = SignalQueue::new();
        // Drain any leftovers from other tests on this thread first.
        let _ = drain_all_signals(&q);
        push_sync_signal(Signal::Oversubscribed {
            reason: OversubscribedReason::BufferHeap,
            size_hint: 128,
        });
        push_sync_signal(Signal::Oversubscribed {
            reason: OversubscribedReason::BufferHeap,
            size_hint: 1024,
        });
        push_sync_signal(Signal::SwapchainAcquired { image_index: 0 });
        push_sync_signal(Signal::SwapchainReturned { image_index: 0 });
        assert_eq!(
            drain_all_signals(&q),
            vec![
                Signal::Oversubscribed {
                    reason: OversubscribedReason::BufferHeap,
                    size_hint: 1024,
                },
                Signal::SwapchainReturned { image_index: 0 },
            ]
        );
    }
}
