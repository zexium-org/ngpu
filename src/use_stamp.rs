//! Reuse tracking: a [`UseStamp`] is reusable only in [`UseState::Idle`].
//!
//! Recorders hold a [`StampGuard`] ([`UseState::Pending`]); submit marks it
//! with the timeline value; idle needs no guards and GPU past the mark.

use crate::timeline::TimelineValue;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Reuse state of a stamped resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UseState {
    /// A recording references the resource and is neither submitted nor dropped.
    Pending,
    /// Submitted; the GPU timeline must reach this value.
    InFlight(TimelineValue),
    /// No recording and no GPU work references the resource.
    Idle,
}

/// Last submission value and live-recording count of one resource.
#[derive(Debug, Default)]
pub struct UseStamp {
    last_use: AtomicU64,
    pending: AtomicU32,
    /// Bumped on every guard acquire/mark/drop, so pool settle can skip
    /// entries whose state provably did not change since the last check.
    version: AtomicU64,
}

impl UseStamp {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Registers one recording; the state stays [`UseState::Pending`] until the guard drops.
    pub(crate) fn acquire(self: &Arc<Self>) -> StampGuard {
        self.pending.fetch_add(1, Ordering::Relaxed);
        self.version.fetch_add(1, Ordering::Release);
        StampGuard {
            stamp: Arc::clone(self),
        }
    }

    /// State vs GPU progress. `pending` reads before `last_use`: Acquire on
    /// zero makes prior `mark`s (Release guard drops) visible.
    /// Monotonic change counter; see the field documentation.
    pub(crate) fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    pub(crate) fn state(&self, completed: TimelineValue) -> UseState {
        if self.pending.load(Ordering::Acquire) != 0 {
            return UseState::Pending;
        }
        let last_use = self.last_use.load(Ordering::Acquire);
        if last_use > completed {
            UseState::InFlight(last_use)
        } else {
            UseState::Idle
        }
    }
}

/// One live recording that references a stamped resource.
#[derive(Debug)]
pub struct StampGuard {
    stamp: Arc<UseStamp>,
}

impl StampGuard {
    #[cfg(test)]
    pub(crate) fn same_stamp(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.stamp, &other.stamp)
    }

    /// Identity key for hash-set dedup of guards naming one stamp.
    pub(crate) fn stamp_ptr(&self) -> usize {
        Arc::as_ptr(&self.stamp) as usize
    }

    /// Records the submission that carries the recording.
    pub(crate) fn mark(&self, value: TimelineValue) {
        self.stamp.last_use.fetch_max(value, Ordering::Release);
        self.stamp.version.fetch_add(1, Ordering::Release);
    }
}

impl Drop for StampGuard {
    fn drop(&mut self) {
        self.stamp.pending.fetch_sub(1, Ordering::Release);
        self.stamp.version.fetch_add(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_stamp_is_idle() {
        assert_eq!(UseStamp::new().state(0), UseState::Idle);
    }

    #[test]
    fn live_guard_keeps_stamp_pending() {
        let stamp = UseStamp::new();
        let guard = stamp.acquire();
        guard.mark(3);
        assert_eq!(stamp.state(u64::MAX), UseState::Pending);
        drop(guard);
        assert_eq!(stamp.state(u64::MAX), UseState::Idle);
    }

    #[test]
    fn marked_stamp_is_in_flight_until_timeline_reaches_value() {
        let stamp = UseStamp::new();
        let guard = stamp.acquire();
        guard.mark(7);
        drop(guard);
        assert_eq!(stamp.state(6), UseState::InFlight(7));
        assert_eq!(stamp.state(7), UseState::Idle);
    }

    #[test]
    fn dropped_unmarked_guard_leaves_stamp_idle() {
        let stamp = UseStamp::new();
        drop(stamp.acquire());
        assert_eq!(stamp.state(0), UseState::Idle);
    }

    #[test]
    fn mark_keeps_maximum() {
        let stamp = UseStamp::new();
        let guard = stamp.acquire();
        guard.mark(9);
        guard.mark(4);
        drop(guard);
        assert_eq!(stamp.state(8), UseState::InFlight(9));
    }

    #[test]
    fn guards_of_one_stamp_compare_equal() {
        let stamp = UseStamp::new();
        let (first, second) = (stamp.acquire(), stamp.acquire());
        let other = UseStamp::new().acquire();
        assert!(first.same_stamp(&second));
        assert!(!first.same_stamp(&other));
    }
}
