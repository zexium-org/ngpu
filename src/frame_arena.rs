//! Frame-linear allocator core: lock-free bump cursor and a ring of frame slots.
//!
//! No GPU or backend dependency. A slot's backing resource is a type parameter; the API layer
//! supplies persistently host-visible buffers.
//!
//! Slot reuse rule: a slot is recycled only when its [`UseStamp`] is [`UseState::Idle`], that
//! is, every recording that referenced the previous frame was submitted (or dropped) and the GPU
//! timeline passed the last such submission. The open [`RingFrame`] itself holds a stamp guard,
//! so a slot also stays [`UseState::Pending`] while its frame is alive, even after
//! [`FrameRing::close`]: wrapping around cannot reset the cursor under a live frame.
//!
//! Lock order: `FrameRing::state`, then `RingSlot::stamp`.

use crate::backend::shared::align_up;
use crate::sync::MutexExt;
use crate::timeline::TimelineValue;
use crate::use_stamp::{StampGuard, UseStamp, UseState};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Power-of-two byte alignment of one allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaAlign(u32);

impl ArenaAlign {
    pub(crate) const A4: Self = Self(4);
    pub(crate) const A16: Self = Self(16);

    #[cfg(test)]
    pub(crate) const fn new(bytes: u32) -> Option<Self> {
        if bytes.is_power_of_two() {
            Some(Self(bytes))
        } else {
            None
        }
    }

    pub(crate) const fn get(self) -> u32 {
        self.0
    }
}

/// Byte range inside one slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaRange {
    pub(crate) offset: u32,
    pub(crate) len: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaError {
    ZeroLength,
    Exhausted { requested: u32, capacity: u32 },
}

/// Bump cursor over `capacity` bytes.
///
/// Uniqueness proof: `try_update` retries until its compare-exchange succeeds, so each
/// successful update observes a distinct previous cursor value and claims `[start, end)` with
/// `end` the new cursor. Claimed ranges therefore never overlap. A failed claim leaves the cursor
/// unchanged; nothing is rolled back.
#[derive(Debug)]
pub struct ArenaCursor {
    next: AtomicU64,
    high_water: AtomicU64,
    capacity: u32,
}

impl ArenaCursor {
    pub(crate) const fn new(capacity: u32) -> Self {
        Self {
            next: AtomicU64::new(0),
            high_water: AtomicU64::new(0),
            capacity,
        }
    }

    pub(crate) fn alloc(&self, len: u32, align: ArenaAlign) -> Result<ArenaRange, ArenaError> {
        if len == 0 {
            return Err(ArenaError::ZeroLength);
        }
        let exhausted = ArenaError::Exhausted {
            requested: len,
            capacity: self.capacity,
        };
        let (align, len64, capacity) = (
            u64::from(align.get()),
            u64::from(len),
            u64::from(self.capacity),
        );
        let claimed = self
            .next
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |cursor| {
                let end = align_up(cursor, align).checked_add(len64)?;
                (end <= capacity).then_some(end)
            });
        match claimed {
            Ok(previous) => {
                let offset = u32::try_from(align_up(previous, align)).map_err(|_| exhausted)?;
                Ok(ArenaRange { offset, len })
            }
            Err(observed) => {
                let wanted = align_up(observed, align).saturating_add(len64);
                self.high_water.fetch_max(wanted, Ordering::Relaxed);
                Err(exhausted)
            }
        }
    }

    /// Rewinds to zero. Callers guarantee exclusivity ([`FrameRing::begin`] holds the slot idle).
    pub(crate) fn reset(&self) {
        self.next.store(0, Ordering::Relaxed);
    }

    /// Largest end offset requested by a failed allocation (bytes the slot would have needed).
    pub(crate) fn high_water(&self) -> u64 {
        self.high_water.load(Ordering::Relaxed)
    }
}

struct RingSlot<S> {
    resource: S,
    cursor: ArenaCursor,
    stamp: Mutex<Arc<UseStamp>>,
}

#[derive(Debug)]
struct RingState {
    sequence: u64,
    open: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RingError {
    /// A frame is already open on this ring.
    AlreadyOpen,
    /// The next slot is referenced by a recording that is neither submitted nor dropped.
    Pending,
    /// The next slot is referenced by GPU work up to this timeline value.
    Busy(TimelineValue),
    /// The ring has no slots.
    Empty,
}

/// Borrowed view of the slot opened by [`FrameRing::begin`].
///
/// Holds a [`StampGuard`] on `stamp` for its whole lifetime: until the frame is dropped the
/// slot reads [`UseState::Pending`], so [`FrameRing::close`] plus wrapping back to this slot
/// cannot reset the cursor while this frame can still allocate from it.
pub struct RingFrame<'r, S> {
    pub(crate) resource: &'r S,
    pub(crate) cursor: &'r ArenaCursor,
    pub(crate) stamp: Arc<UseStamp>,
    pub(crate) guard: StampGuard,
}

/// Ring of frame slots; one frame is open at a time.
pub struct FrameRing<S> {
    slots: Box<[RingSlot<S>]>,
    slot_count: u64,
    state: Mutex<RingState>,
}

impl<S> FrameRing<S> {
    /// Builds a ring over `resources`, each slot holding `capacity` bytes. `None` when empty.
    pub(crate) fn new(resources: Vec<S>, capacity: u32) -> Option<Self> {
        let slot_count = u64::try_from(resources.len()).ok().filter(|&n| n > 0)?;
        let slots = resources
            .into_iter()
            .map(|resource| RingSlot {
                resource,
                cursor: ArenaCursor::new(capacity),
                stamp: Mutex::new(UseStamp::new()),
            })
            .collect();
        Some(Self {
            slots,
            slot_count,
            state: Mutex::new(RingState {
                sequence: 0,
                open: false,
            }),
        })
    }

    /// Opens the next slot. `completed` is the GPU progress of the submitting context.
    ///
    /// On [`RingError::Busy`] the caller waits for the returned value and retries.
    pub(crate) fn begin(&self, completed: TimelineValue) -> Result<RingFrame<'_, S>, RingError> {
        let mut state = self.state.lock_unpoisoned();
        if state.open {
            return Err(RingError::AlreadyOpen);
        }
        let index =
            usize::try_from(state.sequence % self.slot_count).map_err(|_| RingError::Empty)?;
        let slot = self.slots.get(index).ok_or(RingError::Empty)?;
        let mut slot_stamp = slot.stamp.lock_unpoisoned();
        match slot_stamp.state(completed) {
            UseState::Pending => return Err(RingError::Pending),
            UseState::InFlight(token) => return Err(RingError::Busy(token)),
            UseState::Idle => {}
        }
        let stamp = UseStamp::new();
        *slot_stamp = Arc::clone(&stamp);
        drop(slot_stamp);
        // Acquire only after the idle check above, on the fresh stamp, while `state` is still
        // held: the frame must block reuse of its own slot, never its own opening.
        let guard = stamp.acquire();
        slot.cursor.reset();
        state.sequence = state.sequence.saturating_add(1);
        state.open = true;
        drop(state);
        Ok(RingFrame {
            resource: &slot.resource,
            cursor: &slot.cursor,
            stamp,
            guard,
        })
    }

    /// Closes the open frame.
    pub(crate) fn close(&self) {
        self.state.lock_unpoisoned().open = false;
    }

    /// Largest unmet demand over all slots, for sizing a replacement arena.
    pub(crate) fn high_water(&self) -> u64 {
        self.slots
            .iter()
            .map(|slot| slot.cursor.high_water())
            .max()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_accepts_only_powers_of_two() {
        assert!(ArenaAlign::new(64).is_some());
        assert!(ArenaAlign::new(0).is_none());
        assert!(ArenaAlign::new(24).is_none());
    }

    #[test]
    fn cursor_aligns_each_allocation() {
        let cursor = ArenaCursor::new(256);
        let first = cursor.alloc(1, ArenaAlign::A4).unwrap();
        let second = cursor.alloc(1, ArenaAlign::A16).unwrap();
        let third = cursor.alloc(10, ArenaAlign::A4).unwrap();
        assert_eq!((first.offset, second.offset, third.offset), (0, 16, 20));
    }

    #[test]
    fn exhausted_allocation_leaves_cursor_unchanged_and_records_demand() {
        let cursor = ArenaCursor::new(32);
        cursor.alloc(20, ArenaAlign::A4).unwrap();
        assert_eq!(
            cursor.alloc(16, ArenaAlign::A4),
            Err(ArenaError::Exhausted {
                requested: 16,
                capacity: 32
            })
        );
        assert_eq!(cursor.alloc(12, ArenaAlign::A4).unwrap().offset, 20);
        assert_eq!(cursor.high_water(), 36);
    }

    #[test]
    fn zero_length_is_rejected() {
        assert_eq!(
            ArenaCursor::new(8).alloc(0, ArenaAlign::A4),
            Err(ArenaError::ZeroLength)
        );
    }

    #[test]
    fn reset_rewinds_cursor() {
        let cursor = ArenaCursor::new(16);
        cursor.alloc(16, ArenaAlign::A4).unwrap();
        cursor.reset();
        assert_eq!(cursor.alloc(16, ArenaAlign::A4).unwrap().offset, 0);
    }

    #[test]
    fn concurrent_allocations_never_overlap() {
        const THREADS: u32 = 8;
        const PER_THREAD: u32 = 500;
        const SIZE: u32 = 16;
        let cursor = ArenaCursor::new(THREADS * PER_THREAD * SIZE);
        let mut offsets: Vec<u32> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        (0..PER_THREAD)
                            .map(|_| cursor.alloc(SIZE, ArenaAlign::A16).unwrap().offset)
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|worker| worker.join().unwrap())
                .collect()
        });
        offsets.sort_unstable();
        assert!(offsets.windows(2).all(|pair| pair[1] - pair[0] >= SIZE));
        assert_eq!(
            offsets.len(),
            usize::try_from(THREADS * PER_THREAD).unwrap()
        );
    }

    #[test]
    fn empty_ring_is_rejected() {
        assert!(FrameRing::<u8>::new(Vec::new(), 16).is_none());
    }

    #[test]
    fn only_one_frame_is_open() {
        let ring = FrameRing::new(vec![0_u8, 1], 16).unwrap();
        let _frame = ring.begin(0).unwrap();
        assert_eq!(ring.begin(0).err(), Some(RingError::AlreadyOpen));
        ring.close();
        assert_eq!(*ring.begin(0).unwrap().resource, 1);
    }

    #[test]
    fn slots_rotate_and_cursor_resets() {
        let ring = FrameRing::new(vec![0_u8, 1], 16).unwrap();
        let first = ring.begin(0).unwrap();
        first.cursor.alloc(8, ArenaAlign::A4).unwrap();
        ring.close();
        drop(first);
        ring.begin(0).unwrap();
        ring.close();
        let again = ring.begin(0).unwrap();
        assert_eq!(*again.resource, 0);
        assert_eq!(again.cursor.alloc(4, ArenaAlign::A4).unwrap().offset, 0);
    }

    #[test]
    fn live_frame_blocks_slot_reuse_after_close() {
        let ring = FrameRing::new(vec![0_u8], 16).unwrap();
        let frame = ring.begin(0).unwrap();
        assert_eq!(frame.cursor.alloc(8, ArenaAlign::A4).unwrap().offset, 0);
        ring.close();
        // The frame is still alive and allocatable, so wrapping to its only slot must not
        // reset the cursor and hand out overlapping ranges.
        assert_eq!(ring.begin(0).err(), Some(RingError::Pending));
        assert_eq!(frame.cursor.alloc(8, ArenaAlign::A4).unwrap().offset, 8);
        drop(frame);
        let reused = ring.begin(0).unwrap();
        assert_eq!(reused.cursor.alloc(8, ArenaAlign::A4).unwrap().offset, 0);
    }

    #[test]
    fn recycling_waits_for_pending_recording_then_timeline() {
        let ring = FrameRing::new(vec![0_u8], 16).unwrap();
        let frame = ring.begin(0).unwrap();
        let guard = frame.stamp.acquire();
        drop(frame);
        ring.close();
        assert_eq!(ring.begin(100).err(), Some(RingError::Pending));
        guard.mark(5);
        drop(guard);
        assert_eq!(ring.begin(4).err(), Some(RingError::Busy(5)));
        assert!(ring.begin(5).is_ok());
    }

    #[test]
    fn high_water_reports_largest_unmet_demand() {
        let ring = FrameRing::new(vec![0_u8], 16).unwrap();
        let frame = ring.begin(0).unwrap();
        assert!(frame.cursor.alloc(64, ArenaAlign::A4).is_err());
        assert_eq!(ring.high_water(), 64);
    }
}
