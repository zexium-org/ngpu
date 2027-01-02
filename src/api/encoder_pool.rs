//! Encoder pool and persistent binding sets: capacity shapes that keep
//! steady-state frames from reallocating recording state.
//!
//! [`EncoderPool`] hands out encoders whose recording vectors are
//! pre-reserved to the largest recording finished so far, so a frame
//! that records the same shape every time allocates nothing while
//! recording. [`BindingSet`] holds a fixed slot array plus push words
//! across frames; updating a slot and applying the set to a pass
//! allocate nothing after construction.

use super::device::Device;
use super::encoder::CommandEncoderDesc;
use super::encoder::{CommandBuffer, CommandEncoder};
use super::encoder_impl::EncoderCapacity;
use super::error::Result;
use super::resource::{AnyAccess, AnyCategory, BindlessId};
use crate::sync::MutexExt;
use crate::types::{MAX_PUSH_WORDS, PushWords};
use std::sync::{Arc, Mutex};

/// Retained-memory budget of an [`EncoderPool`], caller-specified.
///
/// How many idle encoders the pool may hold, and how many entries of
/// reservation each recording vector may keep. Usage past the
/// reservation cap still records; it just is not pre-reserved on the
/// next acquire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderPoolBudget {
    /// Idle encoders retained for reuse; `0` retains none (the pool
    /// then only carries the peak-usage reservation forward).
    pub max_retained_encoders: usize,
    /// Per-vector reservation cap, in entries. The commands vector is
    /// the one that grows with recording size; the same cap bounds
    /// the keepalive/stamp vectors.
    pub max_reserved_entries: usize,
}

/// Snapshot of an [`EncoderPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderPoolStats {
    /// Idle encoders currently retained.
    pub retained_encoders: usize,
    /// Largest command count finished through this pool; the next
    /// acquire reserves at least this many commands, capped by the
    /// budget.
    pub peak_commands: usize,
}

struct PoolInner<'d> {
    idle: Vec<CommandEncoder<'d>>,
    peak: EncoderCapacity,
}

/// Pool of command encoders with capacity reservation and reuse.
///
/// `acquire` returns a retained encoder when one is idle, otherwise a
/// fresh one; either way its recording vectors are reserved to the
/// peak usage of every recording finished through this pool (capped
/// by the budget). [`PooledEncoder::finish`] records the recording's
/// usage into that peak. Dropping a pooled encoder without finishing
/// discards its recording and returns it to the pool with its
/// capacities intact, while the retained count is under budget.
///
/// A finished encoder itself is not retained: its vectors move into
/// the [`CommandBuffer`] and on to submission. What carries over is
/// the reservation, which is the part that would otherwise
/// reallocate every frame.
pub struct EncoderPool<'d> {
    device: Device<'d>,
    budget: EncoderPoolBudget,
    inner: Arc<Mutex<PoolInner<'d>>>,
}

impl<'d> EncoderPool<'d> {
    /// Create a pool on `device` retaining at most `budget`.
    #[must_use]
    pub fn new(device: &Device<'d>, budget: EncoderPoolBudget) -> Self {
        Self {
            device: device.clone(),
            budget,
            inner: Arc::new(Mutex::new(PoolInner {
                idle: Vec::new(),
                peak: EncoderCapacity::default(),
            })),
        }
    }

    /// Check out an encoder reserved for the largest recording
    /// finished through this pool so far.
    #[must_use = "bind the encoder to a variable; dropping it returns it to the pool"]
    pub fn acquire(&self, desc: &CommandEncoderDesc<'_>) -> PooledEncoder<'d> {
        let (idle, peak) = {
            let mut inner = self.inner.lock_unpoisoned();
            (inner.idle.pop(), inner.peak)
        };
        let mut encoder = idle.unwrap_or_else(|| self.device.create_command_encoder(desc));
        encoder.reserve_capacity(peak.capped(self.budget.max_reserved_entries));
        PooledEncoder {
            encoder: std::mem::ManuallyDrop::new(encoder),
            budget: self.budget,
            inner: Arc::clone(&self.inner),
        }
    }

    #[must_use]
    /// Pool statistics snapshot.
    pub fn stats(&self) -> EncoderPoolStats {
        let inner = self.inner.lock_unpoisoned();
        EncoderPoolStats {
            retained_encoders: inner.idle.len(),
            peak_commands: inner.peak.commands,
        }
    }
}

/// Checked-out encoder; dereferences to [`CommandEncoder`] for
/// recording. [`Self::finish`] records usage into the pool peak;
/// dropping without finishing returns the encoder to the pool.
#[must_use = "recorded work is lost if the encoder is dropped without finish"]
pub struct PooledEncoder<'d> {
    /// Taken exactly once, by `finish` or by `Drop` returning it to
    /// the pool; `ManuallyDrop` keeps that move out of a `Drop` type
    /// sound without an `Option` unwrap on every deref.
    encoder: std::mem::ManuallyDrop<CommandEncoder<'d>>,
    budget: EncoderPoolBudget,
    inner: Arc<Mutex<PoolInner<'d>>>,
}

impl<'d> PooledEncoder<'d> {
    /// Commands capacity reserved on this encoder: at least the
    /// pool's peak finished command count, capped by the budget.
    #[must_use]
    pub fn reserved_commands(&self) -> usize {
        self.encoder.reserved_capacity().commands
    }

    /// Finish recording, recording this recording's usage as the
    /// pool's new peak where it exceeds the previous one. Usage is
    /// recorded whether or not finishing succeeds: the reservation
    /// describes the recording shape either way.
    ///
    /// # Errors
    /// Returns the first invalid recording detected, if any, exactly
    /// as [`CommandEncoder::finish`].
    pub fn finish(self) -> Result<CommandBuffer<'d>> {
        {
            let mut pool = self.inner.lock_unpoisoned();
            pool.peak = pool.peak.peak(self.encoder.usage_capacity());
        }
        let mut this = std::mem::ManuallyDrop::new(self);
        // `this` is never dropped, so `Drop` cannot return the
        // encoder to the pool after `finish` consumes it; the `Arc`
        // field is read out and dropped here to balance its refcount.
        // SAFETY: `this.inner` is read exactly once and `this` is
        // forgotten by `ManuallyDrop`, so it is never dropped twice.
        let inner = unsafe { std::ptr::read(&raw const this.inner) };
        drop(inner);
        // SAFETY: taken exactly once here; `this` is forgotten by
        // `ManuallyDrop`, so neither `Drop` nor a second take can
        // observe the husk.
        let encoder = unsafe { std::mem::ManuallyDrop::take(&mut this.encoder) };
        encoder.finish()
    }
}

impl<'d> std::ops::Deref for PooledEncoder<'d> {
    type Target = CommandEncoder<'d>;

    fn deref(&self) -> &CommandEncoder<'d> {
        &self.encoder
    }
}

impl<'d> std::ops::DerefMut for PooledEncoder<'d> {
    fn deref_mut(&mut self) -> &mut CommandEncoder<'d> {
        &mut self.encoder
    }
}

impl Drop for PooledEncoder<'_> {
    fn drop(&mut self) {
        // Recorded-but-unfinished work is discarded, as when dropping
        // a plain encoder; only the capacities are worth keeping.
        self.encoder.reset_for_reuse();
        // SAFETY: taken exactly once, in `Drop`; the husk is never
        // observed again because `self` is being destroyed.
        let encoder = unsafe { std::mem::ManuallyDrop::take(&mut self.encoder) };
        let mut inner = self.inner.lock_unpoisoned();
        if inner.idle.len() < self.budget.max_retained_encoders {
            inner.idle.push(encoder);
        }
    }
}

/// Persistent binding set: `N` resource slots plus push words, held
/// across frames and applied to passes with `set_binding_set`.
///
/// Slots are set and cleared individually; the dense resource list a
/// pass records is rebuilt into storage reserved once at
/// construction, so neither updating nor applying reallocates.
/// Applying records the present slots in slot order, compacted: a
/// cleared slot shifts later slots down, so the shader slot of a
/// resource is its position among present slots. Kind validation
/// happens at apply time, exactly as `set_bindings`; device and
/// frame lifetime are proven by the brand and borrow. Surface ids
/// cannot be stored here (they carry a frame borrow); bind them
/// directly on a frame encoder.
pub struct BindingSet<'d, const N: usize> {
    slots: [Option<BindlessId<'d, AnyCategory, AnyAccess>>; N],
    /// Present slots in order, capacity `N` reserved at construction.
    dense: Vec<BindlessId<'d, AnyCategory, AnyAccess>>,
    words: [u32; MAX_PUSH_WORDS],
    word_count: usize,
}

impl<'d, const N: usize> BindingSet<'d, N> {
    /// Empty set: no resources, no words. Applying it records nothing.
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: [None; N],
            dense: Vec::with_capacity(N),
            words: [0; MAX_PUSH_WORDS],
            word_count: 0,
        }
    }

    /// Set with every slot present, in order.
    #[must_use]
    pub fn from_ids(ids: [BindlessId<'d, AnyCategory, AnyAccess>; N]) -> Self {
        let mut set = Self::new();
        set.slots = ids.map(Some);
        set.rebuild_dense();
        set
    }

    /// Bind `id` at compile-time slot `SLOT`.
    ///
    /// # Panics
    /// `SLOT` is at or above `N` (const-asserted).
    pub fn set<const SLOT: usize>(&mut self, id: BindlessId<'d, AnyCategory, AnyAccess>) {
        const { assert!(SLOT < N, "binding slot out of range") };
        if let Some(slot) = self.slots.get_mut(SLOT) {
            *slot = Some(id);
        }
        self.rebuild_dense();
    }

    /// Bind `id` at runtime slot `slot`; `false` (and no change)
    /// when `slot` is out of range.
    pub fn set_at(&mut self, slot: usize, id: BindlessId<'d, AnyCategory, AnyAccess>) -> bool {
        let Some(entry) = self.slots.get_mut(slot) else {
            return false;
        };
        *entry = Some(id);
        self.rebuild_dense();
        true
    }

    /// Clear compile-time slot `SLOT`.
    ///
    /// # Panics
    /// `SLOT` is at or above `N` (const-asserted).
    pub fn clear<const SLOT: usize>(&mut self) {
        const { assert!(SLOT < N, "binding slot out of range") };
        if let Some(slot) = self.slots.get_mut(SLOT) {
            *slot = None;
        }
        self.rebuild_dense();
    }

    /// Clear runtime slot `slot`; `false` when out of range.
    pub fn clear_at(&mut self, slot: usize) -> bool {
        let Some(entry) = self.slots.get_mut(slot) else {
            return false;
        };
        *entry = None;
        self.rebuild_dense();
        true
    }

    /// Clear every slot and the words.
    pub fn clear_all(&mut self) {
        self.slots = [None; N];
        self.dense.clear();
        self.word_count = 0;
    }

    /// Replace the push words. The count is capped by [`PushWords`]
    /// at compile time.
    pub fn set_words<const W: usize>(&mut self, words: PushWords<W>) {
        if let Some(head) = self.words.get_mut(..W) {
            head.copy_from_slice(words.as_slice());
        }
        self.word_count = W;
    }

    /// Drop the push words; applying then records resources only.
    pub const fn clear_words(&mut self) {
        self.word_count = 0;
    }

    /// Id at compile-time slot `SLOT`, if present.
    ///
    /// # Panics
    /// `SLOT` is at or above `N` (const-asserted).
    #[must_use]
    pub fn get<const SLOT: usize>(&self) -> Option<BindlessId<'d, AnyCategory, AnyAccess>> {
        const { assert!(SLOT < N, "binding slot out of range") };
        self.slots.get(SLOT).copied().flatten()
    }

    /// Present resources in slot order, compacted: exactly what
    /// applying this set records.
    #[must_use]
    pub fn resources(&self) -> &[BindlessId<'d, AnyCategory, AnyAccess>] {
        &self.dense
    }

    /// Current push words: exactly what applying this set records.
    #[must_use]
    pub fn words(&self) -> &[u32] {
        self.words.get(..self.word_count).unwrap_or(&[])
    }

    /// Number of present slots.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.dense.len()
    }

    /// True when no slot is present and no words are set: applying
    /// records nothing.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.word_count == 0 && self.dense.is_empty()
    }

    /// Slot count fixed by the type.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        N
    }

    fn rebuild_dense(&mut self) {
        self.dense.clear();
        self.dense.extend(self.slots.iter().flatten());
    }
}

impl<const N: usize> Default for BindingSet<'_, N> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
