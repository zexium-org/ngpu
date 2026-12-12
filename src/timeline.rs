//! Monotonic GPU timeline values for completion tracking.
//!
//! Each standalone submission or completed frame bracket is assigned a
//! [`TimelineValue`] that the GPU signals when that work finishes.

use crate::backend::ContextHandle;

pub type TimelineValue = u64;

/// A context-qualified timeline stamp: which context's semaphore must reach `value`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Epoch {
    pub context: ContextHandle,
    pub value: TimelineValue,
}

/// Inline capacity before spilling to heap for [`SmallContextMap`].
const SMALL_CONTEXT_INLINE_CAP: usize = 4;

/// Inline storage for per-context maps keyed by opaque context handle.
///
/// Retained parcels and cross-submit sync typically touch 1–3 contexts; this avoids
/// heap allocation and SipHash overhead of `HashMap` at that scale. Spills to a `Vec`
/// when more than [`SmallContextMap::INLINE_CAP`] distinct contexts are recorded.
#[derive(Clone, PartialEq, Eq)]
pub struct SmallContextMap<T: Copy + Default> {
    inline: [(ContextHandle, T); SMALL_CONTEXT_INLINE_CAP],
    inline_len: u8,
    spill: Vec<(ContextHandle, T)>,
}

impl<T: Copy + Default> SmallContextMap<T> {
    pub const INLINE_CAP: usize = SMALL_CONTEXT_INLINE_CAP;

    pub fn new() -> Self {
        Self {
            inline: std::array::from_fn(|_| (0, T::default())),
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.spill.is_empty()
    }

    pub fn get(&self, key: ContextHandle) -> Option<T> {
        self.find(key).map(|loc| self.read(loc))
    }

    pub fn insert(&mut self, key: ContextHandle, value: T) {
        match self.find(key) {
            Some(loc) => self.write(loc, value),
            None => self.push(key, value),
        }
    }

    pub fn get_or_insert(&mut self, key: ContextHandle, default: T) -> &mut T {
        if let Some(loc) = self.find(key) {
            return self.write_ref(loc);
        }
        self.push(key, default);
        self.write_ref(self.find(key).expect("just inserted"))
    }

    pub fn get_mut(&mut self, key: ContextHandle) -> Option<&mut T> {
        self.find(key).map(|loc| self.write_ref(loc))
    }

    pub fn iter(&self) -> impl Iterator<Item = (ContextHandle, T)> + '_ {
        (0..self.inline_len as usize)
            .map(|i| self.inline[i])
            .chain(self.spill.iter().copied())
    }

    pub fn keys(&self) -> impl Iterator<Item = ContextHandle> + '_ {
        self.iter().map(|(ctx, _)| ctx)
    }

    fn find(&self, key: ContextHandle) -> Option<SlotLoc> {
        for (i, slot) in self.inline.iter().enumerate().take(self.inline_len as usize) {
            if slot.0 == key {
                return Some(SlotLoc::Inline(i));
            }
        }
        for (i, &(k, _)) in self.spill.iter().enumerate() {
            if k == key {
                return Some(SlotLoc::Spill(i));
            }
        }
        None
    }

    fn read(&self, loc: SlotLoc) -> T {
        match loc {
            SlotLoc::Inline(i) => self.inline[i].1,
            SlotLoc::Spill(i) => self.spill[i].1,
        }
    }

    fn write(&mut self, loc: SlotLoc, value: T) {
        match loc {
            SlotLoc::Inline(i) => self.inline[i].1 = value,
            SlotLoc::Spill(i) => self.spill[i].1 = value,
        }
    }

    fn write_ref(&mut self, loc: SlotLoc) -> &mut T {
        match loc {
            SlotLoc::Inline(i) => &mut self.inline[i].1,
            SlotLoc::Spill(i) => &mut self.spill[i].1,
        }
    }

    fn push(&mut self, key: ContextHandle, value: T) {
        if (self.inline_len as usize) < Self::INLINE_CAP {
            let i = self.inline_len as usize;
            self.inline[i] = (key, value);
            self.inline_len += 1;
        } else {
            self.spill.push((key, value));
        }
    }
}

impl SmallContextMap<TimelineValue> {
    pub fn mark_max(&mut self, key: ContextHandle, tv: TimelineValue) {
        let entry = self.get_or_insert(key, 0);
        *entry = (*entry).max(tv);
    }
}

impl<T: Copy + Default> Default for SmallContextMap<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Default + std::fmt::Debug> std::fmt::Debug for SmallContextMap<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

#[derive(Copy, Clone)]
enum SlotLoc {
    Inline(usize),
    Spill(usize),
}
