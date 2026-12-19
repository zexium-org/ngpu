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
#[cfg_attr(
    not(feature = "gpu"),
    expect(dead_code, reason = "used by GPU backends")
)]
const SMALL_CONTEXT_INLINE_CAP: usize = 4;

/// Inline storage for per-context maps keyed by opaque context handle.
///
/// Cross-submit sync typically touches 1–3 contexts; this avoids
/// heap allocation and `SipHash` overhead of `HashMap` at that scale. Spills to a `Vec`
/// when more than `SMALL_CONTEXT_INLINE_CAP` distinct contexts are recorded.
#[derive(Clone, PartialEq, Eq)]
#[cfg_attr(
    not(feature = "gpu"),
    expect(dead_code, reason = "used by GPU backends")
)]
pub struct SmallContextMap<T: Copy + Default> {
    inline: [(ContextHandle, T); SMALL_CONTEXT_INLINE_CAP],
    inline_len: u8,
    spill: Vec<(ContextHandle, T)>,
}

#[cfg_attr(
    not(feature = "gpu"),
    expect(dead_code, reason = "used by GPU backends")
)]
impl<T: Copy + Default> SmallContextMap<T> {
    pub fn new() -> Self {
        Self {
            inline: std::array::from_fn(|_| (0, T::default())),
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    pub fn get_mut(&mut self, key: ContextHandle) -> Option<&mut T> {
        self.inline
            .iter_mut()
            .take(usize::from(self.inline_len))
            .chain(self.spill.iter_mut())
            .find(|(ctx, _)| *ctx == key)
            .map(|(_, value)| value)
    }

    pub fn iter(&self) -> impl Iterator<Item = (ContextHandle, T)> + '_ {
        self.inline
            .iter()
            .take(usize::from(self.inline_len))
            .chain(&self.spill)
            .copied()
    }

    fn push(&mut self, key: ContextHandle, value: T) {
        if let Some(slot) = self.inline.get_mut(usize::from(self.inline_len)) {
            *slot = (key, value);
            self.inline_len += 1;
        } else {
            self.spill.push((key, value));
        }
    }
}

#[cfg_attr(
    not(feature = "gpu"),
    expect(dead_code, reason = "used by GPU backends")
)]
impl SmallContextMap<TimelineValue> {
    pub fn mark_max(&mut self, key: ContextHandle, tv: TimelineValue) {
        match self.get_mut(key) {
            Some(value) => *value = (*value).max(tv),
            None => self.push(key, tv),
        }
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
