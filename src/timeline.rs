//! Monotonic GPU timeline values for completion tracking.

use crate::api::brand::Brand;
use crate::backend::ContextHandle;

pub type TimelineValue = u64;

/// Timeline value for submission-completion checks. The brand
/// proves which queue issued it; `context_id` only attributes the
/// value internally and is never compared at the API boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[must_use = "keep the index to wait for completion, or discard it explicitly"]
pub struct SubmissionIndex<'d> {
    value: TimelineValue,
    context_id: u64,
    _brand: Brand<'d>,
}

impl SubmissionIndex<'_> {
    pub(crate) const fn new(context_id: u64, value: TimelineValue) -> Self {
        Self {
            value,
            context_id,
            _brand: Brand::new(),
        }
    }

    pub(crate) const fn rebrand<'e>(self) -> SubmissionIndex<'e> {
        SubmissionIndex::new(self.context_id, self.value)
    }

    pub(crate) const fn value(self) -> TimelineValue {
        self.value
    }
}

/// A context-qualified timeline stamp: which context's semaphore must reach `value`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Epoch {
    pub context: ContextHandle,
    pub value: TimelineValue,
}

#[cfg(any(feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
const SMALL_CONTEXT_INLINE_CAP: usize = 4;

/// Inline per-context storage (typically 1-3 contexts); spills to `Vec`.
#[cfg(any(feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
#[derive(Clone, PartialEq, Eq)]
pub struct SmallContextMap<T: Copy + Default> {
    inline: [(ContextHandle, T); SMALL_CONTEXT_INLINE_CAP],
    inline_len: u8,
    spill: Vec<(ContextHandle, T)>,
}

#[cfg(any(feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
impl<T: Copy + Default> SmallContextMap<T> {
    pub fn new() -> Self {
        Self {
            inline: std::array::from_fn(|_| (ContextHandle::from_raw(1), T::default())),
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

#[cfg(any(feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
impl SmallContextMap<TimelineValue> {
    pub fn mark_max(&mut self, key: ContextHandle, tv: TimelineValue) {
        match self.get_mut(key) {
            Some(value) => *value = (*value).max(tv),
            None => self.push(key, tv),
        }
    }
}

#[cfg(any(feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
impl<T: Copy + Default> Default for SmallContextMap<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(any(feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
impl<T: Copy + Default + std::fmt::Debug> std::fmt::Debug for SmallContextMap<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}
