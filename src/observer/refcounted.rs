use std::collections::HashMap;
use std::hash::Hash;

/// Refcounted unique set, dense slice; only 0<->1 transitions mutate it.
#[derive(Debug, Clone)]
pub struct RefCountedSet<T> {
    /// Maps each unique item to `(refcount, dense_index)`.
    index: HashMap<T, (u32, usize)>,
    dense: Vec<T>,
}

impl<T: Eq + Hash + Copy> Default for RefCountedSet<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Eq + Hash + Copy> RefCountedSet<T> {
    pub(crate) fn new() -> Self {
        Self {
            index: HashMap::new(),
            dense: Vec::new(),
        }
    }

    /// Add one reference to `item`. Returns `true` iff `item` was newly added to `as_slice()`.
    pub(crate) fn insert(&mut self, item: T) -> bool {
        if let Some((count, _)) = self.index.get_mut(&item) {
            *count = count.saturating_add(1);
            return false;
        }
        let dense_idx = self.dense.len();
        self.dense.push(item);
        self.index.insert(item, (1, dense_idx));
        true
    }

    /// Release one reference to `item`. Returns `true` iff the last reference was removed.
    pub(crate) fn remove(&mut self, item: T) -> bool {
        let Some((count, dense_idx)) = self.index.get_mut(&item) else {
            return false;
        };
        if *count > 1 {
            *count -= 1;
            return false;
        }
        let removed_idx = *dense_idx;
        self.index.remove(&item);
        self.dense.swap_remove(removed_idx);
        if let Some(&moved) = self.dense.get(removed_idx)
            && let Some((_, moved_idx)) = self.index.get_mut(&moved)
        {
            *moved_idx = removed_idx;
        }
        true
    }

    /// Replace one reference to `old` with `new`. Returns `true` iff `as_slice()` changed.
    pub(crate) fn replace(&mut self, old: Option<T>, new: Option<T>) -> bool {
        if old == new {
            return false;
        }
        let mut changed = false;
        if let Some(prev) = old {
            changed |= self.remove(prev);
        }
        if let Some(next) = new {
            changed |= self.insert(next);
        }
        changed
    }

    /// Contiguous unique items currently held with `refcount >= 1`.
    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        &self.dense
    }

    #[cfg(test)]
    pub(crate) const fn len(&self) -> usize {
        self.dense.len()
    }
}
