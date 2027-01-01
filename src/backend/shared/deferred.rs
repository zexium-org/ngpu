//! Deferred-retirement queues, drained once GPU work retires.
//!
//! Both queues are epoch-bucketed so draining costs `O(retired)` amortized,
//! never `O(pending)`: an entry is touched once when queued and once when
//! its epoch retires, however often drains run in between.

use std::collections::{BTreeMap, HashMap};
use std::hash::Hash;

/// Single-timeline deferred queue: values tagged with the timeline epoch
/// that must retire before they may drop. Backs the per-context (and
/// Metal device) `DeletionQueue`s.
///
/// Entries bucket by epoch, so push order need not be epoch order (a
/// resource last used long ago queues behind one used recently) and a
/// not-yet-retired epoch never blocks retired entries behind it.
pub struct DeferredQueue<K, V> {
    buckets: BTreeMap<K, Vec<V>>,
    len: usize,
}

impl<K, V> Default for DeferredQueue<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> DeferredQueue<K, V> {
    pub const fn new() -> Self {
        Self {
            buckets: BTreeMap::new(),
            len: 0,
        }
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub fn flush_all(&mut self) -> Vec<V> {
        self.len = 0;
        std::mem::take(&mut self.buckets)
            .into_values()
            .flatten()
            .collect()
    }
}

impl<K: Ord, V> DeferredQueue<K, V> {
    pub fn push(&mut self, key: K, value: V) {
        self.buckets.entry(key).or_default().push(value);
        self.len += 1;
    }

    /// Take every value whose epoch is `<= threshold`. Each bucket is
    /// visited once over the queue's lifetime; a drain that retires
    /// nothing only inspects the smallest pending epoch.
    pub fn drain_up_to(&mut self, threshold: &K) -> Vec<V> {
        let mut drained = Vec::new();
        while self
            .buckets
            .first_key_value()
            .is_some_and(|(key, _)| *key <= *threshold)
        {
            let Some((_, values)) = self.buckets.pop_first() else {
                break;
            };
            self.len -= values.len();
            drained.extend(values);
        }
        drained
    }
}

struct RequirementEntry<C, V> {
    requirements: Vec<(C, u64)>,
    /// Requirements not yet observed retired. Decremented exactly once
    /// per requirement, when its epoch bucket drains.
    remaining: usize,
    value: V,
}

/// Multi-context deferred queue: values gated on a set of
/// `(context, seq)` requirements, retired against a per-context
/// completed-value snapshot. Backs bindless slot reclamation and the
/// device deletion queues.
///
/// Each requirement registers the entry in that context's epoch bucket;
/// draining pops buckets at or below the snapshot value and decrements
/// the entry's remaining counter, releasing it at zero. Total drain
/// work over the queue's lifetime is `O(requirements + retired)`, plus
/// `O(contexts with pending entries)` per drain to consult the
/// snapshot. A context missing from the snapshot counts as retired
/// (it was destroyed); callers must therefore snapshot every live
/// context, never a partial view.
pub struct RequirementQueue<C, V> {
    entries: Vec<Option<RequirementEntry<C, V>>>,
    free_ids: Vec<usize>,
    buckets: HashMap<C, BTreeMap<u64, Vec<usize>>>,
    /// Entries queued with no requirements.
    empty_ids: Vec<usize>,
    /// Empty-requirement entries wait until no context is live (DX12
    /// device deletions, whose snapshots may miss referencing contexts)
    /// instead of retiring immediately (slot reclamation, where empty
    /// means no context could reference the slot).
    empty_waits_for_no_contexts: bool,
    len: usize,
}

impl<C, V> RequirementQueue<C, V> {
    pub fn new(empty_waits_for_no_contexts: bool) -> Self {
        Self {
            entries: Vec::new(),
            free_ids: Vec::new(),
            buckets: HashMap::new(),
            empty_ids: Vec::new(),
            empty_waits_for_no_contexts,
            len: 0,
        }
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    /// Take every entry, retired or not. Teardown only: scans the slab,
    /// whose capacity is bounded by the peak pending count.
    pub fn drain_everything(&mut self) -> Vec<(Vec<(C, u64)>, V)> {
        self.buckets.clear();
        self.empty_ids.clear();
        self.free_ids.clear();
        self.len = 0;
        self.entries
            .drain(..)
            .flatten()
            .map(|entry| (entry.requirements, entry.value))
            .collect()
    }
}

impl<C: Copy + Eq + Hash, V> RequirementQueue<C, V> {
    pub fn push(&mut self, requirements: Vec<(C, u64)>, value: V) {
        let id = if let Some(id) = self.free_ids.pop() {
            id
        } else {
            self.entries.push(None);
            self.entries.len() - 1
        };
        if requirements.is_empty() {
            self.empty_ids.push(id);
        } else {
            for &(ctx, seq) in &requirements {
                self.buckets
                    .entry(ctx)
                    .or_default()
                    .entry(seq)
                    .or_default()
                    .push(id);
            }
        }
        if let Some(slot) = self.entries.get_mut(id) {
            *slot = Some(RequirementEntry {
                remaining: requirements.len(),
                requirements,
                value,
            });
        }
        self.len += 1;
    }

    /// Take every entry whose requirements have all retired in
    /// `completed`. Released entries come out in bucket order, not
    /// queue order; entries are independent retirements, so callers
    /// must not rely on relative order.
    pub fn drain_ready(&mut self, completed: &HashMap<C, u64>) -> Vec<(Vec<(C, u64)>, V)> {
        let mut ready = Vec::new();
        if !self.empty_ids.is_empty() && (!self.empty_waits_for_no_contexts || completed.is_empty())
        {
            for id in std::mem::take(&mut self.empty_ids) {
                if let Some(entry) = self.entries.get_mut(id).and_then(Option::take) {
                    self.free_ids.push(id);
                    self.len -= 1;
                    ready.push((entry.requirements, entry.value));
                }
            }
        }
        // Contexts whose buckets emptied, removed after the scan so the
        // per-drain context walk stays proportional to contexts that
        // still have pending entries. Field-disjoint borrows: buckets
        // iterate while entries/free_ids/len update in place.
        let mut emptied_contexts = Vec::new();
        for (ctx, epochs) in &mut self.buckets {
            // Missing from the snapshot: context destroyed, fully retired.
            let threshold = completed.get(ctx).copied().unwrap_or(u64::MAX);
            while epochs
                .first_key_value()
                .is_some_and(|(seq, _)| *seq <= threshold)
            {
                let Some((_, ids)) = epochs.pop_first() else {
                    break;
                };
                for id in ids {
                    let Some(entry) = self.entries.get_mut(id).and_then(Option::as_mut) else {
                        continue;
                    };
                    entry.remaining -= 1;
                    if entry.remaining == 0
                        && let Some(entry) = self.entries.get_mut(id).and_then(Option::take)
                    {
                        self.free_ids.push(id);
                        self.len -= 1;
                        ready.push((entry.requirements, entry.value));
                    }
                }
            }
            if epochs.is_empty() {
                emptied_contexts.push(*ctx);
            }
        }
        for ctx in emptied_contexts {
            self.buckets.remove(&ctx);
        }
        ready
    }
}
