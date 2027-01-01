use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;

use super::{Access, Stage, Usage};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarrierViolationKind {
    /// Use after a pending write without a barrier.
    PendingWrite,
    /// Write after a pending read without a barrier.
    PendingReadBlocksWrite,
    /// Use differing from synced use, either writing, without a barrier.
    SyncedMismatch,
    /// Read use whose resting layout differs from the prior read use
    /// (sampled/storage/copy/depth/present), without a barrier.
    LayoutMismatch,
    /// Barrier `before` mismatches prior use (required to match when prior
    /// or `after` writes).
    BarrierBeforeMismatch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarrierViolation<K> {
    pub resource: K,
    pub kind: BarrierViolationKind,
    /// Expected (prior) use; `None` if unrecorded.
    pub expected: Option<Usage>,
    /// Actual use (barrier `before` for barrier violations).
    pub actual: Usage,
}

impl<K: fmt::Debug> fmt::Display for BarrierViolation<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "barrier violation on {:?}: {:?}, expected {:?}, got {:?}",
            self.resource, self.kind, self.expected, self.actual
        )
    }
}

impl<K: fmt::Debug> std::error::Error for BarrierViolation<K> {}

#[derive(Debug, Clone, Copy, Default)]
struct TrackedUse {
    /// Use synced by barrier/submit boundary; basis for the next use.
    synced: Option<Usage>,
    /// Unsynced use since the last barrier.
    pending: Option<Usage>,
    /// Epoch in which this entry was last added to the touched list.
    touched_epoch: u64,
    /// Transaction that already recorded this entry in the undo log.
    undo_txn: u64,
}

/// Resting-layout class of a read use. Backends rest textures in a distinct
/// layout per read kind (DX12 SRV/UAV/`COPY_SOURCE`/depth-read/present,
/// Vulkan equivalents), so a read->read kind change still needs a layout
/// transition even though no data hazard exists. Priority mirrors the
/// backend layout selection: present, depth attachment, pure storage,
/// copy without sampled, else sampled (mixed sampled/storage and
/// sampled/copy reads rest sampled).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadLayout {
    Present,
    DepthRead,
    Storage,
    Copy,
    Sampled,
}

fn read_layout(usage: Usage) -> ReadLayout {
    let resolved = usage.resolved(true);
    if resolved.stage.contains(Stage::PRESENT) {
        return ReadLayout::Present;
    }
    let kind = resolved.kind();
    if kind.contains(Access::ATTACHMENT)
        && resolved.stage.contains(Stage::DEPTH_STENCIL)
        && !resolved.stage.contains(Stage::COLOR_OUTPUT)
    {
        return ReadLayout::DepthRead;
    }
    if kind == Access::STORAGE {
        return ReadLayout::Storage;
    }
    if kind.contains(Access::COPY) && !kind.contains(Access::SAMPLED) {
        return ReadLayout::Copy;
    }
    ReadLayout::Sampled
}

/// Whether two read uses can follow each other without a layout
/// transition. Depth-read and sampled are compatible: a depth attachment
/// has no sampled binding, so a declared sampled read of it is sync-only
/// and backends keep the resource in its depth-read layout (their
/// depth-attachment barrier is a no-op). Every other class change rests
/// the texture in a different layout and needs a barrier.
fn read_layouts_compatible(before: Usage, after: Usage) -> bool {
    let (before, after) = (read_layout(before), read_layout(after));
    before == after
        || matches!(
            (before, after),
            (ReadLayout::DepthRead, ReadLayout::Sampled)
                | (ReadLayout::Sampled, ReadLayout::DepthRead)
        )
}

/// Per-resource usage tracking.
///
/// Pending write blocks any next use; pending read blocks writes and reads
/// resting in a different layout; differing use blocks if either writes or
/// the read layout changes. Barrier `before` must match prior use only when
/// prior or `after` writes.
///
/// Cost is proportional to the resources a submission touches, never to the
/// total tracked: mutations append first-touch entries to `touched` (epoch
/// stamp dedupes), so [`Self::submit_boundary`] drains only those, and a
/// transaction records prior state in an undo log instead of cloning the
/// whole map for rollback. (`Clone` exists for the mock backend's barrier
/// snapshot; the submit path must use the transaction, not a clone.)
#[derive(Debug, Clone)]
pub struct UsageTracker<K> {
    entries: HashMap<K, TrackedUse>,
    /// Resources mutated since the last submit boundary, each once per epoch.
    touched: Vec<K>,
    epoch: u64,
    /// Prior state of entries first mutated in the open transaction;
    /// `None` means the entry did not exist. Applied in reverse on rollback,
    /// so a forget/re-add pair may record the same resource twice.
    undo: Vec<(K, Option<TrackedUse>)>,
    /// Open transaction id; 0 when none. Ids start at 1.
    txn: u64,
    next_txn: u64,
}

/// Rollback point from [`UsageTracker::begin_transaction`].
#[derive(Debug, Clone, Copy)]
pub struct UsageTrackerCheckpoint {
    touched_len: usize,
    undo_len: usize,
    txn: u64,
}

impl<K> Default for UsageTracker<K> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            touched: Vec::new(),
            epoch: 1,
            undo: Vec::new(),
            txn: 0,
            next_txn: 1,
        }
    }
}

impl<K: Eq + Hash + Clone> UsageTracker<K> {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Open a transaction: mutations record undo entries until
    /// [`Self::commit_transaction`] or [`Self::rollback_transaction`].
    /// Transactions do not nest (the submit path holds the tracker lock).
    pub fn begin_transaction(&mut self) -> UsageTrackerCheckpoint {
        debug_assert_eq!(self.txn, 0, "usage tracker transactions do not nest");
        self.txn = self.next_txn;
        self.next_txn = self.next_txn.wrapping_add(1).max(1);
        UsageTrackerCheckpoint {
            touched_len: self.touched.len(),
            undo_len: self.undo.len(),
            txn: self.txn,
        }
    }

    /// Keep the transaction's mutations; drops its undo log.
    pub fn commit_transaction(&mut self, checkpoint: UsageTrackerCheckpoint) {
        debug_assert_eq!(self.txn, checkpoint.txn);
        self.undo.truncate(checkpoint.undo_len);
        self.txn = 0;
    }

    /// Restore the state at `checkpoint` in O(resources touched since).
    /// Roll back before [`Self::submit_boundary`]: the boundary drains the
    /// touched list the checkpoint indexes into.
    pub fn rollback_transaction(&mut self, checkpoint: UsageTrackerCheckpoint) {
        debug_assert_eq!(self.txn, checkpoint.txn);
        debug_assert!(self.touched.len() >= checkpoint.touched_len);
        while self.undo.len() > checkpoint.undo_len {
            let Some((resource, prior)) = self.undo.pop() else {
                break;
            };
            match prior {
                Some(prior) => {
                    self.entries.insert(resource, prior);
                }
                None => {
                    self.entries.remove(&resource);
                }
            }
        }
        self.touched.truncate(checkpoint.touched_len);
        // Restored entries carry pre-transaction stamps; a fresh epoch makes
        // the next mutation re-append them to `touched`.
        self.epoch = self.epoch.wrapping_add(1).max(1);
        self.txn = 0;
    }

    /// Entry for `resource`, created if absent; records touched/undo state.
    fn entry_mut(&mut self, resource: &K) -> &mut TrackedUse {
        let epoch = self.epoch;
        let txn = self.txn;
        match self.entries.entry(resource.clone()) {
            std::collections::hash_map::Entry::Occupied(entry) => {
                let entry = entry.into_mut();
                if txn != 0 && entry.undo_txn != txn {
                    entry.undo_txn = txn;
                    self.undo.push((resource.clone(), Some(*entry)));
                }
                if entry.touched_epoch != epoch {
                    entry.touched_epoch = epoch;
                    self.touched.push(resource.clone());
                }
                entry
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                if txn != 0 {
                    self.undo.push((resource.clone(), None));
                }
                self.touched.push(resource.clone());
                entry.insert(TrackedUse {
                    touched_epoch: epoch,
                    undo_txn: txn,
                    ..TrackedUse::default()
                })
            }
        }
    }

    /// Synced use, if recorded.
    #[cfg_attr(
        not(any(test, feature = "mock")),
        expect(dead_code, reason = "diagnostics, mock backend, and tests")
    )]
    #[must_use]
    pub fn synced_usage(&self, resource: &K) -> Option<Usage> {
        self.entries.get(resource).and_then(|entry| entry.synced)
    }

    /// Pending use, if recorded.
    #[cfg_attr(
        not(any(test, feature = "mock")),
        expect(dead_code, reason = "diagnostics, mock backend, and tests")
    )]
    #[must_use]
    pub fn pending_usage(&self, resource: &K) -> Option<Usage> {
        self.entries.get(resource).and_then(|entry| entry.pending)
    }

    /// Check `usage` is allowed without a barrier; record it as pending.
    ///
    /// # Errors
    /// Violation if a barrier is required; state unchanged.
    pub fn check_use(&mut self, resource: K, usage: Usage) -> Result<(), BarrierViolation<K>> {
        let entry = self.entry_mut(&resource);
        if let Some(pending) = entry.pending {
            if pending.writes() {
                return Err(BarrierViolation {
                    resource,
                    kind: BarrierViolationKind::PendingWrite,
                    expected: Some(pending),
                    actual: usage,
                });
            }
            if usage.writes() {
                return Err(BarrierViolation {
                    resource,
                    kind: BarrierViolationKind::PendingReadBlocksWrite,
                    expected: Some(pending),
                    actual: usage,
                });
            }
            if !read_layouts_compatible(pending, usage) {
                return Err(BarrierViolation {
                    resource,
                    kind: BarrierViolationKind::LayoutMismatch,
                    expected: Some(pending),
                    actual: usage,
                });
            }
            entry.pending = Some(pending.union(usage));
            return Ok(());
        }
        if let Some(synced) = entry.synced
            && synced != usage
        {
            let kind = if synced.writes() || usage.writes() {
                Some(BarrierViolationKind::SyncedMismatch)
            } else if !read_layouts_compatible(synced, usage) {
                Some(BarrierViolationKind::LayoutMismatch)
            } else {
                None
            };
            if let Some(kind) = kind {
                return Err(BarrierViolation {
                    resource,
                    kind,
                    expected: Some(synced),
                    actual: usage,
                });
            }
        }
        entry.pending = Some(usage);
        Ok(())
    }

    /// Check explicit barrier and advance synced use to `after` even on
    /// violation (the barrier still executes).
    ///
    /// # Errors
    /// `before` mismatch where matching is required.
    pub fn check_barrier(
        &mut self,
        resource: K,
        before: Usage,
        after: Usage,
    ) -> Result<(), BarrierViolation<K>> {
        let entry = self.entry_mut(&resource);
        let previous = entry.pending.or(entry.synced);
        let outcome = match previous {
            // Initial-state side: the resource may rest in any prior state
            // (fresh, host-written, or used through another context whose
            // tracker this one cannot see); backends transition from the
            // layout they actually track.
            _ if before == Usage::PRESENT_READ => Ok(()),
            Some(previous) if (previous.writes() || after.writes()) && before != previous => {
                Err(BarrierViolation {
                    resource,
                    kind: BarrierViolationKind::BarrierBeforeMismatch,
                    expected: Some(previous),
                    actual: before,
                })
            }
            _ => Ok(()),
        };
        entry.synced = Some(after);
        entry.pending = None;
        outcome
    }

    /// Barrier needed before `usage`, if any; state unchanged. Feeding it
    /// to [`Self::check_barrier`] then [`Self::check_use`] always succeeds.
    #[must_use]
    pub fn needed_barrier(&self, resource: &K, usage: Usage) -> Option<(Usage, Usage)> {
        // Untracked (fresh, or forgotten after a host write): a declared
        // write still needs a transition out of the initial state. DX12
        // storage buffers rest in COMMON, where UAV writes are invalid and
        // WARP drops them silently; Vulkan images rest in UNDEFINED.
        // `PRESENT_READ` is the initial-state side (no sync, common access).
        // Reads need none: COMMON promotes to shader-resource/copy reads,
        // and a host write's own post-copy barrier already made it visible.
        let Some(entry) = self.entries.get(resource) else {
            return usage.writes().then_some((Usage::PRESENT_READ, usage));
        };
        if let Some(pending) = entry.pending {
            if pending.writes() || usage.writes() || !read_layouts_compatible(pending, usage) {
                return Some((pending, usage));
            }
            return None;
        }
        let Some(synced) = entry.synced else {
            return usage.writes().then_some((Usage::PRESENT_READ, usage));
        };
        if synced != usage
            && (synced.writes() || usage.writes() || !read_layouts_compatible(synced, usage))
        {
            return Some((synced, usage));
        }
        None
    }

    /// Record an implicit-sync use (copy etc.) as synced and pending.
    pub fn record_implicit_use(&mut self, resource: &K, usage: Usage) {
        let entry = self.entry_mut(resource);
        entry.synced = Some(usage);
        entry.pending = Some(usage);
    }

    /// Submit boundary: pending becomes synced (synced use retained).
    /// Drains the touched list only: O(resources touched since the last
    /// boundary), not O(all tracked).
    pub fn submit_boundary(&mut self) {
        for resource in self.touched.drain(..) {
            if let Some(entry) = self.entries.get_mut(&resource)
                && let Some(pending) = entry.pending.take()
            {
                entry.synced = Some(pending);
            }
        }
        self.epoch = self.epoch.wrapping_add(1).max(1);
    }

    /// Forget a resource (after host write or destruction).
    pub fn forget(&mut self, resource: &K) {
        if self.txn != 0
            && let Some(entry) = self.entries.get(resource)
            && entry.undo_txn != self.txn
        {
            let prior = *entry;
            self.undo.push((resource.clone(), Some(prior)));
        }
        self.entries.remove(resource);
    }

    #[cfg_attr(not(test), expect(dead_code, reason = "diagnostics and tests"))]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[expect(dead_code, reason = "diagnostics and tests; pairs with `len`")]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
