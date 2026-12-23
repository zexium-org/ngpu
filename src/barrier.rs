//! Barrier vocabulary and usage tracker, shared by API and backends.
//!
//! [`Usage`] is direction+kind ([`Access`]) with pipeline [`Stage`];
//! kind-less legacy forms are completed by [`Usage::resolved`], and
//! backends decide layout/access from the resolved kind bits.

use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;

bitflags::bitflags! {
    /// Barrier access: direction bits plus kind bits. Legacy `Read`/`Write`
    /// are direction-only (`Write` includes read); kind is resolved later.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct Access: u32 {
        const READ = 1 << 0;
        const WRITE = 1 << 1;
        /// Sampled texture read.
        const SAMPLED = 1 << 2;
        /// Storage (UAV/SSBO) access.
        const STORAGE = 1 << 3;
        /// Render attachment access.
        const ATTACHMENT = 1 << 4;
        /// Copy source/destination.
        const COPY = 1 << 5;
        /// Uniform (constant buffer) read.
        const UNIFORM = 1 << 6;
        /// Indirect-argument read.
        const INDIRECT = 1 << 7;
        /// Vertex-buffer read.
        const VERTEX_FETCH = 1 << 8;
        /// Index-buffer read.
        const INDEX_FETCH = 1 << 9;

        /// Legacy: read only, kind unspecified.
        const Read = Self::READ.bits();
        /// Legacy: includes write, kind unspecified.
        const Write = Self::READ.bits() | Self::WRITE.bits();

        const DIRECTION = Self::READ.bits() | Self::WRITE.bits();
        const KIND = Self::SAMPLED.bits()
            | Self::STORAGE.bits()
            | Self::ATTACHMENT.bits()
            | Self::COPY.bits()
            | Self::UNIFORM.bits()
            | Self::INDIRECT.bits()
            | Self::VERTEX_FETCH.bits()
            | Self::INDEX_FETCH.bits();
    }
}

bitflags::bitflags! {
    /// Pipeline stages; legacy `Compute`/`Transfer`/`Render` are stage sets.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct Stage: u32 {
        const COMPUTE = 1 << 0;
        const TRANSFER = 1 << 1;
        const VERTEX = 1 << 2;
        const FRAGMENT = 1 << 3;
        const MESH = 1 << 4;
        const RAY_TRACING = 1 << 5;
        /// Indirect-argument read stage.
        const INDIRECT = 1 << 6;
        const VERTEX_INPUT = 1 << 7;
        const COLOR_OUTPUT = 1 << 8;
        const DEPTH_STENCIL = 1 << 9;
        const PRESENT = 1 << 10;
        const ACCEL_BUILD = 1 << 11;

        /// Legacy: compute family (includes RT and indirect).
        const Compute = Self::COMPUTE.bits() | Self::RAY_TRACING.bits() | Self::INDIRECT.bits();
        /// Legacy: copy.
        const Transfer = Self::TRANSFER.bits();
        /// Legacy: all render stages.
        const Render = Self::VERTEX.bits()
            | Self::FRAGMENT.bits()
            | Self::MESH.bits()
            | Self::VERTEX_INPUT.bits()
            | Self::COLOR_OUTPUT.bits()
            | Self::DEPTH_STENCIL.bits();

        const SHADER = Self::COMPUTE.bits()
            | Self::VERTEX.bits()
            | Self::FRAGMENT.bits()
            | Self::MESH.bits()
            | Self::RAY_TRACING.bits();
    }
}

/// One side of a barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Usage {
    pub access: Access,
    pub stage: Stage,
}

impl Usage {
    pub const COMPUTE_STORAGE_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::STORAGE),
        stage: Stage::COMPUTE,
    };
    pub const COMPUTE_STORAGE_READ: Self = Self {
        access: Access::READ.union(Access::STORAGE),
        stage: Stage::COMPUTE,
    };
    pub const COMPUTE_SAMPLED_READ: Self = Self {
        access: Access::READ.union(Access::SAMPLED),
        stage: Stage::COMPUTE,
    };
    pub const FRAGMENT_SAMPLED_READ: Self = Self {
        access: Access::READ.union(Access::SAMPLED),
        stage: Stage::FRAGMENT,
    };
    pub const FRAGMENT_STORAGE_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::STORAGE),
        stage: Stage::FRAGMENT,
    };
    pub const VERTEX_STORAGE_READ: Self = Self {
        access: Access::READ.union(Access::STORAGE),
        stage: Stage::VERTEX,
    };
    pub const INDIRECT_READ: Self = Self {
        access: Access::READ.union(Access::INDIRECT),
        stage: Stage::INDIRECT,
    };
    pub const VERTEX_FETCH: Self = Self {
        access: Access::READ.union(Access::VERTEX_FETCH),
        stage: Stage::VERTEX_INPUT,
    };
    pub const INDEX_FETCH: Self = Self {
        access: Access::READ.union(Access::INDEX_FETCH),
        stage: Stage::VERTEX_INPUT,
    };
    pub const COPY_READ: Self = Self {
        access: Access::READ.union(Access::COPY),
        stage: Stage::TRANSFER,
    };
    pub const COPY_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::COPY),
        stage: Stage::TRANSFER,
    };
    pub const COLOR_ATTACHMENT_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::ATTACHMENT),
        stage: Stage::COLOR_OUTPUT,
    };
    /// Depth write (clear, or depth-writing draw).
    pub const DEPTH_ATTACHMENT_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::ATTACHMENT),
        stage: Stage::DEPTH_STENCIL,
    };
    /// Depth read only (load + depth test).
    pub const DEPTH_ATTACHMENT_READ: Self = Self {
        access: Access::READ.union(Access::ATTACHMENT),
        stage: Stage::DEPTH_STENCIL,
    };
    pub const PRESENT_READ: Self = Self {
        access: Access::READ.union(Access::SAMPLED),
        stage: Stage::PRESENT,
    };

    #[must_use]
    pub const fn writes(self) -> bool {
        self.access.contains(Access::WRITE)
    }

    /// Kind bits only.
    #[must_use]
    pub fn kind(self) -> Access {
        self.access & Access::KIND
    }

    /// Fill unspecified kind from resource type and stage.
    ///
    /// Transfer->`COPY`, indirect->`INDIRECT`, vertex-input->
    /// `VERTEX_FETCH|INDEX_FETCH`, texture attachment write->`ATTACHMENT`,
    /// render/present read->`SAMPLED`, compute read->`SAMPLED|STORAGE`,
    /// shader write->`STORAGE`, buffer read->`STORAGE|UNIFORM`. Idempotent.
    #[must_use]
    pub fn resolved(self, is_texture: bool) -> Self {
        if !self.kind().is_empty() {
            return self;
        }
        // Legacy aliases are stage sets, so union all matching rules; else-if
        // would drop kinds (e.g. Write+Compute losing STORAGE).
        let mut kind = Access::empty();
        if self.stage.contains(Stage::TRANSFER) {
            kind |= Access::COPY;
        }
        if !is_texture && self.stage.contains(Stage::INDIRECT) {
            kind |= Access::INDIRECT;
        }
        if !is_texture && self.stage.contains(Stage::VERTEX_INPUT) {
            kind |= Access::VERTEX_FETCH | Access::INDEX_FETCH;
        }
        if self.writes() {
            if is_texture
                && self
                    .stage
                    .intersects(Stage::COLOR_OUTPUT | Stage::DEPTH_STENCIL)
            {
                kind |= Access::ATTACHMENT;
            } else if self.stage.intersects(Stage::SHADER) {
                kind |= Access::STORAGE;
            }
        } else if is_texture {
            if self.stage.intersects(
                Stage::VERTEX
                    | Stage::FRAGMENT
                    | Stage::MESH
                    | Stage::COLOR_OUTPUT
                    | Stage::DEPTH_STENCIL
                    | Stage::PRESENT,
            ) {
                kind |= Access::SAMPLED;
            } else if self.stage.intersects(Stage::SHADER) {
                kind |= Access::SAMPLED | Access::STORAGE;
            }
        } else if self.stage.intersects(Stage::SHADER) {
            kind |= Access::STORAGE | Access::UNIFORM;
        }
        if kind.is_empty() {
            // Legacy fallback when stage does not determine kind.
            kind = if self.writes() {
                Access::STORAGE
            } else if is_texture {
                Access::SAMPLED
            } else {
                Access::STORAGE | Access::UNIFORM
            };
        }
        Self {
            access: self.access | kind,
            stage: self.stage,
        }
    }

    /// Union of access/stage bits; mixed kinds keep all bits, possibly
    /// failing [`Self::validate`] (internal aggregation; backends see all).
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            access: self.access | other.access,
            stage: self.stage | other.stage,
        }
    }

    /// Validate: empty stage, no direction, or `SAMPLED|WRITE` is invalid.
    ///
    /// # Errors
    /// Returns the reason for an invalid combination.
    pub const fn validate(self) -> Result<(), &'static str> {
        if self.stage.is_empty() {
            return Err("usage stage must be non-empty");
        }
        if !self.access.intersects(Access::DIRECTION) {
            return Err("usage access must contain READ or WRITE");
        }
        if self.access.contains(Access::SAMPLED) && self.writes() {
            return Err("usage access must not combine SAMPLED with WRITE");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarrierViolationKind {
    /// Use after a pending write without a barrier.
    PendingWrite,
    /// Write after a pending read without a barrier.
    PendingReadBlocksWrite,
    /// Use differing from synced use, either writing, without a barrier.
    SyncedMismatch,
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
}

/// Per-resource usage tracking.
///
/// Pending write blocks any next use; pending read blocks writes; differing use blocks
/// if either writes; read->read always allowed. Barrier `before` must match prior use
/// only when prior or `after` writes.
#[derive(Debug, Clone)]
pub struct UsageTracker<K> {
    entries: HashMap<K, TrackedUse>,
}

impl<K> Default for UsageTracker<K> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }
}

impl<K: Eq + Hash + Clone> UsageTracker<K> {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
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
        let entry = self.entries.entry(resource.clone()).or_default();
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
            entry.pending = Some(pending.union(usage));
            return Ok(());
        }
        if let Some(synced) = entry.synced
            && synced != usage
            && (synced.writes() || usage.writes())
        {
            return Err(BarrierViolation {
                resource,
                kind: BarrierViolationKind::SyncedMismatch,
                expected: Some(synced),
                actual: usage,
            });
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
        let entry = self.entries.entry(resource.clone()).or_default();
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
            if pending.writes() || usage.writes() {
                return Some((pending, usage));
            }
            return None;
        }
        let Some(synced) = entry.synced else {
            return usage.writes().then_some((Usage::PRESENT_READ, usage));
        };
        if synced != usage && (synced.writes() || usage.writes()) {
            return Some((synced, usage));
        }
        None
    }

    /// Record an implicit-sync use (copy etc.) as synced and pending.
    pub fn record_implicit_use(&mut self, resource: K, usage: Usage) {
        let entry = self.entries.entry(resource).or_default();
        entry.synced = Some(usage);
        entry.pending = Some(usage);
    }

    /// Submit boundary: pending becomes synced (synced use retained).
    pub fn submit_boundary(&mut self) {
        for entry in self.entries.values_mut() {
            if let Some(pending) = entry.pending.take() {
                entry.synced = Some(pending);
            }
        }
    }

    /// Forget a resource (after host write or destruction).
    pub fn forget(&mut self, resource: &K) {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn new_tracker() -> UsageTracker<u64> {
        UsageTracker::new()
    }

    #[test]
    fn legacy_aliases_match_spec() {
        assert_eq!(Access::Read, Access::READ);
        assert_eq!(Access::Write, Access::READ | Access::WRITE);
        assert_eq!(
            Stage::Compute,
            Stage::COMPUTE | Stage::RAY_TRACING | Stage::INDIRECT
        );
        assert_eq!(Stage::Transfer, Stage::TRANSFER);
        assert_eq!(
            Stage::Render,
            Stage::VERTEX
                | Stage::FRAGMENT
                | Stage::MESH
                | Stage::VERTEX_INPUT
                | Stage::COLOR_OUTPUT
                | Stage::DEPTH_STENCIL
        );
    }

    #[test]
    fn resolved_fills_kind_when_unspecified() {
        let usage = |access, stage| Usage { access, stage };
        // Transfer, indirect, vertex input.
        assert_eq!(
            usage(Access::Write, Stage::Transfer).resolved(false),
            Usage::COPY_WRITE
        );
        assert_eq!(
            usage(Access::Read, Stage::INDIRECT).resolved(false),
            Usage::INDIRECT_READ
        );
        assert_eq!(
            usage(Access::Read, Stage::VERTEX_INPUT)
                .resolved(false)
                .kind(),
            Access::VERTEX_FETCH | Access::INDEX_FETCH
        );
        // Texture: render write is attachment, read is sampled.
        assert_eq!(
            usage(Access::Write, Stage::Render).resolved(true).kind(),
            Access::ATTACHMENT
        );
        assert_eq!(
            usage(Access::Read, Stage::Render).resolved(true).kind(),
            Access::SAMPLED
        );
        assert_eq!(
            usage(Access::Read, Stage::FRAGMENT).resolved(true),
            Usage::FRAGMENT_SAMPLED_READ
        );
        // Texture compute read is both candidates, write is storage.
        assert_eq!(
            usage(Access::Read, Stage::COMPUTE).resolved(true).kind(),
            Access::SAMPLED | Access::STORAGE
        );
        assert_eq!(
            usage(Access::Write, Stage::COMPUTE).resolved(true),
            Usage::COMPUTE_STORAGE_WRITE
        );
        // Buffer shader read is both candidates.
        assert_eq!(
            usage(Access::Read, Stage::COMPUTE).resolved(false).kind(),
            Access::STORAGE | Access::UNIFORM
        );
        // Legacy Stage::Compute includes INDIRECT but keeps STORAGE.
        assert!(
            usage(Access::Write, Stage::Compute)
                .resolved(false)
                .kind()
                .contains(Access::STORAGE)
        );
        assert!(
            usage(Access::Write, Stage::Compute)
                .resolved(true)
                .kind()
                .contains(Access::STORAGE)
        );
        assert!(
            usage(Access::Read, Stage::Compute)
                .resolved(false)
                .kind()
                .contains(Access::STORAGE)
        );
        // Specified kind is unchanged and idempotent.
        assert_eq!(
            Usage::COMPUTE_SAMPLED_READ.resolved(true),
            Usage::COMPUTE_SAMPLED_READ
        );
        let once = usage(Access::Read, Stage::Compute).resolved(true);
        assert_eq!(once.resolved(true), once);
    }

    #[test]
    fn validate_rejects_bad_usages() {
        assert!(Usage::COMPUTE_STORAGE_WRITE.validate().is_ok());
        assert!(Usage::PRESENT_READ.validate().is_ok());
        assert!(
            Usage {
                access: Access::READ,
                stage: Stage::empty()
            }
            .validate()
            .is_err()
        );
        assert!(
            Usage {
                access: Access::STORAGE,
                stage: Stage::COMPUTE
            }
            .validate()
            .is_err()
        );
        assert!(
            Usage {
                access: Access::READ | Access::WRITE | Access::SAMPLED,
                stage: Stage::COMPUTE
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn pending_write_blocks_any_next_use() {
        let mut tracker = new_tracker();
        tracker
            .check_use(1, Usage::COMPUTE_STORAGE_WRITE)
            .expect("first use");
        let violation = tracker
            .check_use(1, Usage::COMPUTE_STORAGE_READ)
            .expect_err("read after pending write needs barrier");
        assert_eq!(violation.kind, BarrierViolationKind::PendingWrite);
        assert_eq!(violation.expected, Some(Usage::COMPUTE_STORAGE_WRITE));
        assert_eq!(
            tracker.needed_barrier(&1, Usage::COMPUTE_STORAGE_READ),
            Some((Usage::COMPUTE_STORAGE_WRITE, Usage::COMPUTE_STORAGE_READ))
        );
        // Readable after a barrier.
        tracker
            .check_barrier(1, Usage::COMPUTE_STORAGE_WRITE, Usage::COMPUTE_STORAGE_READ)
            .expect("barrier");
        tracker
            .check_use(1, Usage::COMPUTE_STORAGE_READ)
            .expect("read after barrier");
    }

    #[test]
    fn pending_read_blocks_write_but_not_read() {
        let mut tracker = new_tracker();
        tracker
            .check_use(1, Usage::FRAGMENT_SAMPLED_READ)
            .expect("first read");
        // Read->read allowed across kind/stage; pending unions.
        tracker
            .check_use(1, Usage::COMPUTE_SAMPLED_READ)
            .expect("read after read");
        assert_eq!(
            tracker.pending_usage(&1),
            Some(Usage::FRAGMENT_SAMPLED_READ.union(Usage::COMPUTE_SAMPLED_READ))
        );
        assert_eq!(
            tracker.needed_barrier(&1, Usage::COMPUTE_SAMPLED_READ),
            None
        );
        let violation = tracker
            .check_use(1, Usage::COMPUTE_STORAGE_WRITE)
            .expect_err("write after pending read needs barrier");
        assert_eq!(violation.kind, BarrierViolationKind::PendingReadBlocksWrite);
    }

    #[test]
    fn synced_mismatch_blocks_only_when_either_writes() {
        let mut tracker = new_tracker();
        tracker
            .check_barrier(1, Usage::COPY_WRITE, Usage::FRAGMENT_SAMPLED_READ)
            .expect("initial barrier");
        // Read differing from synced read is allowed.
        tracker
            .check_use(1, Usage::COMPUTE_SAMPLED_READ)
            .expect("read after synced read");
        tracker.submit_boundary();

        let mut tracker = new_tracker();
        tracker
            .check_barrier(1, Usage::COPY_WRITE, Usage::COMPUTE_STORAGE_WRITE)
            .expect("initial barrier");
        // Same use as synced write allowed, differing use is not.
        assert_eq!(
            tracker.needed_barrier(&1, Usage::COMPUTE_STORAGE_WRITE),
            None
        );
        let violation = tracker
            .check_use(1, Usage::FRAGMENT_SAMPLED_READ)
            .expect_err("read differing from synced write needs barrier");
        assert_eq!(violation.kind, BarrierViolationKind::SyncedMismatch);

        let mut tracker = new_tracker();
        tracker
            .check_barrier(1, Usage::COPY_WRITE, Usage::FRAGMENT_SAMPLED_READ)
            .expect("initial barrier");
        let violation = tracker
            .check_use(1, Usage::COMPUTE_STORAGE_WRITE)
            .expect_err("write differing from synced read needs barrier");
        assert_eq!(violation.kind, BarrierViolationKind::SyncedMismatch);
    }

    #[test]
    fn barrier_before_must_equal_pending_only_when_writing() {
        // Pending write: before mismatch violates, state still advances.
        let mut tracker = new_tracker();
        tracker
            .check_use(1, Usage::COMPUTE_STORAGE_WRITE)
            .expect("write");
        let violation = tracker
            .check_barrier(1, Usage::COPY_WRITE, Usage::FRAGMENT_SAMPLED_READ)
            .expect_err("before must equal pending write");
        assert_eq!(violation.kind, BarrierViolationKind::BarrierBeforeMismatch);
        assert_eq!(violation.expected, Some(Usage::COMPUTE_STORAGE_WRITE));
        assert_eq!(violation.actual, Usage::COPY_WRITE);
        assert_eq!(tracker.synced_usage(&1), Some(Usage::FRAGMENT_SAMPLED_READ));
        assert_eq!(tracker.pending_usage(&1), None);

        // Pending read + after write: before mismatch violates.
        let mut tracker = new_tracker();
        tracker
            .check_use(1, Usage::FRAGMENT_SAMPLED_READ)
            .expect("read");
        assert!(
            tracker
                .check_barrier(1, Usage::COMPUTE_SAMPLED_READ, Usage::COMPUTE_STORAGE_WRITE)
                .is_err()
        );

        // Pending read + after read: before mismatch allowed.
        let mut tracker = new_tracker();
        tracker
            .check_use(1, Usage::FRAGMENT_SAMPLED_READ)
            .expect("read");
        tracker
            .check_barrier(1, Usage::COPY_READ, Usage::COMPUTE_SAMPLED_READ)
            .expect("read to read barrier tolerates before mismatch");
    }

    #[test]
    fn submit_boundary_and_forget() {
        let mut tracker = new_tracker();
        tracker
            .check_use(1, Usage::COMPUTE_STORAGE_WRITE)
            .expect("write");
        tracker.submit_boundary();
        assert_eq!(tracker.pending_usage(&1), None);
        assert_eq!(tracker.synced_usage(&1), Some(Usage::COMPUTE_STORAGE_WRITE));
        // After boundary, read differing from synced write needs a barrier.
        assert_eq!(
            tracker.needed_barrier(&1, Usage::FRAGMENT_SAMPLED_READ),
            Some((Usage::COMPUTE_STORAGE_WRITE, Usage::FRAGMENT_SAMPLED_READ))
        );
        tracker.forget(&1);
        assert_eq!(tracker.synced_usage(&1), None);
        assert_eq!(
            tracker.needed_barrier(&1, Usage::FRAGMENT_SAMPLED_READ),
            None
        );
        tracker
            .check_use(1, Usage::FRAGMENT_SAMPLED_READ)
            .expect("use after forget");
    }

    #[test]
    fn untracked_write_needs_initial_barrier_but_read_does_not() {
        let tracker = new_tracker();
        assert_eq!(
            tracker.needed_barrier(&1, Usage::COMPUTE_STORAGE_WRITE),
            Some((Usage::PRESENT_READ, Usage::COMPUTE_STORAGE_WRITE))
        );
        assert_eq!(
            tracker.needed_barrier(&1, Usage::COMPUTE_STORAGE_READ),
            None
        );
        // Applying the derived initial barrier then the use succeeds.
        let mut tracker = new_tracker();
        let (before, after) = tracker
            .needed_barrier(&1, Usage::COMPUTE_STORAGE_WRITE)
            .expect("initial barrier");
        tracker
            .check_barrier(1, before, after)
            .expect("derived initial barrier");
        tracker
            .check_use(1, Usage::COMPUTE_STORAGE_WRITE)
            .expect("use after initial barrier");
    }

    #[test]
    fn needed_barrier_then_apply_always_succeeds() {
        let mut tracker = new_tracker();
        tracker.record_implicit_use(1, Usage::COPY_WRITE);
        let (before, after) = tracker
            .needed_barrier(&1, Usage::COMPUTE_STORAGE_READ)
            .expect("barrier needed after copy write");
        assert_eq!(before, Usage::COPY_WRITE);
        tracker
            .check_barrier(1, before, after)
            .expect("derived barrier");
        tracker
            .check_use(1, Usage::COMPUTE_STORAGE_READ)
            .expect("use after derived barrier");
    }
}
