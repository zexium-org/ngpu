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
fn read_to_read_layout_change_needs_barrier() {
    // Sampled (SRV) -> storage read (UAV): no data hazard, layout differs.
    let mut tracker = new_tracker();
    tracker
        .check_use(1, Usage::COMPUTE_SAMPLED_READ)
        .expect("sampled read");
    assert_eq!(
        tracker.needed_barrier(&1, Usage::COMPUTE_STORAGE_READ),
        Some((Usage::COMPUTE_SAMPLED_READ, Usage::COMPUTE_STORAGE_READ))
    );
    let violation = tracker
        .check_use(1, Usage::COMPUTE_STORAGE_READ)
        .expect_err("storage read after sampled read needs layout transition");
    assert_eq!(violation.kind, BarrierViolationKind::LayoutMismatch);
    tracker
        .check_barrier(1, Usage::COMPUTE_SAMPLED_READ, Usage::COMPUTE_STORAGE_READ)
        .expect("layout barrier");
    tracker
        .check_use(1, Usage::COMPUTE_STORAGE_READ)
        .expect("storage read after barrier");

    // Storage read -> copy read -> sampled read, via synced state.
    let mut tracker = new_tracker();
    tracker
        .check_barrier(1, Usage::COPY_WRITE, Usage::COMPUTE_STORAGE_READ)
        .expect("initial barrier");
    assert_eq!(
        tracker.needed_barrier(&1, Usage::COPY_READ),
        Some((Usage::COMPUTE_STORAGE_READ, Usage::COPY_READ))
    );
    tracker
        .check_barrier(1, Usage::COMPUTE_STORAGE_READ, Usage::COPY_READ)
        .expect("copy layout barrier");
    assert_eq!(
        tracker.needed_barrier(&1, Usage::FRAGMENT_SAMPLED_READ),
        Some((Usage::COPY_READ, Usage::FRAGMENT_SAMPLED_READ))
    );

    // Same layout class across stages needs no barrier.
    let mut tracker = new_tracker();
    tracker
        .check_use(1, Usage::FRAGMENT_SAMPLED_READ)
        .expect("fragment sampled");
    assert_eq!(
        tracker.needed_barrier(&1, Usage::COMPUTE_SAMPLED_READ),
        None
    );
    tracker
        .check_use(1, Usage::COMPUTE_SAMPLED_READ)
        .expect("compute sampled after fragment sampled");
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
    tracker.record_implicit_use(&1, Usage::COPY_WRITE);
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

#[test]
fn transaction_rollback_restores_prior_state() {
    let mut tracker = new_tracker();
    tracker
        .check_use(1, Usage::COMPUTE_STORAGE_WRITE)
        .expect("write");
    tracker.submit_boundary();

    let checkpoint = tracker.begin_transaction();
    tracker
        .check_barrier(1, Usage::COMPUTE_STORAGE_WRITE, Usage::COMPUTE_SAMPLED_READ)
        .expect("barrier");
    tracker
        .check_use(2, Usage::COMPUTE_STORAGE_WRITE)
        .expect("new resource write");
    tracker.forget(&1);
    tracker
        .check_use(1, Usage::FRAGMENT_SAMPLED_READ)
        .expect("re-add after forget");
    tracker.rollback_transaction(checkpoint);

    assert_eq!(tracker.synced_usage(&1), Some(Usage::COMPUTE_STORAGE_WRITE));
    assert_eq!(tracker.pending_usage(&1), None);
    assert_eq!(tracker.synced_usage(&2), None);
    assert_eq!(tracker.pending_usage(&2), None);
    // Rolled-back entries are re-touched by the next mutation, so the next
    // boundary still syncs their pending use.
    tracker
        .check_barrier(1, Usage::COMPUTE_STORAGE_WRITE, Usage::COMPUTE_SAMPLED_READ)
        .expect("barrier after rollback");
    tracker
        .check_use(1, Usage::COMPUTE_SAMPLED_READ)
        .expect("read after rollback");
    tracker.submit_boundary();
    assert_eq!(tracker.pending_usage(&1), None);
    assert_eq!(tracker.synced_usage(&1), Some(Usage::COMPUTE_SAMPLED_READ));
}

#[test]
fn transaction_commit_keeps_mutations() {
    let mut tracker = new_tracker();
    let checkpoint = tracker.begin_transaction();
    tracker
        .check_use(1, Usage::COMPUTE_STORAGE_WRITE)
        .expect("write");
    tracker.submit_boundary();
    tracker.commit_transaction(checkpoint);
    assert_eq!(tracker.synced_usage(&1), Some(Usage::COMPUTE_STORAGE_WRITE));
    assert_eq!(tracker.pending_usage(&1), None);
}
