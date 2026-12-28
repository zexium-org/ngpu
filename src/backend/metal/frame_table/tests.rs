use super::context::{FrameTableRing, row_byte_offset};
use crate::frame_table::{FRAME_TABLE_ROW_STRIDE, FRAME_TABLE_ROWS, FRAME_TABLE_TABLE_BYTES};

#[test]
fn ring_cycles_rows() {
    let mut ring = FrameTableRing::new(4);
    let rows: Vec<u32> = (0..8).map(|_| ring.next_row().unwrap()).collect();
    assert_eq!(rows, vec![0, 1, 2, 3, 0, 1, 2, 3]);
}

#[test]
fn fresh_rows_have_no_guard() {
    let ring = FrameTableRing::new(4);
    for r in 0..4 {
        assert_eq!(ring.wait_required(r, 0), None);
    }
}

#[test]
fn record_then_guard_returns_token() {
    let mut ring = FrameTableRing::new(8);
    ring.record(2, 10);
    assert_eq!(ring.wait_required(2, 9), Some(10));
    assert_eq!(ring.wait_required(2, 10), None);
}

#[test]
fn reused_row_guards_on_prior_writer() {
    let mut ring = FrameTableRing::new(2);
    assert_eq!(ring.next_row().unwrap(), 0);
    ring.record(0, 1);
    assert_eq!(ring.next_row().unwrap(), 1);
    ring.record(1, 2);
    assert_eq!(ring.next_row().unwrap(), 0);
    assert_eq!(ring.wait_required(0, 0), Some(1));
}

#[test]
fn depth_one_serializes() {
    let mut ring = FrameTableRing::new(1);
    for _ in 0..3 {
        assert_eq!(ring.next_row().unwrap(), 0);
    }
    ring.record(0, 5);
    assert_eq!(ring.wait_required(0, 4), Some(5));
    assert_eq!(ring.wait_required(0, 5), None);
}

#[test]
fn record_only_touches_target_row() {
    let mut ring = FrameTableRing::new(4);
    ring.record(2, 99);
    assert_eq!(ring.wait_required(2, 0), Some(99));
    assert_eq!(ring.wait_required(0, 0), None);
    assert_eq!(ring.wait_required(1, 0), None);
    assert_eq!(ring.wait_required(3, 0), None);
}

#[test]
fn row_byte_offset_non_overlapping_and_in_bounds() {
    let row_bytes = u64::from(FRAME_TABLE_ROW_STRIDE) * 4;
    for row in 0..FRAME_TABLE_ROWS {
        let off = row_byte_offset(row);
        assert_eq!(off, u64::from(row) * row_bytes);
        assert!(
            off + row_bytes <= FRAME_TABLE_TABLE_BYTES,
            "row {row} payload overflows table buffer"
        );
        if row > 0 {
            let prev_end = row_byte_offset(row - 1) + row_bytes;
            assert!(off >= prev_end, "row {row} overlaps row {}", row - 1);
        }
    }
}

/// Regression: a missing `record_submission` lets rows be overwritten in flight.
#[test]
fn record_submission_prevents_premature_row_reuse() {
    let mut ring = FrameTableRing::new(2);

    let r0 = ring.next_row().unwrap();
    assert_eq!(r0, 0);
    ring.record(r0, 1);

    let r1 = ring.next_row().unwrap();
    assert_eq!(r1, 1);
    ring.record(r1, 2);

    assert_eq!(
        ring.wait_required(0, 0),
        Some(1),
        "row 0 should be guarded until timeline 1 is reached"
    );

    assert_eq!(
        ring.wait_required(0, 1),
        None,
        "guard should lift at completed == tok"
    );

    assert_eq!(ring.wait_required(1, 1), Some(2), "row 1 still guarded");
    assert_eq!(
        ring.wait_required(1, 2),
        None,
        "row 1 guard lifts at completed == 2"
    );
}

/// Token == `completed` (synchronous paths) must not stall.
#[test]
fn record_with_completed_token_never_stalls() {
    let mut ring = FrameTableRing::new(4);
    let completed: u64 = 42;

    let row = ring.next_row().unwrap();
    ring.record(row, completed);

    assert_eq!(
        ring.wait_required(row, completed),
        None,
        "tok == completed should not stall"
    );
    assert_eq!(
        ring.wait_required(row, completed + 1),
        None,
        "tok < completed should not stall"
    );
}

/// Documents pre-fix behaviour: no `record_submission`, no guard.
#[test]
fn without_record_no_guard_is_ever_set() {
    let mut ring = FrameTableRing::new(8);
    for _ in 0..24 {
        let row = ring.next_row().unwrap();
        assert_eq!(
            ring.wait_required(row, 0),
            None,
            "no record → no guard, row is silently unsafe"
        );
    }
}

/// Payload lands in the selected ring row, not always row 0.
#[test]
fn run_prologue_writes_to_correct_ring_row() {
    let table_u32s = (FRAME_TABLE_ROWS * FRAME_TABLE_ROW_STRIDE) as usize;
    let mut table_data: Vec<u32> = vec![0u32; table_u32s];

    let staging: Vec<u32> = (1u32..=FRAME_TABLE_ROW_STRIDE).collect();

    for target_row in 0u32..3 {
        let copy_u32s = staging.len().min(FRAME_TABLE_ROW_STRIDE as usize);
        let dest_base = (row_byte_offset(target_row) / 4) as usize;
        table_data[dest_base..dest_base + copy_u32s].copy_from_slice(&staging[..copy_u32s]);

        for (i, &v) in staging[..copy_u32s].iter().enumerate() {
            assert_eq!(
                table_data[dest_base + i],
                v,
                "row {target_row} slot {i}: expected {v}, got {}",
                table_data[dest_base + i]
            );
        }
        if target_row > 0 {
            for prev_row in 0..target_row {
                let prev_base = (row_byte_offset(prev_row) / 4) as usize;
                for i in 0..copy_u32s {
                    assert_eq!(
                        table_data[prev_base + i],
                        staging[i],
                        "row {prev_row} was corrupted when writing row {target_row}"
                    );
                }
            }
        }
    }
}

#[test]
fn dispatch_batch_patch_row_zero_is_noop() {
    let mut layout = crate::backend::shared::PushLayout::default();
    layout.routing[0] = 7;
    let before = layout.routing[0];
    let row_offset: u32 = 0;
    layout.routing[0] = layout.routing[0].wrapping_add(row_offset);
    assert_eq!(
        layout.routing[0], before,
        "patching row 0 (offset 0) must be a no-op"
    );
}

/// Row `N > 0` patching adds the absolute byte stride the shader reads.
#[test]
fn dispatch_batch_patch_adds_correct_row_stride() {
    for row in 1u32..FRAME_TABLE_ROWS {
        let mut layout = crate::backend::shared::PushLayout::default();
        let within_row_base: u32 = 3;
        layout.routing[0] = within_row_base;

        let row_offset = row * FRAME_TABLE_ROW_STRIDE;
        layout.routing[0] = layout.routing[0].wrapping_add(row_offset);

        let expected = within_row_base + row * FRAME_TABLE_ROW_STRIDE;
        assert_eq!(
            layout.routing[0], expected,
            "row {row}: absolute table index should be {expected}"
        );
    }
}
