use crate::frame_table::{RowChoice, RowState, choose_row, row_capacity_words};

/// Rows are independent buffers: a segment past the old 32768 stride
/// grows its row instead of truncating, and the capacity comes from
/// the segment's actual length.
#[test]
fn row_capacity_grows_past_old_stride() {
    assert_eq!(row_capacity_words(32769), 65536);
    let rows = [(32768, RowState::Free(1))];
    assert_eq!(choose_row(rows, 32769, 1), RowChoice::Grow(0));
}

/// Every row in flight adds a row (and slot) instead of waiting or
/// overwriting a live row; completed rows recycle best-fit.
#[test]
fn all_rows_busy_adds_instead_of_overwriting() {
    let rows = [
        (1024, RowState::Reserved),
        (65536, RowState::Free(10)),
        (1024, RowState::Free(11)),
    ];
    assert_eq!(choose_row(rows, 512, 9), RowChoice::Add);
    assert_eq!(choose_row(rows, 512, 10), RowChoice::Reuse(1));
    assert_eq!(choose_row(rows, 512, 11), RowChoice::Reuse(2));
}

/// Growth re-encodes the row's argument slot, so it must never target
/// a row whose token has not completed: in-flight command buffers
/// copy the argument buffer at execution time and would observe the
/// new pointer for the old segment.
#[test]
fn grow_never_targets_in_flight_row() {
    let rows = [(65536, RowState::Free(10)), (1024, RowState::Free(3))];
    assert_eq!(choose_row(rows, 40000, 9), RowChoice::Grow(1));
    assert_eq!(choose_row(rows, 70000, 9), RowChoice::Grow(1));
}

/// `DispatchBatch` patching writes only the row slot word (`_rs2`);
/// the dispatch base (`_rs0`) is already row-relative and the former
/// selector word (`_rs1`) stays zero.
#[test]
fn dispatch_batch_patch_writes_row_slot_only() {
    let mut layout = crate::backend::shared::PushLayout::default();
    layout.routing[0] = 7;
    crate::backend::shared::set_frame_table_slots(&mut layout, 42);
    assert_eq!(layout.routing, [7, 0, 42]);
}
