//! Frame-table protocol: bindless indices staged on CPU, copied to a
//! device-local table before submission; shaders resolve via the table.
//!
//! Each submission/render segment owns one *row*: an independent device
//! buffer with its own bindless slot, sized from the segment's actual
//! staging length (power-of-two growth, retained for reuse). The row's
//! slot reaches shaders in push routing word `_rs2`; `_rs1` (the former
//! selector slot) is unused and kept only so the push layout ABI does
//! not change. There is no row stride and no fixed row count: a segment
//! may stage any number of indices, and when every existing row is
//! still in flight a new row is allocated instead of waiting.
//!
//! In-flight safety: a row is reserved exclusively by one segment from
//! acquisition until its submission token is recorded. A row is only
//! reused, grown (descriptor re-pointed at a larger buffer), or
//! overwritten after that token has completed on the GPU timeline, so
//! no in-flight submission can observe its table or descriptor change.
//! Rows are retained without bound; bounding retained frame-table
//! memory is the in-flight budget's job (refactor plan stage 5), and
//! submission-count backpressure comes from `InFlightBudget` (stage 3),
//! not from row exhaustion.
use crate::checked::sat_u32;

/// First bindless slot available to program resources (low protocol slots reserved).
#[cfg_attr(
    not(any(
        feature = "vulkan",
        all(feature = "dx12", target_os = "windows"),
        all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    )),
    allow(dead_code)
)]
pub const FRAME_TABLE_USER_SLOT_BASE: u32 = 2;

/// `PushLayout` `routing[0]` carries the dispatch's base offset within its row.
#[inline]
pub const fn dispatch_table_base_word_index() -> usize {
    0
}

/// Indices one submission uses; only the written prefix is copied.
#[derive(Debug, Default, Clone)]
pub struct FrameTableStaging {
    /// Indices at `dispatch_base + k`. Length is [`Self::used_words`].
    pub data: Vec<u32>,
    next_dispatch_base: u32,
    overflowed: bool,
}

impl FrameTableStaging {
    pub const fn new() -> Self {
        Self {
            data: Vec::new(),
            next_dispatch_base: 0,
            overflowed: false,
        }
    }

    /// Words a prologue must copy. Zero when nothing was allocated.
    pub const fn used_words(&self) -> u32 {
        self.next_dispatch_base
    }

    /// Reserve slots for one dispatch. The only limit is the `u32`
    /// dispatch-base space itself; row capacity grows to fit.
    pub fn alloc_dispatch(&mut self, slot_count: u32) -> u32 {
        let base = self.next_dispatch_base;
        let Some(end) = base.checked_add(slot_count) else {
            self.overflowed = true;
            return base;
        };
        self.data.resize(end as usize, 0);
        self.next_dispatch_base = end;
        base
    }

    /// `Err` when dispatch bases overflowed the `u32` routing word.
    pub fn check(&self) -> Result<(), crate::error::NgpuError> {
        if self.overflowed {
            Err(crate::error::NgpuError::Validation(
                "frame table overflow: a submission needs more than u32::MAX bindless indices"
                    .to_owned(),
            ))
        } else {
            Ok(())
        }
    }

    /// Returns `true` if any dispatch has written to this staging (i.e. a prologue is needed).
    pub const fn has_bindings(&self) -> bool {
        self.next_dispatch_base > 0
    }

    /// Write indices at `dispatch_base`; past the reservation sets overflow.
    pub fn write_dispatch_indices(&mut self, dispatch_base: u32, indices: &[u32]) {
        let base = dispatch_base as usize;
        for (i, &idx) in indices.iter().enumerate() {
            let pos = base + i;
            if let Some(word) = self.data.get_mut(pos) {
                *word = idx;
            } else {
                self.overflowed = true;
            }
        }
    }

    /// The indices this submission wrote, and nothing after them.
    pub fn as_arc(&self) -> std::sync::Arc<[u32]> {
        let used = self.used_words() as usize;
        self.data.iter().take(used).copied().collect()
    }
}

/// Lifecycle of one frame-table row, shared by all backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowState {
    /// Claimed by a segment that is recording or awaiting its token.
    Reserved,
    /// Last submitted with this timeline token (`0` = never submitted
    /// or aborted). Reusable once the GPU timeline reaches the token.
    Free(u64),
}

impl RowState {
    /// Whether the row may be reused/grown/overwritten at `completed`.
    pub const fn is_reusable(self, completed: u64) -> bool {
        matches!(self, Self::Free(token) if token <= completed)
    }
}

/// What acquiring a row for `needed_words` requires of the backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowChoice {
    /// Reuse row `index` as-is; its capacity already fits.
    Reuse(usize),
    /// Grow row `index` (capacity below need) before use. Only chosen
    /// for rows whose token completed, so re-pointing the descriptor
    /// cannot disturb in-flight work.
    Grow(usize),
    /// Allocate a new row; every existing row is reserved or in flight.
    Add,
}

/// Capacity (in `u32` words) for a row holding `needed_words`: the
/// segment's actual length rounded up to a power of two, so retained
/// rows converge instead of reallocating per segment size.
pub fn row_capacity_words(needed_words: usize) -> usize {
    needed_words.max(1).next_power_of_two()
}

/// Pick a row for a segment of `needed_words` at GPU timeline position
/// `completed`. Prefers the smallest reusable row that already fits
/// (best fit keeps large rows free for large segments), then grows the
/// largest reusable row, then adds a row. Never waits: in-flight rows
/// are simply not candidates.
pub fn choose_row(
    rows: impl IntoIterator<Item = (usize, RowState)>,
    needed_words: usize,
    completed: u64,
) -> RowChoice {
    let mut best_fit: Option<(usize, usize)> = None;
    let mut largest_reusable: Option<(usize, usize)> = None;
    for (index, (capacity, state)) in rows.into_iter().enumerate() {
        if !state.is_reusable(completed) {
            continue;
        }
        if capacity >= needed_words
            && best_fit.is_none_or(|(_, best_capacity)| capacity < best_capacity)
        {
            best_fit = Some((index, capacity));
        }
        if largest_reusable.is_none_or(|(_, largest)| capacity > largest) {
            largest_reusable = Some((index, capacity));
        }
    }
    if let Some((index, _)) = best_fit {
        RowChoice::Reuse(index)
    } else if let Some((index, _)) = largest_reusable {
        RowChoice::Grow(index)
    } else {
        RowChoice::Add
    }
}

/// Lower render bind commands into frame-table routing (`BindResourcesRaw` + base).
#[cfg_attr(
    all(not(feature = "gpu"), not(test)),
    expect(dead_code, reason = "used by GPU backends")
)]
pub fn lower_render_pass_commands(
    staging: &mut FrameTableStaging,
    commands: &[crate::backend::RenderCommand],
) -> Vec<crate::backend::RenderCommand> {
    commands
        .iter()
        .map(|cmd| match cmd {
            crate::backend::RenderCommand::BindResourcesTyped { handles } => {
                let indices: Vec<u32> = handles.iter().map(|h| h.index()).collect();
                let frame_table_base = staging.alloc_dispatch(sat_u32(indices.len()));
                staging.write_dispatch_indices(frame_table_base, &indices);
                crate::backend::RenderCommand::BindResourcesRaw {
                    indices: Vec::new(),
                    user: Vec::new(),
                    frame_table_base,
                }
            }
            crate::backend::RenderCommand::BindResourcesRaw {
                indices,
                user: _,
                frame_table_base: _,
            } if indices.is_empty() => cmd.clone(),
            crate::backend::RenderCommand::BindResourcesRaw {
                indices,
                user,
                frame_table_base: _,
            } => {
                let frame_table_base = staging.alloc_dispatch(sat_u32(indices.len()));
                staging.write_dispatch_indices(frame_table_base, indices);
                crate::backend::RenderCommand::BindResourcesRaw {
                    indices: Vec::new(),
                    user: user.clone(),
                    frame_table_base,
                }
            }
            other => other.clone(),
        })
        .collect()
}

/// Frame-table staging is built directly by the task-graph analyzer; kept for call-site stability.
#[cfg_attr(
    not(any(
        feature = "vulkan",
        all(feature = "dx12", target_os = "windows"),
        all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    )),
    allow(dead_code)
)]
pub const fn lower_gpu_commands(_commands: &mut Vec<crate::backend::GpuCommand>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{GpuCommand, RenderCommand};

    #[test]
    fn lower_render_skips_already_lowered_raw() {
        let mut staging = FrameTableStaging::new();
        let cmds = vec![RenderCommand::BindResourcesRaw {
            indices: vec![],
            user: vec![],
            frame_table_base: 3,
        }];
        let lowered = lower_render_pass_commands(&mut staging, &cmds);
        assert_eq!(lowered.len(), 1);
        assert!(matches!(
            lowered[0],
            RenderCommand::BindResourcesRaw {
                frame_table_base: 3,
                ..
            }
        ));
    }

    /// Bind-free streams must not get staging.
    #[test]
    fn lower_gpu_no_staging_for_bind_free_stream() {
        let mut cmds = vec![GpuCommand::CopyTexture {
            src: crate::handles::TextureHandle::from_raw(1),
            dst: crate::handles::TextureHandle::from_raw(2),
        }];
        lower_gpu_commands(&mut cmds);
        assert!(
            !cmds
                .iter()
                .any(|c| matches!(c, GpuCommand::FrameTableStaging { .. })),
            "bind-free stream must not receive a FrameTableStaging prefix"
        );
    }

    #[test]
    fn has_bindings_tracks_alloc_dispatch() {
        let mut s = FrameTableStaging::new();
        assert!(!s.has_bindings(), "fresh staging should have no bindings");
        s.alloc_dispatch(3);
        assert!(
            s.has_bindings(),
            "after alloc_dispatch staging must report bindings"
        );
    }

    /// A single dispatch past the old 32768 row stride stages in full.
    #[test]
    fn single_dispatch_past_old_stride_stages_in_full() {
        let mut s = FrameTableStaging::new();
        let base = s.alloc_dispatch(32769);
        assert_eq!(base, 0);
        assert!(s.check().is_ok());
        assert_eq!(s.used_words(), 32769);
        let indices: Vec<u32> = (0..32769).collect();
        s.write_dispatch_indices(base, &indices);
        assert!(s.check().is_ok());
        assert_eq!(s.as_arc().as_ref(), indices.as_slice());
    }

    /// A segment whose dispatches sum past the old stride also stages.
    #[test]
    fn segment_total_past_old_stride_stages_in_full() {
        let mut s = FrameTableStaging::new();
        let base_a = s.alloc_dispatch(20000);
        let base_b = s.alloc_dispatch(20000);
        assert_eq!((base_a, base_b), (0, 20000));
        s.write_dispatch_indices(base_a, &vec![7u32; 20000]);
        s.write_dispatch_indices(base_b, &vec![9u32; 20000]);
        assert!(s.check().is_ok());
        assert_eq!(s.used_words(), 40000);
        assert_eq!(s.data[19999], 7);
        assert_eq!(s.data[20000], 9);
    }

    #[test]
    fn as_arc_is_only_the_words_written() {
        let mut s = FrameTableStaging::new();
        assert!(s.as_arc().is_empty());
        let base = s.alloc_dispatch(4);
        s.write_dispatch_indices(base, &[1, 2, 3, 4]);
        assert_eq!(s.as_arc().as_ref(), &[1, 2, 3, 4]);
        s.write_dispatch_indices(base, &[1, 2, 3, 4, 5]);
        assert!(
            s.check().is_err(),
            "a write past the reservation is overflow"
        );
    }

    #[test]
    fn dispatch_bases_do_not_overlap() {
        let mut s = FrameTableStaging::new();
        let base_a = s.alloc_dispatch(5);
        let base_b = s.alloc_dispatch(3);
        let base_c = s.alloc_dispatch(7);
        assert_eq!(base_a, 0);
        assert_eq!(base_b, 5);
        assert_eq!(base_c, 8);
        s.write_dispatch_indices(base_a, &[10, 11, 12, 13, 14]);
        s.write_dispatch_indices(base_b, &[20, 21, 22]);
        assert_eq!(s.data[0], 10);
        assert_eq!(s.data[4], 14);
        assert_eq!(s.data[5], 20);
        assert_eq!(s.data[7], 22);
        assert_eq!(s.data[8], 0);
    }

    #[test]
    fn row_capacity_is_power_of_two_from_actual_length() {
        assert_eq!(row_capacity_words(0), 1);
        assert_eq!(row_capacity_words(1), 1);
        assert_eq!(row_capacity_words(3), 4);
        assert_eq!(row_capacity_words(32768), 32768);
        assert_eq!(row_capacity_words(32769), 65536);
    }

    /// Every row busy (reserved or token incomplete) adds a row
    /// instead of waiting, however many rows already exist.
    #[test]
    fn choose_row_adds_when_all_rows_busy() {
        let rows = [
            (1024, RowState::Reserved),
            (1024, RowState::Free(10)),
            (65536, RowState::Free(11)),
        ];
        assert_eq!(choose_row(rows, 4, 9), RowChoice::Add);
        // Token reached: the smallest fitting row is reused.
        assert_eq!(choose_row(rows, 4, 10), RowChoice::Reuse(1));
        assert_eq!(choose_row(rows, 40000, 11), RowChoice::Reuse(2));
    }

    /// Growth only ever targets a token-completed row, so the
    /// descriptor re-point cannot race an in-flight submission; a
    /// larger in-flight row is never grown or reused early.
    #[test]
    fn choose_row_grows_only_completed_rows() {
        let rows = [(65536, RowState::Free(10)), (1024, RowState::Free(3))];
        assert_eq!(
            choose_row(rows, 40000, 9),
            RowChoice::Grow(1),
            "in-flight row 0 must not be touched before its token"
        );
        assert_eq!(choose_row(rows, 40000, 10), RowChoice::Reuse(0));
        assert_eq!(choose_row(rows, 70000, 10), RowChoice::Grow(0));
    }

    /// Compute -> render -> compute: each segment reserves its own
    /// row, so switching segments never overwrites a live payload;
    /// the second compute segment gets a third row while the first
    /// two are still in flight, and rows recycle after completion.
    #[test]
    fn segment_switching_keeps_rows_distinct_until_completion() {
        let mut rows: Vec<(usize, RowState)> = Vec::new();
        let acquire = |rows: &mut Vec<(usize, RowState)>, needed, completed| {
            let index = match choose_row(rows.iter().copied(), needed, completed) {
                RowChoice::Reuse(i) | RowChoice::Grow(i) => {
                    rows[i].0 = rows[i].0.max(row_capacity_words(needed));
                    i
                }
                RowChoice::Add => {
                    rows.push((row_capacity_words(needed), RowState::Reserved));
                    rows.len() - 1
                }
            };
            rows[index].1 = RowState::Reserved;
            index
        };
        let compute_a = acquire(&mut rows, 100, 0);
        let render = acquire(&mut rows, 50, 0);
        let compute_b = acquire(&mut rows, 100, 0);
        assert_eq!((compute_a, render, compute_b), (0, 1, 2));
        for row in &mut rows {
            row.1 = RowState::Free(7);
        }
        // Still in flight: a fourth segment adds rather than waits.
        assert_eq!(acquire(&mut rows, 100, 6), 3);
        rows[3].1 = RowState::Free(8);
        // Completed: best-fit reuse, no further growth of the pool.
        assert_eq!(acquire(&mut rows, 50, 8), render);
        assert_eq!(rows.len(), 4);
    }
}
