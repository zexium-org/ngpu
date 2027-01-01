use super::super::mtl;
use super::super::types::LogicalDevice;
use crate::frame_table::{RowChoice, RowState, choose_row, row_capacity_words};
use crate::timeline::TimelineValue;
use anyhow::{Context, Result};
use mtl::{MTLBuffer as _, MTLDevice as _};

/// One segment's frame-table row: a staging buffer encoded at its own
/// argument-buffer slot. The shader reads the row directly through
/// `_rs2`, so there is no shared device table, selector, or payload
/// blit. Rows are created on demand, grown (power-of-two) only after
/// their last submission token completed, and retained for reuse
/// without a fixed count; retained-memory bounds belong to the
/// in-flight budget, not to row exhaustion.
///
/// Encoding a row's slot into the shared CPU argument buffer is safe
/// for in-flight command buffers exactly because the slot is owned by
/// this row alone: other submissions never reference it, and the row
/// is only re-encoded (grow/reuse) after its token completed.
struct MetalRow {
    table_slot: u32,
    source: mtl::Buffer,
    capacity_words: usize,
    state: RowState,
}

/// A segment's reserved row. `source` is declared resident on the
/// segment's encoders; the caller must eventually recycle the
/// snapshot with the submission token or release it on abort.
#[derive(Clone)]
pub(in crate::backend::metal) struct FrameTableSnapshot {
    pub row: usize,
    pub table_slot: u32,
    pub source: mtl::Buffer,
}

pub(in crate::backend::metal) struct MetalFrameTable {
    rows: Vec<MetalRow>,
}

impl MetalFrameTable {
    pub(in crate::backend::metal) const fn new() -> Self {
        Self { rows: Vec::new() }
    }

    /// Reserve a row for `staging_data` at timeline position
    /// `completed`, write the payload into it, and encode its slot.
    /// Rows whose token has not completed are skipped, never waited
    /// on: a new row (and slot) is allocated instead.
    pub(in crate::backend::metal) fn snapshot(
        &mut self,
        ld: &LogicalDevice,
        staging_data: &[u32],
        completed: TimelineValue,
    ) -> Result<FrameTableSnapshot> {
        let needed = staging_data.len();
        let choice = choose_row(
            self.rows.iter().map(|row| (row.capacity_words, row.state)),
            needed,
            completed,
        );
        let index = match choice {
            RowChoice::Reuse(index) => index,
            RowChoice::Grow(index) => {
                let capacity_words = row_capacity_words(needed);
                let source = new_source_buffer(ld, capacity_words)?;
                let row = self
                    .rows
                    .get_mut(index)
                    .context("frame table row index out of range")?;
                row.source = source;
                row.capacity_words = capacity_words;
                index
            }
            RowChoice::Add => {
                let capacity_words = row_capacity_words(needed);
                let source = new_source_buffer(ld, capacity_words)?;
                let table_slot = ld.resource_registry.reserve_storage_buffer_slot()?;
                self.rows.push(MetalRow {
                    table_slot,
                    source,
                    capacity_words,
                    state: RowState::Free(0),
                });
                self.rows.len() - 1
            }
        };
        let row = self
            .rows
            .get_mut(index)
            .context("frame table row index out of range")?;
        row.state = RowState::Reserved;
        let bytes = (needed as u64) * 4;
        if needed > 0 {
            let dest_ptr = row.source.contents().cast::<u32>();
            unsafe {
                std::ptr::copy_nonoverlapping(staging_data.as_ptr(), dest_ptr.as_ptr(), needed);
            }
            mtl::flush_staging(&row.source, bytes);
        }
        encode_row_slot(ld, row.table_slot, &row.source)?;
        Ok(FrameTableSnapshot {
            row: index,
            table_slot: row.table_slot,
            source: row.source.clone(),
        })
    }

    /// Park committed snapshots' rows until `token` completes; only
    /// then may their buffers be overwritten or re-encoded.
    pub(in crate::backend::metal) fn recycle_snapshots(
        &mut self,
        snapshots: Vec<FrameTableSnapshot>,
        token: TimelineValue,
    ) {
        for snapshot in snapshots {
            if let Some(row) = self.rows.get_mut(snapshot.row) {
                row.state = RowState::Free(token);
            }
        }
    }

    /// Release aborted (never committed) snapshots' rows; no recorded
    /// GPU work reads them.
    pub(in crate::backend::metal) fn release_snapshots(
        &mut self,
        snapshots: Vec<FrameTableSnapshot>,
    ) {
        for snapshot in snapshots {
            if let Some(row) = self.rows.get_mut(snapshot.row) {
                row.state = RowState::Free(0);
            }
        }
    }
}

fn new_source_buffer(ld: &LogicalDevice, capacity_words: usize) -> Result<mtl::Buffer> {
    ld.device
        .newBufferWithLength_options(
            mtl::ns_uint(((capacity_words as u64) * 4).max(4)),
            mtl::staging_options(),
        )
        .map(mtl::Buffer::from)
        .context("newBufferWithLength_options returned nil")
}

fn encode_row_slot(ld: &LogicalDevice, table_slot: u32, source: &mtl::Buffer) -> Result<()> {
    let encoded_length = mtl::u64_from_ns(ld.argument_encoder.encoded_length());
    let offset = u64::from(table_slot) * encoded_length;
    anyhow::ensure!(
        offset + encoded_length <= ld.argument_buffer_size,
        "frame table row slot {table_slot} exceeds argument buffer"
    );
    ld.argument_encoder
        .encode_buffer(ld.argument_buffer.as_ref(), offset, source.as_ref());
    ld.mark_argument_dirty(offset, encoded_length);
    Ok(())
}
