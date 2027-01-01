use super::super::mtl;
use super::super::types::ARGUMENT_BUFFER_SIZE;
use crate::frame_table::{FRAME_TABLE_ROW_STRIDE, FRAME_TABLE_ROWS, FRAME_TABLE_TABLE_BYTES};
use crate::timeline::TimelineValue;
use anyhow::{Context, Result};
use mtl::MTLResourceOptions;
use mtl::{MTLArgumentEncoder as _, MTLBuffer as _, MTLDevice as _};

pub(super) struct FrameTableRing {
    n: u32,
    counter: u64,
    last_token: Vec<Option<TimelineValue>>,
}

impl FrameTableRing {
    pub(super) fn new(n: u32) -> Self {
        assert!(n >= 1, "frame table ring depth must be >= 1");
        Self {
            n,
            counter: 0,
            last_token: vec![None; n as usize],
        }
    }

    #[expect(dead_code)]
    pub(super) const fn depth(&self) -> u32 {
        self.n
    }

    /// Row for this submission (`counter % N`, pre-increment).
    ///
    /// # Errors
    /// Row does not fit in `u32` (excluded by `counter % n`).
    pub(super) fn next_row(&mut self) -> Result<u32> {
        let row = u32::try_from(self.counter % u64::from(self.n))?;
        self.counter += 1;
        Ok(row)
    }

    #[cfg(test)]
    pub(super) fn wait_required(
        &self,
        row: u32,
        completed: TimelineValue,
    ) -> Option<TimelineValue> {
        let tok = self.last_token.get(row as usize).and_then(|t| *t)?;
        if tok > completed { Some(tok) } else { None }
    }

    pub(super) fn record(&mut self, row: u32, token: TimelineValue) {
        if let Some(slot) = self.last_token.get_mut(row as usize) {
            *slot = Some(token);
        }
    }
}

pub(super) fn row_byte_offset(row: u32) -> u64 {
    u64::from(row) * u64::from(FRAME_TABLE_ROW_STRIDE) * 4
}

/// One segment's frame-table payload in its own immutable staging buffer.
///
/// The snapshot blit recorded in the command buffer reads `source` at GPU
/// execution time, so the source must not be shared: a shared CPU staging
/// table lets later segments (or parallel submissions wrapping the ring)
/// overwrite the payload before the blit runs. Each segment therefore
/// owns its source until its submission token completes; the GPU row
/// itself may be reused freely because snapshot blits and the encoders
/// reading them are ordered within the single command queue.
#[derive(Clone)]
pub(in crate::backend::metal) struct FrameTableSnapshot {
    pub row: u32,
    pub source: mtl::Buffer,
    pub bytes: u64,
}

pub(in crate::backend::metal) struct MetalFrameTable {
    /// Encoded at arg-buffer slot 0; declared resident on each encoder.
    selector: mtl::Buffer,
    /// GPU-visible table: Private, blit-copied per segment from its snapshot.
    pub table: mtl::Buffer,
    ring: FrameTableRing,
    /// Snapshot sources available for reuse (their tokens completed).
    snapshot_free: Vec<mtl::Buffer>,
    /// Snapshot sources whose submission token has not completed yet.
    snapshot_in_flight: Vec<(TimelineValue, Vec<mtl::Buffer>)>,
}

impl MetalFrameTable {
    pub(in crate::backend::metal) fn init(
        device: &mtl::DeviceRef,
        argument_buffer: &mtl::BufferRef,
        argument_encoder: &mtl::ArgumentEncoderRef,
    ) -> Result<Self> {
        let new_buffer = |length: u64, options: MTLResourceOptions| {
            device
                .newBufferWithLength_options(mtl::ns_uint(length), options)
                .map(mtl::Buffer::from)
                .context("newBufferWithLength_options returned nil")
        };
        let table = new_buffer(
            FRAME_TABLE_TABLE_BYTES,
            MTLResourceOptions::StorageModePrivate,
        )?;
        let selector = new_buffer(256, mtl::staging_options())?;

        let encoded_length = mtl::u64_from_ns(argument_encoder.encodedLength());
        for (slot, buf) in [(0u32, &selector), (1, &table)] {
            let offset = u64::from(slot) * encoded_length;
            if offset + encoded_length <= ARGUMENT_BUFFER_SIZE {
                unsafe {
                    argument_encoder
                        .setArgumentBuffer_offset(Some(argument_buffer), mtl::ns_uint(offset));
                    argument_encoder.setBuffer_offset_atIndex(Some(&**buf), 0, 0);
                }
            }
        }

        Ok(Self {
            selector,
            table,
            ring: FrameTableRing::new(FRAME_TABLE_ROWS),
            snapshot_free: Vec::new(),
            snapshot_in_flight: Vec::new(),
        })
    }

    pub(in crate::backend::metal) fn table_buffer(&self) -> &mtl::BufferRef {
        &self.table
    }

    pub(in crate::backend::metal) fn selector_buffer(&self) -> &mtl::BufferRef {
        &self.selector
    }

    /// Copy `staging_data` into a snapshot source owned by this segment
    /// and pick its GPU row. The selector slot stays unwritten: Metal
    /// uses `dispatch_base` directly, avoiding the shared-selector race.
    pub(in crate::backend::metal) fn snapshot(
        &mut self,
        device: &mtl::DeviceRef,
        staging_data: &[u32],
        completed: TimelineValue,
    ) -> Result<FrameTableSnapshot> {
        self.reclaim_snapshots(completed);
        let row = self.ring.next_row()?;
        let copy_u32s = staging_data.len().min(FRAME_TABLE_ROW_STRIDE as usize);
        let bytes = (copy_u32s as u64) * 4;
        let source = match self
            .snapshot_free
            .iter()
            .rposition(|buf| mtl::u64_from_ns(buf.length()) >= bytes.max(4))
        {
            Some(pos) => self.snapshot_free.swap_remove(pos),
            None => device
                .newBufferWithLength_options(mtl::ns_uint(bytes.max(4)), mtl::staging_options())
                .map(mtl::Buffer::from)
                .context("newBufferWithLength_options returned nil")?,
        };
        if copy_u32s > 0 {
            let dest_ptr = source.contents().cast::<u32>();
            unsafe {
                std::ptr::copy_nonoverlapping(staging_data.as_ptr(), dest_ptr.as_ptr(), copy_u32s);
            }
            mtl::flush_staging(&source, bytes);
        }
        Ok(FrameTableSnapshot { row, source, bytes })
    }

    fn reclaim_snapshots(&mut self, completed: TimelineValue) {
        while let Some(i) = self
            .snapshot_in_flight
            .iter()
            .position(|(token, _)| *token <= completed)
        {
            let (_, sources) = self.snapshot_in_flight.swap_remove(i);
            self.snapshot_free.extend(sources);
        }
    }

    /// Park a committed submission's snapshot sources until `token`
    /// completes; only then may their bytes be overwritten.
    pub(in crate::backend::metal) fn recycle_snapshots(
        &mut self,
        snapshots: Vec<FrameTableSnapshot>,
        token: TimelineValue,
    ) {
        if snapshots.is_empty() {
            return;
        }
        for snapshot in &snapshots {
            self.ring.record(snapshot.row, token);
        }
        self.snapshot_in_flight
            .push((token, snapshots.into_iter().map(|s| s.source).collect()));
    }

    /// Return an aborted (never committed) submission's snapshot sources
    /// to the free pool; no recorded GPU work reads them.
    pub(in crate::backend::metal) fn release_snapshots(
        &mut self,
        snapshots: Vec<FrameTableSnapshot>,
    ) {
        self.snapshot_free
            .extend(snapshots.into_iter().map(|s| s.source));
    }
}
