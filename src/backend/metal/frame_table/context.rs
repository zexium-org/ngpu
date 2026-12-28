use super::super::mtl;
use super::super::types::ARGUMENT_BUFFER_SIZE;
use crate::checked::CheckedSpan;
use crate::frame_table::{
    FRAME_TABLE_ROW_STRIDE, FRAME_TABLE_ROWS, FRAME_TABLE_TABLE_BYTES, FRAME_TABLE_TABLE_U32S,
};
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

/// `u32` element offset of ring row `row`; exact because `row_byte_offset` is a multiple of 4.
pub(super) fn row_word_offset(row: u32) -> Result<usize> {
    Ok(usize::try_from(row_byte_offset(row) / 4)?)
}

pub(in crate::backend::metal) struct MetalFrameTable {
    /// Encoded at arg-buffer slot 0; declared resident on each encoder.
    selector: mtl::Buffer,
    /// GPU-visible table: Private snapshot, blit-copied per command buffer.
    pub table: mtl::Buffer,
    /// CPU staging copy; host writes here are not GPU-ordered by themselves.
    pub(super) staging: mtl::Buffer,
    ring: FrameTableRing,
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
        let staging = new_buffer(FRAME_TABLE_TABLE_BYTES, mtl::staging_options())?;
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
            staging,
            ring: FrameTableRing::new(FRAME_TABLE_ROWS),
        })
    }

    #[expect(dead_code)]
    pub(in crate::backend::metal) fn staging_buffer(&self) -> &mtl::BufferRef {
        &self.staging
    }

    pub(in crate::backend::metal) fn table_buffer(&self) -> &mtl::BufferRef {
        &self.table
    }

    pub(in crate::backend::metal) fn selector_buffer(&self) -> &mtl::BufferRef {
        &self.selector
    }

    /// Pick ring row, wait if needed, copy payload; returns the row so the record
    /// path embeds the absolute offset. The selector slot stays unwritten: Metal
    /// uses `dispatch_base` directly, avoiding the shared-selector race.
    pub(in crate::backend::metal) fn run_prologue(
        &mut self,
        staging_data: &[u32],
        completed: TimelineValue,
        wait_fn: impl FnOnce(TimelineValue) -> Result<()>,
    ) -> Result<u32> {
        let row = self.ring.next_row()?;
        if let Some(tok) = self.ring.wait_required(row, completed) {
            wait_fn(tok)?;
        }

        let row_u32s = FRAME_TABLE_ROW_STRIDE as usize;
        let copy_u32s = staging_data.len().min(row_u32s).min(FRAME_TABLE_TABLE_U32S);
        let src = staging_data.span(..copy_u32s)?;

        let writable = &self.staging;
        let table_ptr = writable.contents().cast::<u32>();
        let word_offset = row_word_offset(row)?;
        let dest_ptr = unsafe { table_ptr.add(word_offset) };
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dest_ptr.as_ptr(), copy_u32s);
        }

        Ok(row)
    }

    pub(in crate::backend::metal) fn record_submission(&mut self, row: u32, token: TimelineValue) {
        self.ring.record(row, token);
    }
}
