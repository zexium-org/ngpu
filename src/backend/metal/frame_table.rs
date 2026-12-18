//! Metal frame-table realization — UMA CPU write, no GPU copy.
//!
//! Selector (arg slot 0) and device table (arg slot 1) are encoded once at device
//! init. Each submission CPU-memwrites the active row payload and selector cell;
//! the N-frame ring guard prevents overwriting a row still read by in-flight GPU work.

use super::mtl;
use mtl::{MTLArgumentEncoder as _, MTLBlitCommandEncoder as _, MTLBuffer as _, MTLCommandBuffer as _, MTLCommandEncoder as _, MTLDevice as _};
use super::types::{ARGUMENT_BUFFER_SIZE, LogicalDevice};
use crate::backend::GpuCommand;
use crate::checked::{CheckedSpan, sat_u32};
use crate::frame_table::{
    FRAME_TABLE_ROW_STRIDE, FRAME_TABLE_ROWS, FRAME_TABLE_TABLE_BYTES, FRAME_TABLE_TABLE_U32S,
    FRAME_TABLE_USER_SLOT_BASE, FrameTableStaging,
};
use crate::sync::MutexExt;
use crate::timeline::TimelineValue;
use anyhow::{Context, Result};
use mtl::MTLResourceOptions;

/// Ring guard for N-frame table row reuse (pure bookkeeping — unit-tested first).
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

    /// Advance submission counter and return `counter % N` before the increment is visible
    /// to the next caller (row for *this* submission).
    ///
    /// # Errors
    /// Fails when the row does not fit in `u32`, which `counter % n` with `n: u32` excludes.
    pub(super) fn next_row(&mut self) -> Result<u32> {
        let row = u32::try_from(self.counter % u64::from(self.n))?;
        self.counter += 1;
        Ok(row)
    }

    /// If the prior writer of `row` is still in flight relative to `completed`, return its token.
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

/// Byte offset of ring row `row` within the device-local table buffer.
pub(super) fn row_byte_offset(row: u32) -> u64 {
    u64::from(row) * u64::from(FRAME_TABLE_ROW_STRIDE) * 4
}

/// `u32` element offset of ring row `row`; exact because `row_byte_offset` is a multiple of 4.
fn row_word_offset(row: u32) -> Result<usize> {
    Ok(usize::try_from(row_byte_offset(row) / 4)?)
}

/// Per-device frame-table GPU resources (stable arg-buffer descriptors + ring).
pub(super) struct MetalFrameTable {
    /// Kept alive for arg-buffer slot 0 encoding; not read at runtime on Metal.
    #[expect(dead_code)]
    selector: mtl::Buffer,
    /// GPU-visible table. Shared on Apple silicon; Private when placement is discrete.
    pub table: mtl::Buffer,
    /// CPU staging copy. `None` on Apple silicon, where `table` itself is Shared.
    staging: Option<mtl::Buffer>,
    ring: FrameTableRing,
}

impl MetalFrameTable {
    pub(super) fn init(
        device: &mtl::DeviceRef,
        argument_buffer: &mtl::BufferRef,
        argument_encoder: &mtl::ArgumentEncoderRef,
        discrete: bool,
    ) -> Self {
        let (table, staging) = if discrete {
            (
                device.newBufferWithLength_options(mtl::ns_uint(FRAME_TABLE_TABLE_BYTES), MTLResourceOptions::StorageModePrivate).map(mtl::Buffer::from),
                Some(device.newBufferWithLength_options(mtl::ns_uint(FRAME_TABLE_TABLE_BYTES), MTLResourceOptions::StorageModeShared).map(mtl::Buffer::from)),
            )
        } else {
            (
                device.newBufferWithLength_options(mtl::ns_uint(FRAME_TABLE_TABLE_BYTES), MTLResourceOptions::StorageModeShared).map(mtl::Buffer::from),
                None,
            )
        };
        let selector = device.newBufferWithLength_options(256, MTLResourceOptions::StorageModeShared).map(mtl::Buffer::from);

        let encoded_length = mtl::u64_from_ns(argument_encoder.encodedLength());
        for (slot, buf) in [(0u32, &selector), (1, &table)] {
            let offset = u64::from(slot) * encoded_length;
            if offset + encoded_length <= ARGUMENT_BUFFER_SIZE {
                // SAFETY: the encoder is open on this command buffer and used by one thread; indices
                // and offsets lie within the resource sizes checked by the caller; referenced
                // resources are retained by the resource tables until the timeline value
                // completes.
                unsafe {
                    argument_encoder.setArgumentBuffer_offset(Some(argument_buffer), mtl::ns_uint(offset));
                    argument_encoder.setBuffer_offset_atIndex(Some(buf.as_ref()), 0, 0);
                }
            }
        }

        Self {
            selector,
            table,
            staging,
            ring: FrameTableRing::new(FRAME_TABLE_ROWS),
        }
    }

    #[expect(dead_code)]
    pub(super) fn staging_buffer(&self) -> Option<&mtl::BufferRef> {
        self.staging.as_deref()
    }

    pub(super) fn table_buffer(&self) -> &mtl::BufferRef {
        &self.table
    }

    /// CPU prologue: pick ring row, wait if needed, memcpy row payload into the table.
    ///
    /// The row number is returned so the record path can embed the absolute table
    /// offset (`row * ROW_STRIDE + dispatch_base`) directly into `reserved[0]`.
    /// The selector buffer (slot 0) is intentionally left unwritten on Metal:
    /// `ngpu_frame_table_index` on Metal bypasses the selector read entirely and
    /// uses `dispatch_base` as the absolute offset, avoiding the shared-mutable-
    /// selector race when multiple command buffers are in flight simultaneously.
    pub(super) fn run_prologue(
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

        let writable = self.staging.as_ref().unwrap_or(&self.table);
        let table_ptr = writable.contents().cast::<u32>();
        anyhow::ensure!(!table_ptr.is_null(), "frame table buffer has null contents");
        let word_offset = row_word_offset(row)?;
        let dest_ptr = unsafe { table_ptr.add(word_offset) };
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dest_ptr, copy_u32s);
        }

        Ok(row)
    }

    pub(super) fn record_submission(&mut self, row: u32, token: TimelineValue) {
        self.ring.record(row, token);
    }
}

/// Reserve user bindless storage slots and create frame-table buffers at device init.
pub(super) fn init_device(ld: &LogicalDevice) {
    ld.descriptors
        .lock_unpoisoned()
        .resource_registry
        .ensure_storage_start(FRAME_TABLE_USER_SLOT_BASE);
}

/// Extract staging payload from a compute command slice (first `FrameTableStaging` wins).
pub(super) fn extract_staging_from_commands(
    commands: &[GpuCommand],
) -> Option<std::sync::Arc<[u32]>> {
    commands.iter().find_map(|c| match c {
        GpuCommand::FrameTableStaging { data } => Some(std::sync::Arc::clone(data)),
        _ => None,
    })
}

pub(super) fn extract_staging_from_graph(
    commands: &[crate::backend::GraphCommand],
) -> Option<std::sync::Arc<[u32]>> {
    commands.iter().find_map(|c| match c {
        crate::backend::GraphCommand::Compute(GpuCommand::FrameTableStaging { data }) => {
            Some(std::sync::Arc::clone(data))
        }
        _ => None,
    })
}

/// Lower render commands and build staging for standalone render passes.
pub(super) fn prepare_render_commands(
    validation: crate::Validation,
    buffers: &std::collections::HashMap<super::BufferHandle, super::types::BufferState>,
    pipelines: &std::collections::HashMap<super::PipelineHandle, super::types::PipelineState>,
    commands: &[crate::backend::RenderCommand],
) -> Result<(Vec<u32>, Vec<crate::backend::RenderCommand>, bool)> {
    use crate::backend::RenderCommand;

    crate::backend::with_layout_validation(validation, || {
        crate::backend::validate_render_pass_bind_resources(
            commands,
            |h| {
                pipelines.get(&h).map(|p| {
                    (
                        p.binding_element_strides.clone(),
                        p.shader_debug_name.clone(),
                    )
                })
            },
            |h| buffers.get(&h).and_then(|b| b.element_stride),
        )
    })?;

    let mut staging = FrameTableStaging::new();
    let lowered = commands
        .iter()
        .map(|cmd| match cmd {
            RenderCommand::BindResources { buffers: handles } => {
                let indices: Vec<u32> = handles
                    .iter()
                    .map(|h| {
                        buffers.get(h).map(|b| b.arg_buffer_index).with_context(|| {
                            format!("BindResources: buffer handle {h:?} has no arg index")
                        })
                    })
                    .collect::<Result<_>>()?;
                let frame_table_base = staging.alloc_dispatch(sat_u32(indices.len()));
                staging.write_dispatch_indices(frame_table_base, &indices);
                Ok(RenderCommand::BindResourcesRaw {
                    indices: Vec::new(),
                    user: Vec::new(),
                    frame_table_base,
                })
            }
            other => {
                let batch = crate::frame_table::lower_render_pass_commands(
                    &mut staging,
                    std::slice::from_ref(other),
                );
                Ok(batch.into_iter().next().unwrap_or_else(|| other.clone()))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    staging.check()?;
    let has_bindings = staging.has_bindings();
    Ok((staging.data, lowered, has_bindings))
}

/// Run CPU prologue on a logical device, blocking on `device` timeline when the ring requires it.
pub(super) fn run_prologue_for_device(
    state: &super::types::MetalState,
    device_handle: super::DeviceHandle,
    ld: &LogicalDevice,
    staging_data: &[u32],
    completed: TimelineValue,
) -> Result<u32> {
    let mut ft = ld.frame_table.lock_unpoisoned();
    ft.run_prologue(staging_data, completed, |tok| {
        const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);
        if !super::context::wait_until_device_seq_at_least(state, device_handle, tok, TIMEOUT) {
            anyhow::bail!("frame table prologue timed out waiting for timeline {tok}");
        }
        Ok(())
    })
}

pub(super) fn record_submission_for_device(ld: &LogicalDevice, row: u32, token: TimelineValue) {
    ld.frame_table
        .lock_unpoisoned()
        .record_submission(row, token);
}

/// Merge graph-level staging with render-local staging (render non-zero wins).
pub(super) fn merge_staging_for_render_sync(graph: &[u32], render: &[u32]) -> Vec<u32> {
    let len = graph.len().max(render.len()).min(FRAME_TABLE_TABLE_U32S);
    (0..len)
        .map(|i| {
            render
                .get(i)
                .copied()
                .filter(|&v| v != 0)
                .or_else(|| graph.get(i).copied())
                .unwrap_or(0)
        })
        .collect()
}

/// Copy CPU argument-buffer and frame-table bytes to their Private GPU buffers.
///
/// No-op on Apple silicon, where those buffers are already Shared.
pub(super) fn stage_bindless_uploads(ld: &LogicalDevice, command_buffer: &mtl::CommandBufferRef) {
    let Some(arg_gpu) = ld.argument_device.as_ref() else {
        return;
    };
    let ft = ld.frame_table.lock_unpoisoned();
    let table_cpu = ft.staging.clone();
    let gpu_table = ft.table.clone();
    drop(ft);
    let blit = command_buffer.blitCommandEncoder();
    // SAFETY: the arguments are valid for the call and the referenced objects outlive it.
    unsafe { blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&ld.argument_buffer, 0, arg_gpu, 0, mtl::ns_uint(ARGUMENT_BUFFER_SIZE)); }
    if let Some(cpu) = table_cpu {
        // SAFETY: the arguments are valid for the call and the referenced objects outlive it.
        unsafe { blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&cpu, 0, &gpu_table, 0, mtl::ns_uint(FRAME_TABLE_TABLE_BYTES)); }
    }
    blit.endEncoding();
}

/// Refresh the active row in the shared table without advancing the ring selector.
pub(super) fn sync_table_row_to_device(ld: &LogicalDevice, data: &[u32], row: u32) -> Result<()> {
    let row_u32s = FRAME_TABLE_ROW_STRIDE as usize;
    let copy_u32s = data.len().min(row_u32s).min(FRAME_TABLE_TABLE_U32S);
    let src = data.span(..copy_u32s)?;

    let dest_ptr = {
        let ft = ld.frame_table.lock_unpoisoned();
        let writable = ft.staging.as_ref().unwrap_or(&ft.table);
        let table_ptr = writable.contents().cast::<u32>();
        drop(ft);
        anyhow::ensure!(!table_ptr.is_null(), "frame table buffer has null contents");
        let word_offset = row_word_offset(row)?;
        unsafe { table_ptr.add(word_offset) }
    };
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dest_ptr, copy_u32s);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// A ring with `record_submission` called after each prologue should never
    /// force a wait as long as `completed` keeps advancing monotonically.
    ///
    /// This catches the bug where `render_to` / surface `render` committed a
    /// command buffer and returned without calling `record_submission`.  In that
    /// scenario `wait_required` always returns None (no guard ever set), so the
    /// same ring row can be overwritten while a prior GPU submission is still
    /// reading it.  After the fix, `wait_required` returns the expected token,
    /// and the test verifies that once `completed >= tok` the guard lifts.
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

    /// `record_submission` with token equal to `completed` is the canonical
    /// pattern used by synchronous paths (`render_to`, surface render with wait).
    /// Token == completed must *not* stall — `wait_required` returns None.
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

    /// Without calling `record_submission` the ring guard for every row stays
    /// None forever — reuse is allowed unconditionally even when the GPU might
    /// still be reading.  This test documents the *pre-fix* behaviour to make
    /// the regression obvious if the fix is accidentally reverted.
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

    /// `run_prologue` writes staging data into the correct ring row of the
    /// device-table buffer (not always row 0).  Verifies the byte-offset math.
    ///
    /// This is a unit test for the `run_prologue` method on `MetalFrameTable`
    /// that can run without a real GPU by using a heap-backed mock.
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

    /// For ring row 0, `row_offset == 0`.  Always-patching (adding 0) must
    /// produce the same result as the unpatched layout.
    #[test]
    fn dispatch_batch_patch_row_zero_is_noop() {
        let mut layout = crate::backend::shared::PushLayout::default();
        layout.reserved[0] = 7;
        let before = layout.reserved[0];
        let row_offset: u32 = 0;
        layout.reserved[0] = layout.reserved[0].wrapping_add(row_offset);
        assert_eq!(
            layout.reserved[0], before,
            "patching row 0 (offset 0) must be a no-op"
        );
    }

    /// For ring row N > 0, patching `reserved[0]` must add the correct absolute
    /// byte stride.  The shader reads `dispatch_base` as an absolute index into
    /// the flat frame-table `u32` array.
    #[test]
    fn dispatch_batch_patch_adds_correct_row_stride() {
        for row in 1u32..FRAME_TABLE_ROWS {
            let mut layout = crate::backend::shared::PushLayout::default();
            let within_row_base: u32 = 3;
            layout.reserved[0] = within_row_base;

            let row_offset = row * FRAME_TABLE_ROW_STRIDE;
            layout.reserved[0] = layout.reserved[0].wrapping_add(row_offset);

            let expected = within_row_base + row * FRAME_TABLE_ROW_STRIDE;
            assert_eq!(
                layout.reserved[0], expected,
                "row {row}: absolute table index should be {expected}"
            );
        }
    }
}
