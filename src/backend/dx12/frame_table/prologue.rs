use super::super::BufferHandle;
use super::super::types::BufferState;
use super::context::{ContextFrameTable, ROW_IN_USE};
use crate::frame_table::{FRAME_TABLE_ROW_STRIDE, FRAME_TABLE_ROWS, FRAME_TABLE_TABLE_U32S};
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST,
    D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC,
    D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATES, ID3D12Fence, ID3D12GraphicsCommandList7, ID3D12Resource,
};

fn legacy_state_to_barrier(
    state: D3D12_RESOURCE_STATES,
) -> (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS) {
    if state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        )
    } else if state == D3D12_RESOURCE_STATE_COPY_DEST {
        (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST)
    } else if state == D3D12_RESOURCE_STATE_COPY_SOURCE
        || state == D3D12_RESOURCE_STATE_GENERIC_READ
    {
        (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE)
    } else {
        (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON)
    }
}

fn transition_buffer(
    cl: &ID3D12GraphicsCommandList7,
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    if before == after {
        return;
    }
    let (sync_before, access_before) = legacy_state_to_barrier(before);
    let (sync_after, access_after) = legacy_state_to_barrier(after);
    let mut barrier = [super::super::barriers::buffer_barrier_full(
        resource,
        sync_before,
        sync_after,
        access_before,
        access_after,
    )];
    unsafe {
        super::super::barriers::barrier_buffers(cl, &barrier);
        super::super::barriers::drop_buffer_barriers(&mut barrier);
    }
}

pub(in crate::backend::dx12) fn record_submission(ft: &ContextFrameTable, row: u32, token: u64) {
    debug_assert!(
        token != ROW_IN_USE,
        "frame table row token must not be the in-use sentinel"
    );
    if let Some(slot) = ft.row_token(row) {
        slot.store(token, Ordering::Release);
    }
}

/// Clears [`ROW_IN_USE`] on drop unless taken/committed, so a failed submit
/// cannot leave a row permanently reserved.
pub(in crate::backend::dx12) struct RowReservation<'a> {
    ft: &'a ContextFrameTable,
    row: Option<u32>,
}

impl<'a> RowReservation<'a> {
    pub(crate) const fn new(ft: &'a ContextFrameTable) -> Self {
        Self { ft, row: None }
    }

    pub(crate) const fn set(&mut self, row: u32) {
        self.row = Some(row);
    }

    pub(crate) const fn take(&mut self) -> Option<u32> {
        self.row.take()
    }

    pub(crate) fn commit(mut self, token: u64) {
        if let Some(row) = self.row.take() {
            record_submission(self.ft, row, token);
        }
    }
}

impl Drop for RowReservation<'_> {
    fn drop(&mut self) {
        if let Some(row) = self.row.take() {
            record_submission(self.ft, row, 0);
        }
    }
}

fn reserve_row_with_backpressure(
    ft: &ContextFrameTable,
    row: u32,
    fence: &ID3D12Fence,
) -> Result<()> {
    let slot = ft.row_token(row).context("frame table row out of range")?;
    loop {
        let prev = slot.load(Ordering::Acquire);
        if prev == ROW_IN_USE {
            std::thread::yield_now();
            continue;
        }
        if prev > 0 {
            let completed = unsafe { fence.GetCompletedValue() };
            if completed < prev {
                super::super::utils::wait_for_fence(fence, prev)?;
            }
        }
        if slot
            .compare_exchange(prev, ROW_IN_USE, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return Ok(());
        }
    }
}

fn write_row_payload(ft: &ContextFrameTable, data: &[u32], row: u32) {
    let row_u32s = FRAME_TABLE_ROW_STRIDE as usize;
    let copy_u32s = data.len().min(row_u32s).min(FRAME_TABLE_TABLE_U32S);
    let staging_ptr = ft.staging_mapped as *mut u32;
    unsafe {
        let payload_dst = staging_ptr
            .add(crate::frame_table::FRAME_TABLE_STAGING_SELECTOR_U32S + row as usize * row_u32s);
        std::ptr::copy_nonoverlapping(data.as_ptr(), payload_dst, copy_u32s);
        std::ptr::write(staging_ptr.add(row as usize), row);
    }
}

/// Wrapping onto an in-flight row blocks on its fence before overwriting.
fn write_staging_for_submission(
    contexts: &super::super::types::SharedContextMap,
    _ld: &super::super::types::SharedLogicalDevice,
    ctx: super::super::ContextHandle,
    frame_table: &ContextFrameTable,
    data: &[u32],
) -> Result<u32> {
    let sub = frame_table
        .submission_counter
        .fetch_add(1, Ordering::Relaxed);
    let row = sub % FRAME_TABLE_ROWS;
    let fence = {
        let contexts_read = contexts.read_unpoisoned();
        let sc_arc = contexts_read
            .get(&ctx)
            .with_context(|| format!("frame table staging: invalid context {ctx}"))?
            .clone();
        drop(contexts_read);

        sc_arc.lock_unpoisoned().fence.clone()
    };
    reserve_row_with_backpressure(frame_table, row, &fence)?;
    write_row_payload(frame_table, data, row);
    Ok(row)
}

pub(in crate::backend::dx12) fn sync_table_row_to_device(
    record: &super::super::submit_session::Dx12RecordState<'_>,
    _device_handle: super::super::DeviceHandle,
    cl: &ID3D12GraphicsCommandList7,
    data: &[u32],
    row: u32,
) -> Result<()> {
    let ft = &record.frame_table;
    let buffers_read = record.buffers.read_unpoisoned();
    let device_table = buffers_read
        .entries
        .get(&ft.device_table)
        .context("device table")?;
    let row_u32s = FRAME_TABLE_ROW_STRIDE as usize;
    let copy_u32s = data.len().min(row_u32s).min(FRAME_TABLE_TABLE_U32S);
    let staging_ptr = ft.staging_mapped as *mut u32;
    unsafe {
        let payload_dst = staging_ptr
            .add(crate::frame_table::FRAME_TABLE_STAGING_SELECTOR_U32S + row as usize * row_u32s);
        std::ptr::copy_nonoverlapping(data.as_ptr(), payload_dst, copy_u32s);
        std::ptr::write(staging_ptr.add(row as usize), row);
    }
    let row_bytes = u64::from(FRAME_TABLE_ROW_STRIDE) * 4;
    let dest_offset = u64::from(row) * row_bytes;
    let src_payload = crate::frame_table::staging_row_payload_byte_offset(row);

    transition_buffer(
        cl,
        &ft.staging,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    transition_buffer(
        cl,
        &device_table.resource,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    unsafe {
        cl.CopyBufferRegion(
            &device_table.resource,
            dest_offset,
            &ft.staging,
            src_payload,
            (copy_u32s * 4) as u64,
        );
    }
    transition_buffer(
        cl,
        &device_table.resource,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    drop(buffers_read);
    transition_buffer(
        cl,
        &ft.staging,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    Ok(())
}

fn write_staging_standalone(
    frame_table: &ContextFrameTable,
    fence: &ID3D12Fence,
    data: &[u32],
) -> Result<u32> {
    let sub = frame_table
        .submission_counter
        .fetch_add(1, Ordering::Relaxed);
    let row = sub % FRAME_TABLE_ROWS;
    reserve_row_with_backpressure(frame_table, row, fence)?;
    write_row_payload(frame_table, data, row);
    Ok(row)
}

fn record_prologue_gpu_copies(
    frame_table: &ContextFrameTable,
    buffers: &HashMap<BufferHandle, BufferState>,
    cl: &ID3D12GraphicsCommandList7,
    data: &[u32],
    row: u32,
) -> Result<()> {
    let device_table = buffers
        .get(&frame_table.device_table)
        .context("device table")?;
    let selector_state = buffers.get(&frame_table.selector).context("selector")?;
    let row_u32s = FRAME_TABLE_ROW_STRIDE as usize;
    let copy_u32s = data.len().min(row_u32s).min(FRAME_TABLE_TABLE_U32S);
    let row_bytes = u64::from(FRAME_TABLE_ROW_STRIDE) * 4;
    let dest_offset = u64::from(row) * row_bytes;
    let src_payload = crate::frame_table::staging_row_payload_byte_offset(row);
    let src_selector = crate::frame_table::staging_selector_byte_offset(row);

    transition_buffer(
        cl,
        &frame_table.staging,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    transition_buffer(
        cl,
        &device_table.resource,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    transition_buffer(
        cl,
        &selector_state.resource,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );

    unsafe {
        cl.CopyBufferRegion(
            &device_table.resource,
            dest_offset,
            &frame_table.staging,
            src_payload,
            (copy_u32s * 4) as u64,
        );
        cl.CopyBufferRegion(
            &selector_state.resource,
            0,
            &frame_table.staging,
            src_selector,
            4,
        );
    }

    transition_buffer(
        cl,
        &device_table.resource,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    transition_buffer(
        cl,
        &selector_state.resource,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    transition_buffer(
        cl,
        &frame_table.staging,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    Ok(())
}

pub(in crate::backend::dx12) fn record_prologue_legacy(
    frame_table: &ContextFrameTable,
    fence: &ID3D12Fence,
    buffers: &HashMap<BufferHandle, BufferState>,
    cl: &ID3D12GraphicsCommandList7,
    data: &[u32],
) -> Result<u32> {
    let row = write_staging_standalone(frame_table, fence, data)?;
    record_prologue_gpu_copies(frame_table, buffers, cl, data, row)?;
    Ok(row)
}

/// The selector buffer is shared across the context's lists; correctness assumes
/// one FIFO queue, so lists retire in submit order and a later prologue cannot
/// clobber the selector mid-execution.
pub(in crate::backend::dx12) fn record_prologue(
    contexts: &super::super::types::SharedContextMap,
    ld: &super::super::types::SharedLogicalDevice,
    ctx: super::super::ContextHandle,
    frame_table: &ContextFrameTable,
    buffers: &HashMap<BufferHandle, BufferState>,
    cl: &ID3D12GraphicsCommandList7,
    data: &[u32],
) -> Result<u32> {
    let row = write_staging_for_submission(contexts, ld, ctx, frame_table, data)?;
    record_prologue_gpu_copies(frame_table, buffers, cl, data, row)?;
    Ok(row)
}
