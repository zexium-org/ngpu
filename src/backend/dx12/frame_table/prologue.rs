use super::context::{AcquiredRow, ContextFrameTable, RowDeps, acquire_row};
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};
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
    ft.record_submission(row, token);
}

/// Clears reservations on drop unless taken/committed, so a failed
/// submit cannot leave rows permanently reserved. One submission
/// holds one row per segment (compute plus each render pass with
/// bindings).
pub(in crate::backend::dx12) struct RowReservation<'a> {
    ft: &'a ContextFrameTable,
    rows: Vec<u32>,
}

impl<'a> RowReservation<'a> {
    pub(crate) const fn new(ft: &'a ContextFrameTable) -> Self {
        Self {
            ft,
            rows: Vec::new(),
        }
    }

    pub(crate) fn add(&mut self, row: u32) {
        self.rows.push(row);
    }

    pub(crate) fn take_rows(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.rows)
    }

    pub(crate) fn commit(mut self, token: u64) {
        for row in self.rows.drain(..) {
            record_submission(self.ft, row, token);
        }
    }
}

impl Drop for RowReservation<'_> {
    fn drop(&mut self) {
        for row in self.rows.drain(..) {
            record_submission(self.ft, row, 0);
        }
    }
}

fn record_row_copy(cl: &ID3D12GraphicsCommandList7, row: &AcquiredRow, data: &[u32]) {
    if !data.is_empty() {
        let staging_ptr = row.staging_mapped as *mut u32;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), staging_ptr, data.len());
        }
    }
    transition_buffer(
        cl,
        &row.staging,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    transition_buffer(
        cl,
        &row.device_resource,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    if !data.is_empty() {
        unsafe {
            cl.CopyBufferRegion(
                &row.device_resource,
                0,
                &row.staging,
                0,
                (data.len() * 4) as u64,
            );
        }
    }
    transition_buffer(
        cl,
        &row.device_resource,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    transition_buffer(
        cl,
        &row.staging,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
}

/// Reserve a row for one segment and record its payload copy. Each
/// segment (compute, each render pass with bindings) gets its own
/// row; the recorder patches the row's slot into that segment's
/// binds, so compute -> render -> compute never overwrites a live
/// payload. Rows whose token has not completed are skipped, never
/// waited on: a new row is allocated.
pub(in crate::backend::dx12) fn record_prologue(
    contexts: &super::super::types::SharedContextMap,
    ctx: super::super::ContextHandle,
    frame_table: &ContextFrameTable,
    deps: RowDeps<'_>,
    cl: &ID3D12GraphicsCommandList7,
    data: &[u32],
) -> Result<AcquiredRow> {
    let fence = {
        let contexts_read = contexts.read_unpoisoned();
        let sc_arc = contexts_read
            .get(&ctx)
            .with_context(|| format!("frame table staging: invalid context {ctx}"))?
            .clone();
        drop(contexts_read);
        sc_arc.lock_unpoisoned().fence.clone()
    };
    let completed = unsafe { fence.GetCompletedValue() };
    let row = acquire_row(frame_table, deps, data.len(), completed)?;
    record_row_copy(cl, &row, data);
    Ok(row)
}

/// Legacy standalone path, through the same row acquisition; the
/// device fence position decides which retained rows are reusable.
pub(in crate::backend::dx12) fn record_prologue_legacy(
    frame_table: &ContextFrameTable,
    fence: &ID3D12Fence,
    deps: RowDeps<'_>,
    cl: &ID3D12GraphicsCommandList7,
    data: &[u32],
) -> Result<AcquiredRow> {
    let completed = unsafe { fence.GetCompletedValue() };
    let row = acquire_row(frame_table, deps, data.len(), completed)?;
    record_row_copy(cl, &row, data);
    Ok(row)
}
