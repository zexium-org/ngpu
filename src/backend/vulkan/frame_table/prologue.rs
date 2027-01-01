use super::super::types::{LogicalDevice, SharedBufferTable, SharedContextMap};
use super::ContextFrameTable;
use crate::backend::vulkan::sys;
use crate::checked::CheckedAt;
use crate::frame_table::{FRAME_TABLE_ROW_STRIDE, FRAME_TABLE_ROWS, FRAME_TABLE_TABLE_U32S};
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};

use std::sync::atomic::Ordering;

/// `ALL_COMMANDS` covers ray-tracing stages without naming possibly-disabled features.
fn prologue_pre_copy_barrier(
    device: &sys::Device,
    cmd: sys::CommandBuffer,
    on_graphics_queue: bool,
) {
    let src_graphics = if on_graphics_queue {
        sys::PipelineStageFlags2::ALL_GRAPHICS
    } else {
        sys::PipelineStageFlags2::empty()
    };
    let mem_barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
        srcStageMask: (sys::PipelineStageFlags2::ALL_COMMANDS | src_graphics).bits(),
        srcAccessMask: (sys::AccessFlags2::SHADER_READ | sys::AccessFlags2::SHADER_WRITE).bits(),
        dstStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
        dstAccessMask: sys::AccessFlags2::TRANSFER_WRITE.bits()
    });
    let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
        memoryBarrierCount: sys::slice_len(std::slice::from_ref(&mem_barrier)),
        pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&mem_barrier))
    });
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dep_info);
    }
}

fn prologue_post_copy_barrier(
    device: &sys::Device,
    cmd: sys::CommandBuffer,
    on_graphics_queue: bool,
) {
    let dst_graphics = if on_graphics_queue {
        sys::PipelineStageFlags2::ALL_GRAPHICS
    } else {
        sys::PipelineStageFlags2::empty()
    };
    let mem_barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
        srcStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
        srcAccessMask: sys::AccessFlags2::TRANSFER_WRITE.bits(),
        dstStageMask: (sys::PipelineStageFlags2::ALL_COMMANDS | dst_graphics).bits(),
        dstAccessMask: (sys::AccessFlags2::SHADER_READ | sys::AccessFlags2::SHADER_WRITE).bits()
    });
    let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
        memoryBarrierCount: sys::slice_len(std::slice::from_ref(&mem_barrier)),
        pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&mem_barrier))
    });
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dep_info);
    }
}

#[derive(Clone, Copy)]
struct TableCopyParams {
    row: u32,
    /// `None` copies only the selector (restoring a prior segment's row).
    copy_u32s: Option<usize>,
    copy_selector: bool,
    on_graphics_queue: bool,
}

fn record_table_copies(
    ft: &ContextFrameTable,
    buffers: &SharedBufferTable,
    ld: &LogicalDevice,
    cmd: sys::CommandBuffer,
    params: TableCopyParams,
) -> Result<()> {
    let TableCopyParams {
        row,
        copy_u32s,
        copy_selector,
        on_graphics_queue,
    } = params;
    let buffers_read = buffers.read_unpoisoned();
    let device_table = buffers_read
        .entries
        .get(&ft.device_table)
        .context("device table")?;
    let selector_state = buffers_read.entries.get(&ft.selector).context("selector")?;
    let row_bytes = u64::from(FRAME_TABLE_ROW_STRIDE) * 4;
    let dest_offset = u64::from(row) * row_bytes;
    let src_payload = crate::frame_table::staging_row_payload_byte_offset(row);
    let src_selector = crate::frame_table::staging_selector_byte_offset(row);

    prologue_pre_copy_barrier(&ld.device, cmd, on_graphics_queue);
    unsafe {
        if let Some(copy_u32s) = copy_u32s.filter(|&n| n > 0) {
            ld.device.cmd_copy_buffer(
                cmd,
                ft.staging,
                device_table.buffer,
                std::slice::from_ref(&sys::vk_plain!(sys::VkBufferCopy {
                    srcOffset: src_payload,
                    dstOffset: dest_offset,
                    size: (copy_u32s * 4) as u64
                })),
            );
        }
        if copy_selector {
            ld.device.cmd_copy_buffer(
                cmd,
                ft.staging,
                selector_state.buffer,
                std::slice::from_ref(&sys::vk_plain!(sys::VkBufferCopy {
                    srcOffset: src_selector,
                    dstOffset: 0,
                    size: 4
                })),
            );
        }
    }
    prologue_post_copy_barrier(&ld.device, cmd, on_graphics_queue);
    drop(buffers_read);
    Ok(())
}

/// Records the owning timeline value for `row` (`0` aborts a reservation).
pub fn record_submission(ft: &ContextFrameTable, row: u32, token: u64) {
    debug_assert!(
        token != super::ROW_IN_USE,
        "frame table row token must not be the in-use sentinel"
    );
    if let Some(last) = ft.last_token_for_row.get(row as usize) {
        last.store(token, Ordering::Release);
    } else {
        tracing::error!("frame table row {row} out of range");
    }
}

/// Clears `super::ROW_IN_USE` on drop unless committed first. One
/// submission holds one row per segment (compute plus each render pass
/// with bindings); every row must be released or the ring eventually
/// spins forever on a leaked `ROW_IN_USE`.
pub struct RowReservation<'a> {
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

fn wait_for_timeline(device: &sys::Device, semaphore: sys::Semaphore, token: u64) -> Result<()> {
    if token == 0 {
        return Ok(());
    }
    let completed = unsafe { device.get_semaphore_counter_value(semaphore) }.unwrap_or(0);
    if completed >= token {
        return Ok(());
    }
    let wait = sys::vk_struct!(sys::VkSemaphoreWaitInfo {
        semaphoreCount: sys::slice_len(std::slice::from_ref(&semaphore)),
        pSemaphores: sys::slice_ptr(std::slice::from_ref(&semaphore)).cast(),
        pValues: sys::slice_ptr(std::slice::from_ref(&token))
    });
    unsafe { device.wait_semaphores(&wait, u64::MAX) }.context("frame table row timeline wait")?;
    Ok(())
}

fn reserve_row_with_backpressure(
    ft: &ContextFrameTable,
    row: u32,
    device: &sys::Device,
    semaphore: sys::Semaphore,
) -> Result<()> {
    loop {
        let prev = ft
            .last_token_for_row
            .at(row as usize)?
            .load(Ordering::Acquire);
        if prev == super::ROW_IN_USE {
            std::thread::yield_now();
            continue;
        }
        if prev > 0 {
            wait_for_timeline(device, semaphore, prev)?;
        }
        if ft
            .last_token_for_row
            .at(row as usize)?
            .compare_exchange(prev, super::ROW_IN_USE, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return Ok(());
        }
    }
}

/// Legacy path: prior users must record `0` after `queue_wait_idle`.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy render_to_target path retained for backend parity"
    )
)]
fn reserve_row_legacy(ft: &ContextFrameTable, row: u32, ld: &LogicalDevice) -> Result<()> {
    loop {
        let prev = ft
            .last_token_for_row
            .at(row as usize)?
            .load(Ordering::Acquire);
        if prev == super::ROW_IN_USE {
            std::thread::yield_now();
            continue;
        }
        if prev > 0 {
            let _guard = ld.queue_lock.lock_unpoisoned();
            unsafe { ld.device.queue_wait_idle(ld.queue) }
                .context("frame table legacy row wait")?;
        }
        if ft
            .last_token_for_row
            .at(row as usize)?
            .compare_exchange(prev, super::ROW_IN_USE, Ordering::AcqRel, Ordering::Acquire)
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

/// Blocks on the row's prior timeline value before overwriting upload bytes
/// when the ring wraps onto in-flight work.
fn write_staging_for_submission(
    contexts: &SharedContextMap,
    ld: &super::super::types::LogicalDevice,
    ctx: super::super::ContextHandle,
    ft: &ContextFrameTable,
    data: &[u32],
) -> Result<u32> {
    let sub = ft.submission_counter.fetch_add(1, Ordering::Relaxed);
    let row = sub % FRAME_TABLE_ROWS;
    let sc_arc = contexts
        .read_unpoisoned()
        .get(&ctx)
        .cloned()
        .with_context(|| format!("frame table staging: invalid context {ctx}"))?;
    let semaphore = sc_arc.lock_unpoisoned().timeline_semaphore;
    let device = ld.device.clone();
    reserve_row_with_backpressure(ft, row, &device, semaphore)?;
    write_row_payload(ft, data, row);
    Ok(row)
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy render_to_target path retained for backend parity"
    )
)]
fn write_staging_standalone(
    ft: &ContextFrameTable,
    ld: &LogicalDevice,
    data: &[u32],
) -> Result<u32> {
    let sub = ft.submission_counter.fetch_add(1, Ordering::Relaxed);
    let row = sub % FRAME_TABLE_ROWS;
    reserve_row_legacy(ft, row, ld)?;
    write_row_payload(ft, data, row);
    Ok(row)
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy render_to_target path retained for backend parity"
    )
)]
pub fn record_prologue_legacy(
    frame_table: &ContextFrameTable,
    buffers: &SharedBufferTable,
    ld: &LogicalDevice,
    cmd: sys::CommandBuffer,
    data: &[u32],
) -> Result<u32> {
    let row = write_staging_standalone(frame_table, ld, data)?;
    let row_u32s = FRAME_TABLE_ROW_STRIDE as usize;
    let copy_u32s = data.len().min(row_u32s).min(FRAME_TABLE_TABLE_U32S);
    if let Err(e) = record_table_copies(
        frame_table,
        buffers,
        ld,
        cmd,
        TableCopyParams {
            row,
            copy_u32s: Some(copy_u32s),
            copy_selector: true,
            on_graphics_queue: true,
        },
    ) {
        record_submission(frame_table, row, 0);
        return Err(e);
    }
    Ok(row)
}

#[derive(Clone, Copy)]
pub struct PrologueRecording<'a> {
    pub frame_table: &'a ContextFrameTable,
    pub buffers: &'a SharedBufferTable,
    pub ld: &'a LogicalDevice,
    pub cmd: sys::CommandBuffer,
    pub on_graphics_queue: bool,
}

/// Reserve a fresh row for one segment and record its payload + selector
/// copies. Each segment (compute, each render pass with bindings) gets its
/// own row: merging a render segment into the compute row would overwrite
/// the payload the already-recorded compute prologue copy reads at
/// execution time. The selector buffer is shared per context; correctness
/// assumes one FIFO queue per context, so a later prologue cannot clobber
/// it mid-execution.
pub fn record_prologue(
    contexts: &SharedContextMap,
    ctx: super::super::ContextHandle,
    rec: PrologueRecording<'_>,
    data: &[u32],
) -> Result<u32> {
    let PrologueRecording {
        frame_table,
        buffers,
        ld,
        cmd,
        on_graphics_queue,
    } = rec;
    let row = write_staging_for_submission(contexts, ld, ctx, frame_table, data)?;
    let row_u32s = FRAME_TABLE_ROW_STRIDE as usize;
    let copy_u32s = data.len().min(row_u32s).min(FRAME_TABLE_TABLE_U32S);
    if let Err(e) = record_table_copies(
        frame_table,
        buffers,
        ld,
        cmd,
        TableCopyParams {
            row,
            copy_u32s: Some(copy_u32s),
            copy_selector: true,
            on_graphics_queue,
        },
    ) {
        record_submission(frame_table, row, 0);
        return Err(e);
    }
    Ok(row)
}

/// Point the selector back at `row` after a render segment switched it to
/// its own row, so following compute binds read the compute segment's
/// payload again. The staging selector slot for `row` still holds `row`
/// while the row is reserved.
pub fn record_selector_restore(rec: PrologueRecording<'_>, row: u32) -> Result<()> {
    record_table_copies(
        rec.frame_table,
        rec.buffers,
        rec.ld,
        rec.cmd,
        TableCopyParams {
            row,
            copy_u32s: None,
            copy_selector: true,
            on_graphics_queue: rec.on_graphics_queue,
        },
    )
}
