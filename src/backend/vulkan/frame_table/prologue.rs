use super::super::types::{LogicalDevice, SharedBufferTable, SharedContextMap};
use super::ContextFrameTable;
use super::context::{AcquiredRow, RowDeps, acquire_row};
use crate::backend::vulkan::sys;
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};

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

fn record_row_copy(
    ld: &LogicalDevice,
    cmd: sys::CommandBuffer,
    row: &AcquiredRow,
    data: &[u32],
    on_graphics_queue: bool,
) {
    prologue_pre_copy_barrier(&ld.device, cmd, on_graphics_queue);
    if !data.is_empty() {
        unsafe {
            ld.device.cmd_copy_buffer(
                cmd,
                row.staging,
                row.device_buffer,
                std::slice::from_ref(&sys::vk_plain!(sys::VkBufferCopy {
                    srcOffset: 0,
                    dstOffset: 0,
                    size: (data.len() * 4) as u64
                })),
            );
        }
    }
    prologue_post_copy_barrier(&ld.device, cmd, on_graphics_queue);
}

const fn write_row_payload(row: &AcquiredRow, data: &[u32]) {
    if data.is_empty() {
        return;
    }
    let staging_ptr = row.staging_mapped as *mut u32;
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), staging_ptr, data.len());
    }
}

/// Clears reservations on drop unless committed first. One submission
/// holds one row per segment (compute plus each render pass with
/// bindings); every row must be released or it stays reserved forever.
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
            self.ft.record_submission(row, token);
        }
    }
}

impl Drop for RowReservation<'_> {
    fn drop(&mut self) {
        for row in self.rows.drain(..) {
            self.ft.record_submission(row, 0);
        }
    }
}

#[derive(Clone, Copy)]
pub struct PrologueRecording<'a> {
    pub frame_table: &'a ContextFrameTable,
    pub instance: &'a sys::Instance,
    pub device_handle: super::super::DeviceHandle,
    pub buffers: &'a SharedBufferTable,
    pub ld: &'a LogicalDevice,
    pub cmd: sys::CommandBuffer,
    pub on_graphics_queue: bool,
}

impl PrologueRecording<'_> {
    const fn row_deps(&self) -> RowDeps<'_> {
        RowDeps {
            instance: self.instance,
            device_handle: self.device_handle,
            ld: self.ld,
            buffers: self.buffers,
        }
    }
}

/// Reserve a row for one segment and record its payload copy. Each
/// segment (compute, each render pass with bindings) gets its own
/// row; the recorder patches the row's slot into that segment's binds,
/// so compute -> render -> compute needs no selector restore and no
/// segment can overwrite another's payload. Rows whose token has not
/// completed are skipped, never waited on: a new row is allocated.
pub fn record_prologue(
    contexts: &SharedContextMap,
    ctx: super::super::ContextHandle,
    rec: PrologueRecording<'_>,
    data: &[u32],
) -> Result<AcquiredRow> {
    let semaphore = contexts
        .read_unpoisoned()
        .get(&ctx)
        .cloned()
        .with_context(|| format!("frame table staging: invalid context {ctx}"))?
        .lock_unpoisoned()
        .timeline_semaphore;
    let completed = unsafe { rec.ld.device.get_semaphore_counter_value(semaphore) }.unwrap_or(0);
    let row = acquire_row(rec.frame_table, rec.row_deps(), data.len(), completed)?;
    write_row_payload(&row, data);
    record_row_copy(rec.ld, rec.cmd, &row, data, rec.on_graphics_queue);
    Ok(row)
}

/// Legacy standalone path: waits the queue idle first, so every
/// retained row is reusable; still allocates/grows through the same
/// row acquisition as the submission path.
pub fn record_prologue_legacy(rec: PrologueRecording<'_>, data: &[u32]) -> Result<AcquiredRow> {
    {
        let _guard = rec.ld.queue_lock.lock_unpoisoned();
        unsafe { rec.ld.device.queue_wait_idle(rec.ld.queue) }
            .context("frame table legacy row wait")?;
    }
    let row = acquire_row(rec.frame_table, rec.row_deps(), data.len(), u64::MAX)?;
    write_row_payload(&row, data);
    record_row_copy(rec.ld, rec.cmd, &row, data, true);
    Ok(row)
}
