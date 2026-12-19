//! Vulkan frame-table buffers and prologue (staging upload + device-local copy).

use super::BufferHandle;
use super::types::{
    self, BufferState, LogicalDevice, SharedBufferTable, SharedContextFrameTable, SharedContextMap,
    SharedPipelineTable, VulkanState,
};
use super::utils::{find_memory_type, with_buffer_sharing};
use crate::backend::GpuCommand;
use crate::backend::vulkan::sys;
use crate::checked::{CheckedAt, sat_u32};
use crate::frame_table::{
    FRAME_TABLE_ROW_STRIDE, FRAME_TABLE_ROWS, FRAME_TABLE_STAGING_BYTES, FRAME_TABLE_TABLE_U32S,
    FRAME_TABLE_USER_SLOT_BASE,
};
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Sentinel in [`ContextFrameTable::last_token_for_row`]: row is reserved for CPU
/// staging / recording and must not be claimed by another submitter until
/// [`record_submission`] stores the GPU timeline value (or `0` on abort).
const ROW_IN_USE: u64 = u64::MAX;

/// Per-context frame-table GPU resources and ring state.
pub struct ContextFrameTable {
    pub selector: BufferHandle,
    pub device_table: BufferHandle,
    /// Bindless storage slot of this context's selector cell (shader `_rs1`).
    pub selector_slot: u32,
    /// Bindless storage slot of this context's device-local table (shader `_rs2`).
    pub table_slot: u32,
    pub staging: sys::Buffer,
    pub staging_memory: sys::DeviceMemory,
    pub staging_mapped: usize,
    pub submission_counter: AtomicU32,
    /// Last GPU timeline value that used each upload row (`0` = free/unused,
    /// [`ROW_IN_USE`] = reserved by a submitter that has not yet recorded).
    ///
    /// Reuse waits for this value on the context timeline semaphore — backpressure
    /// when CPU submission outruns GPU consumption of the finite ring.
    pub last_token_for_row: [AtomicU64; FRAME_TABLE_ROWS as usize],
}

/// Stub frame table for the synthetic device-owner context (never used for recording).
pub fn device_owner_frame_table_stub() -> SharedContextFrameTable {
    use std::sync::Arc;
    Arc::new(ContextFrameTable {
        selector: 0,
        device_table: 0,
        selector_slot: 0,
        table_slot: 0,
        staging: sys::Buffer::NULL,
        staging_memory: sys::DeviceMemory::NULL,
        staging_mapped: 0,
        submission_counter: AtomicU32::new(0),
        last_token_for_row: std::array::from_fn(|_| AtomicU64::new(0)),
    })
}

/// Reserve user bindless slots once per device (low protocol slots stay unused).
pub fn reserve_device_bindless_slots(ld: &LogicalDevice) {
    ld.resource_registry
        .ensure_storage_start(FRAME_TABLE_USER_SLOT_BASE);
}

/// Create per-context frame-table buffers at per-context bindless storage slots.
///
/// Slots come from the device's descriptor registry (like any other buffer), so
/// concurrent contexts never share mutable descriptor slots and no rebinding at
/// execute time is needed. The slot indices reach shaders via push constants
/// (`_rs1`/`_rs2`).
pub fn init_context(
    state: &VulkanState,
    instance: &sys::Instance,
    device_handle: super::DeviceHandle,
    ld: &LogicalDevice,
) -> Result<SharedContextFrameTable> {
    let (selector, selector_slot) =
        create_scattered_u32_buffer_registered(state, instance, device_handle, ld, 1)?;
    let (device_table, table_slot) = create_scattered_u32_buffer_registered(
        state,
        instance,
        device_handle,
        ld,
        sat_u32(FRAME_TABLE_TABLE_U32S),
    )
    .inspect_err(|_| {
        release_registered_buffers(state, ld, &[selector]);
    })?;

    let (staging, staging_memory, staging_mapped) = create_upload_table_buffer(instance, ld)
        .inspect_err(|_| {
            release_registered_buffers(state, ld, &[selector, device_table]);
        })?;

    for handle in [selector, device_table] {
        state
            .resources
            .buffers
            .write_unpoisoned()
            .entries
            .get_mut(&handle)
            .context("frame table buffer missing from registry")?
            .element_stride = Some(4);
    }

    let ft = SharedContextFrameTable::new(ContextFrameTable {
        selector,
        device_table,
        selector_slot,
        table_slot,
        staging,
        staging_memory,
        staging_mapped,
        submission_counter: AtomicU32::new(0),
        last_token_for_row: std::array::from_fn(|_| AtomicU64::new(0)),
    });

    let buffers = state.resources.buffers.read_unpoisoned();
    if let Err(e) = bind_to_bindless_heap(ld, &ft, &buffers.entries) {
        destroy_context(state, ld, &ft);
        return Err(e);
    }
    drop(buffers);

    Ok(ft)
}

/// Lazy-init the device-owned frame table used by legacy `render_to_target`.
#[cfg_attr(
    not(any(test, target_os = "macos", target_os = "ios")),
    expect(
        dead_code,
        reason = "legacy render_to_target path retained for backend parity"
    )
)]
pub fn ensure_legacy_frame_table(
    state: &VulkanState,
    instance: &sys::Instance,
    device_handle: super::DeviceHandle,
) -> Result<SharedContextFrameTable> {
    let ld = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?
        .clone();
    let mut guard = ld.legacy_frame_table.lock_unpoisoned();
    if let Some(ft) = guard.as_ref() {
        return Ok(std::sync::Arc::clone(ft));
    }
    let ft = init_context(state, instance, device_handle, &ld)?;
    *guard = Some(std::sync::Arc::clone(&ft));
    drop(guard);
    Ok(ft)
}

/// Write this context's selector/table descriptors at its per-context slots.
///
/// Called once at context init. Each context owns disjoint heap indices from the
/// registry, so concurrent inits may write the shared descriptor set safely
/// (non-overlapping bindings). No rebinding at execute time is ever needed.
pub fn bind_to_bindless_heap(
    ld: &LogicalDevice,
    ft: &ContextFrameTable,
    buffers: &HashMap<BufferHandle, BufferState>,
) -> Result<()> {
    let Some(descriptor_set) = ld.bindless_descriptor_set else {
        return Ok(());
    };
    let selector = buffers.get(&ft.selector).context("frame table selector")?;
    let device_table = buffers
        .get(&ft.device_table)
        .context("frame table device table")?;
    write_storage_at_slot(
        &ld.device,
        descriptor_set,
        ft.selector_slot,
        selector.buffer,
        4,
    );
    write_storage_at_slot(
        &ld.device,
        descriptor_set,
        ft.table_slot,
        device_table.buffer,
        (FRAME_TABLE_TABLE_U32S * 4) as u64,
    );
    Ok(())
}

fn write_storage_at_slot(
    device: &sys::Device,
    descriptor_set: sys::DescriptorSet,
    bindless_slot: u32,
    buffer: sys::Buffer,
    range: u64,
) {
    let buffer_info = sys::vk_plain!(sys::VkDescriptorBufferInfo {
        buffer: buffer.raw(),
        offset: 0,
        range: range.max(1)
    });
    let write = sys::vk_struct!(sys::VkWriteDescriptorSet {
        dstSet: descriptor_set.raw(),
        dstBinding: types::bindless_bindings::STORAGE_BUFFERS,
        dstArrayElement: bindless_slot,
        descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptorCount: sys::slice_len(std::slice::from_ref(&buffer_info)),
        pBufferInfo: sys::slice_ptr(std::slice::from_ref(&buffer_info))
    });
    unsafe {
        device.update_descriptor_sets(std::slice::from_ref(&write), &[]);
    }
}

/// Destroy per-context frame-table resources: staging, the selector and table
/// buffers, and their per-context bindless slots.
///
/// Caller guarantees the context's GPU work has fully retired.
pub fn destroy_context(state: &VulkanState, ld: &LogicalDevice, ft: &ContextFrameTable) {
    destroy_context_resources(&state.resources.buffers, ld, ft);
}

pub fn destroy_context_resources(
    buffers: &super::types::SharedBufferTable,
    ld: &LogicalDevice,
    ft: &ContextFrameTable,
) {
    unsafe {
        ld.device.destroy_buffer(ft.staging);
        ld.device.free_memory(ft.staging_memory);
    }
    let mut buffers_write = buffers.write_unpoisoned();
    for handle in [ft.selector, ft.device_table] {
        if let Some(entry) = buffers_write.entries.remove(&handle) {
            unsafe {
                ld.device.destroy_buffer(entry.buffer);
                ld.device.free_memory(entry.memory);
            }
        }
    }
    drop(buffers_write);
    let mut registry = ld.descriptors.lock_unpoisoned();
    registry.reclaim_buffer_slots(ft.selector);
    registry.reclaim_buffer_slots(ft.device_table);
}

/// Roll back buffer registry entries when [`init_context`] fails mid-flight.
fn release_registered_buffers(state: &VulkanState, ld: &LogicalDevice, handles: &[BufferHandle]) {
    let mut buffers = state.resources.buffers.write_unpoisoned();
    for &handle in handles {
        if let Some(entry) = buffers.entries.remove(&handle) {
            unsafe {
                ld.device.destroy_buffer(entry.buffer);
                ld.device.free_memory(entry.memory);
            }
        }
    }
    drop(buffers);
    let mut registry = ld.descriptors.lock_unpoisoned();
    for &handle in handles {
        registry.reclaim_buffer_slots(handle);
    }
}

fn create_upload_table_buffer(
    instance: &sys::Instance,
    ld: &LogicalDevice,
) -> Result<(sys::Buffer, sys::DeviceMemory, usize)> {
    let size = FRAME_TABLE_STAGING_BYTES.max(256);
    let qf = ld.concurrent_queue_families();
    let buffer_info = with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: size,
            usage: sys::BufferUsage::TRANSFER_SRC.bits()
        }),
        qf.as_ref(),
    );

    let buffer = unsafe { ld.device.create_buffer(&buffer_info) }
        .context("frame table staging create_buffer")?;

    let mem_requirements = unsafe { ld.device.get_buffer_memory_requirements(buffer) };
    let memory_type = find_memory_type(
        instance,
        ld.physical_device,
        mem_requirements.memoryTypeBits,
        sys::MemoryProperty::HOST_VISIBLE | sys::MemoryProperty::HOST_COHERENT,
    )
    .context("frame table staging find_memory_type")?;

    let alloc_info = sys::vk_struct!(sys::VkMemoryAllocateInfo {
        allocationSize: mem_requirements.size,
        memoryTypeIndex: memory_type
    });

    let memory = unsafe { ld.device.allocate_memory(&alloc_info) }
        .context("frame table staging allocate_memory")?;

    unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) }
        .context("frame table staging bind_buffer_memory")?;

    let mapped =
        unsafe { ld.map_memory2(memory, 0, size) }.context("frame table staging map_memory2")?;
    let ptr = mapped.cast::<u8>();
    if ptr.is_null() {
        anyhow::bail!("frame table staging map returned null");
    }

    Ok((buffer, memory, ptr as usize))
}

fn create_scattered_u32_buffer_registered(
    state: &VulkanState,
    instance: &sys::Instance,
    device_handle: super::DeviceHandle,
    ld: &LogicalDevice,
    num_u32s: u32,
) -> Result<(BufferHandle, u32)> {
    let logical_size = u64::from(num_u32s) * 4;
    let allocation_size = logical_size.max(256);

    let vk_usage = sys::BufferUsage::STORAGE_BUFFER
        | sys::BufferUsage::TRANSFER_SRC
        | sys::BufferUsage::TRANSFER_DST;

    let qf = ld.concurrent_queue_families();
    let buffer_info = with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: allocation_size,
            usage: vk_usage.bits()
        }),
        qf.as_ref(),
    );

    let buffer = unsafe { ld.device.create_buffer(&buffer_info) }
        .context("frame table buffer create_buffer")?;

    let mem_requirements = unsafe { ld.device.get_buffer_memory_requirements(buffer) };
    let memory_type = find_memory_type(
        instance,
        ld.physical_device,
        mem_requirements.memoryTypeBits,
        sys::MemoryProperty::DEVICE_LOCAL,
    )
    .context("frame table buffer find_memory_type")?;

    let alloc_info = sys::vk_struct!(sys::VkMemoryAllocateInfo {
        allocationSize: mem_requirements.size,
        memoryTypeIndex: memory_type
    });

    let memory = unsafe { ld.device.allocate_memory(&alloc_info) }
        .context("frame table buffer allocate_memory")?;

    unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) }
        .context("frame table buffer bind_buffer_memory")?;

    let handle = state.resources.buffers.write_unpoisoned().alloc_handle();
    let bindless_slot = ld.resource_registry.register_buffer(handle, true);
    state.resources.buffers.write_unpoisoned().entries.insert(
        handle,
        BufferState {
            device_handle,
            buffer,
            memory,
            size: logical_size,
            allocation_size,
            bindless_index: Some(bindless_slot),
            state: super::types::BufferStateFlags::STORAGE,
            element_stride: Some(4),
            staging_buffer: None,
            staging_memory: None,
            host_mapped: None,
            flags: crate::types::BufferFlags::empty(),
            sparse_block_size: 0,
            sparse_pages: Vec::new(),
            texture_copy_footprint: None,
        },
    );
    Ok((handle, bindless_slot))
}

/// `ALL_COMMANDS` covers ray-tracing shader stages without naming stages whose device features may be disabled.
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
        crate::backend::vulkan::utils::log_failed(
            device.cmd_pipeline_barrier2(cmd, &dep_info),
            "cmd_pipeline_barrier2",
        );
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
        crate::backend::vulkan::utils::log_failed(
            device.cmd_pipeline_barrier2(cmd, &dep_info),
            "cmd_pipeline_barrier2",
        );
    }
}

#[derive(Clone, Copy)]
struct TableCopyParams {
    row: u32,
    copy_u32s: usize,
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

/// Record the GPU timeline value that owns `row` after Signal (or `0` to abort a reservation).
pub fn record_submission(ft: &ContextFrameTable, row: u32, token: u64) {
    debug_assert!(
        token != ROW_IN_USE,
        "frame table row token must not be the in-use sentinel"
    );
    if let Some(last) = ft.last_token_for_row.get(row as usize) {
        last.store(token, Ordering::Release);
    } else {
        tracing::error!("frame table row {row} out of range");
    }
}

/// Clears [`ROW_IN_USE`] on drop unless [`Self::take`] / [`Self::commit`] runs first.
pub struct RowReservation<'a> {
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

/// Wait until `semaphore` has reached the prior token, then claim the row with [`ROW_IN_USE`].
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
        if prev == ROW_IN_USE {
            std::thread::yield_now();
            continue;
        }
        if prev > 0 {
            wait_for_timeline(device, semaphore, prev)?;
        }
        if ft
            .last_token_for_row
            .at(row as usize)?
            .compare_exchange(prev, ROW_IN_USE, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return Ok(());
        }
    }
}

/// Legacy path has no timeline; prior users must [`record_submission`](`0`) after `queue_wait_idle`.
#[cfg_attr(
    not(any(test, target_os = "macos", target_os = "ios")),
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
        if prev == ROW_IN_USE {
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

/// CPU staging write before a submission (row bump + table bytes; GPU copy is in the CB).
///
/// When the ring wraps onto a row still referenced by in-flight GPU work, this blocks on
/// that work's timeline value (bounded pipeline backpressure) before overwriting upload bytes.
fn write_staging_for_submission(
    contexts: &SharedContextMap,
    ld: &super::types::LogicalDevice,
    ctx: super::ContextHandle,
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

/// CPU staging write for legacy standalone render (no context eviction).
#[cfg_attr(
    not(any(test, target_os = "macos", target_os = "ios")),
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

/// CPU staging write + GPU copy prologue for legacy `render_to_target`.
#[cfg_attr(
    not(any(test, target_os = "macos", target_os = "ios")),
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
    record_table_copies(
        frame_table,
        buffers,
        ld,
        cmd,
        TableCopyParams {
            row,
            copy_u32s,
            copy_selector: true,
            on_graphics_queue: true,
        },
    )?;
    Ok(row)
}

/// GPU resources used when recording a frame-table prologue into a command buffer.
#[derive(Clone, Copy)]
pub struct PrologueRecording<'a> {
    pub frame_table: &'a ContextFrameTable,
    pub buffers: &'a SharedBufferTable,
    pub ld: &'a LogicalDevice,
    pub cmd: sys::CommandBuffer,
    pub on_graphics_queue: bool,
}

/// CPU staging write + GPU copy prologue.
///
/// The prologue copies the active row index into this context's selector buffer.
/// That buffer is shared across all command buffers on the context; correctness
/// assumes every submission for the context runs on the same FIFO queue so
/// command buffers retire in submit order and a later prologue cannot clobber
/// the selector while an earlier buffer's dispatches are still executing.
pub fn record_prologue(
    contexts: &SharedContextMap,
    ctx: super::ContextHandle,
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
    record_table_copies(
        frame_table,
        buffers,
        ld,
        cmd,
        TableCopyParams {
            row,
            copy_u32s,
            copy_selector: true,
            on_graphics_queue,
        },
    )?;
    Ok(row)
}

/// Refresh the active row in the device-local table without advancing the selector.
pub fn sync_table_row_to_device(
    frame_table: &SharedContextFrameTable,
    buffers: &SharedBufferTable,
    ld: &LogicalDevice,
    cmd: sys::CommandBuffer,
    data: &[u32],
    row: u32,
    on_graphics_queue: bool,
) -> Result<()> {
    let row_u32s = FRAME_TABLE_ROW_STRIDE as usize;
    let copy_u32s = data.len().min(row_u32s).min(FRAME_TABLE_TABLE_U32S);
    let staging_ptr = frame_table.staging_mapped as *mut u32;
    unsafe {
        let payload_dst = staging_ptr
            .add(crate::frame_table::FRAME_TABLE_STAGING_SELECTOR_U32S + row as usize * row_u32s);
        std::ptr::copy_nonoverlapping(data.as_ptr(), payload_dst, copy_u32s);
        std::ptr::write(staging_ptr.add(row as usize), row);
    }
    record_table_copies(
        frame_table,
        buffers,
        ld,
        cmd,
        TableCopyParams {
            row,
            copy_u32s,
            copy_selector: false,
            on_graphics_queue,
        },
    )?;
    Ok(())
}

/// Lower render commands and build staging for standalone render passes (not graph submit).
pub fn prepare_render_commands(
    validation: crate::validation_env::Validation,
    buffers: &SharedBufferTable,
    pipelines: &SharedPipelineTable,
    commands: &[crate::backend::RenderCommand],
) -> Result<(Vec<u32>, Vec<crate::backend::RenderCommand>, bool)> {
    use crate::backend::RenderCommand;
    use crate::frame_table::FrameTableStaging;

    crate::backend::with_layout_validation(validation, || {
        crate::backend::validate_render_pass_bind_resources(
            commands,
            |h| {
                pipelines.read_unpoisoned().entries.get(&h).map(|p| {
                    (
                        p.binding_element_strides.clone(),
                        p.shader_debug_name.clone(),
                    )
                })
            },
            |h| {
                buffers
                    .read_unpoisoned()
                    .entries
                    .get(&h)
                    .and_then(|b| b.element_stride)
            },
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
                        buffers
                            .read_unpoisoned()
                            .entries
                            .get(h)
                            .and_then(|b| b.bindless_index)
                            .with_context(|| {
                                format!("BindResources: buffer handle {h:?} has no bindless index")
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

/// Merge graph-level staging with render-local staging for row refresh after an
/// earlier prologue in the same command buffer.
pub fn merge_staging_for_render_sync(graph: &[u32], render: &[u32]) -> Vec<u32> {
    let len = graph.len().max(render.len()).min(FRAME_TABLE_TABLE_U32S);
    let mut merged = vec![0u32; len];
    for (i, slot) in merged.iter_mut().enumerate().take(len) {
        *slot = graph.get(i).copied().unwrap_or(0);
        if let Some(&value) = render.get(i).filter(|&&v| v != 0) {
            *slot = value;
        }
    }
    merged
}

pub fn extract_staging_from_graph(
    commands: &[crate::backend::GraphCommand],
) -> Option<std::sync::Arc<[u32]>> {
    commands.iter().find_map(|c| match c {
        crate::backend::GraphCommand::Compute(GpuCommand::FrameTableStaging { data }) => {
            Some(std::sync::Arc::clone(data))
        }
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_staging_overlays_render_indices_without_dropping_compute() {
        let graph = vec![7u32];
        let render = vec![0u32, 42];
        let merged = merge_staging_for_render_sync(&graph, &render);
        assert_eq!(merged[0], 7);
        assert_eq!(merged[1], 42);
    }
}
