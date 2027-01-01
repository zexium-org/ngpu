use super::super::BufferHandle;
use super::super::types::{
    self, BufferState, LogicalDevice, SharedBufferTable, SharedContextFrameTable, VulkanState,
};
use super::super::utils::{find_memory_type, with_buffer_sharing};
use crate::backend::vulkan::sys;
use crate::frame_table::{
    FRAME_TABLE_USER_SLOT_BASE, RowChoice, RowState, choose_row, row_capacity_words,
};
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};
use std::sync::Mutex;

/// One segment's frame-table row: an independent device buffer with its
/// own bindless slot plus a host-visible staging buffer of the same
/// capacity. Rows are created on demand, grown (power-of-two) only
/// after their last submission token completed, and retained for reuse
/// without a fixed count; retained-memory bounds belong to the
/// in-flight budget, not to row exhaustion.
pub struct FrameTableRow {
    device_table: BufferHandle,
    pub table_slot: u32,
    staging: sys::Buffer,
    staging_memory: sys::DeviceMemory,
    staging_mapped: usize,
    capacity_words: usize,
    state: RowState,
}

pub struct ContextFrameTable {
    rows: Mutex<Vec<FrameTableRow>>,
}

/// A reserved row, copied out so recording needs no lock. The row stays
/// `Reserved` until [`ContextFrameTable::record_submission`] stores
/// the submission token (or `0` on abort).
#[derive(Clone, Copy)]
pub struct AcquiredRow {
    pub index: u32,
    pub table_slot: u32,
    pub staging: sys::Buffer,
    pub staging_mapped: usize,
    pub device_buffer: sys::Buffer,
}

impl ContextFrameTable {
    const fn empty() -> Self {
        Self {
            rows: Mutex::new(Vec::new()),
        }
    }

    /// Slots of every retained row, for slot-usage recording.
    pub fn row_slots(&self) -> Vec<u32> {
        self.rows
            .lock_unpoisoned()
            .iter()
            .map(|row| row.table_slot)
            .collect()
    }

    /// Records the owning timeline value for `row` (`0` aborts a reservation).
    pub fn record_submission(&self, row: u32, token: u64) {
        let mut rows = self.rows.lock_unpoisoned();
        if let Some(row) = rows.get_mut(row as usize) {
            row.state = RowState::Free(token);
        } else {
            tracing::error!("frame table row {row} out of range");
        }
    }
}

/// Stub for the device-owner context; never used for recording.
pub fn device_owner_frame_table_stub() -> SharedContextFrameTable {
    SharedContextFrameTable::new(ContextFrameTable::empty())
}

/// Reserves user slots once per device; low protocol slots stay unused.
pub fn reserve_device_bindless_slots(ld: &LogicalDevice) {
    ld.resource_registry
        .ensure_storage_start(FRAME_TABLE_USER_SLOT_BASE);
}

/// Rows allocate lazily at first segment, sized from actual staging
/// length; context creation itself allocates no table or staging.
pub fn init_context(
    _state: &VulkanState,
    _instance: &sys::Instance,
    _device_handle: super::super::DeviceHandle,
    _ld: &LogicalDevice,
) -> SharedContextFrameTable {
    SharedContextFrameTable::new(ContextFrameTable::empty())
}

pub fn ensure_legacy_frame_table(
    state: &VulkanState,
    instance: &sys::Instance,
    device_handle: super::super::DeviceHandle,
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
    let ft = init_context(state, instance, device_handle, &ld);
    *guard = Some(std::sync::Arc::clone(&ft));
    drop(guard);
    Ok(ft)
}

/// Dependencies for creating/growing a row at prologue time.
#[derive(Clone, Copy)]
pub struct RowDeps<'a> {
    pub instance: &'a sys::Instance,
    pub device_handle: super::super::DeviceHandle,
    pub ld: &'a LogicalDevice,
    pub buffers: &'a SharedBufferTable,
}

/// Reserve a row holding `needed_words` at timeline position
/// `completed`. Reuses a token-completed row when one fits, grows a
/// token-completed row when none fits, and otherwise allocates a new
/// row — never waits for in-flight rows. Growth re-points the row's
/// descriptor at a larger buffer, which is safe exactly because the
/// row's token completed: no in-flight submission reads that slot.
pub fn acquire_row(
    ft: &ContextFrameTable,
    deps: RowDeps<'_>,
    needed_words: usize,
    completed: u64,
) -> Result<AcquiredRow> {
    let mut rows = ft.rows.lock_unpoisoned();
    let choice = choose_row(
        rows.iter().map(|row| (row.capacity_words, row.state)),
        needed_words,
        completed,
    );
    let index = match choice {
        RowChoice::Reuse(index) => index,
        RowChoice::Grow(index) => {
            let row = rows
                .get_mut(index)
                .context("frame table row index out of range")?;
            grow_row(row, deps, row_capacity_words(needed_words))?;
            index
        }
        RowChoice::Add => {
            rows.push(create_row(deps, row_capacity_words(needed_words))?);
            rows.len() - 1
        }
    };
    let row = rows
        .get_mut(index)
        .context("frame table row index out of range")?;
    row.state = RowState::Reserved;
    let (device_table, table_slot, staging, staging_mapped) = (
        row.device_table,
        row.table_slot,
        row.staging,
        row.staging_mapped,
    );
    drop(rows);
    let buffers = deps.buffers.read_unpoisoned();
    let device_buffer = buffers
        .entries
        .get(&device_table)
        .context("frame table row buffer missing from registry")?
        .buffer;
    drop(buffers);
    Ok(AcquiredRow {
        index: u32::try_from(index).context("frame table row index overflow")?,
        table_slot,
        staging,
        staging_mapped,
        device_buffer,
    })
}

fn create_row(deps: RowDeps<'_>, capacity_words: usize) -> Result<FrameTableRow> {
    let bytes = (capacity_words as u64) * 4;
    let (staging, staging_memory, staging_mapped) = create_staging_buffer(deps, bytes)?;
    let created = (|| -> Result<(BufferHandle, u32, sys::Buffer, sys::DeviceMemory)> {
        let (device_buffer, device_memory) = create_device_buffer(deps, bytes)?;
        let handle = deps.buffers.write_unpoisoned().alloc_handle();
        let table_slot = match deps.ld.resource_registry.register_buffer(handle, true) {
            Ok(slot) => slot,
            Err(error) => {
                destroy_raw_buffer(deps.ld, device_buffer, device_memory);
                return Err(error);
            }
        };
        deps.buffers.write_unpoisoned().entries.insert(
            handle,
            BufferState {
                device_handle: deps.device_handle,
                buffer: device_buffer,
                memory: device_memory,
                size: bytes,
                allocation_size: bytes.max(256),
                bindless_index: Some(table_slot),
                state: types::BufferStateFlags::STORAGE,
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
        Ok((handle, table_slot, device_buffer, device_memory))
    })();
    let (device_table, table_slot, device_buffer, _device_memory) = match created {
        Ok(parts) => parts,
        Err(error) => {
            destroy_raw_buffer(deps.ld, staging, staging_memory);
            return Err(error);
        }
    };
    write_storage_at_slot(deps.ld, table_slot, device_buffer, bytes);
    Ok(FrameTableRow {
        device_table,
        table_slot,
        staging,
        staging_memory,
        staging_mapped,
        capacity_words,
        state: RowState::Free(0),
    })
}

/// Replace a token-completed row's buffers with larger ones, keeping
/// its handle and descriptor slot. On failure the row is unchanged.
fn grow_row(row: &mut FrameTableRow, deps: RowDeps<'_>, capacity_words: usize) -> Result<()> {
    let bytes = (capacity_words as u64) * 4;
    let (staging, staging_memory, staging_mapped) = create_staging_buffer(deps, bytes)?;
    let (device_buffer, device_memory) = match create_device_buffer(deps, bytes) {
        Ok(parts) => parts,
        Err(error) => {
            destroy_raw_buffer(deps.ld, staging, staging_memory);
            return Err(error);
        }
    };
    let old_staging = std::mem::replace(&mut row.staging, staging);
    let old_staging_memory = std::mem::replace(&mut row.staging_memory, staging_memory);
    row.staging_mapped = staging_mapped;
    row.capacity_words = capacity_words;
    {
        let mut buffers = deps.buffers.write_unpoisoned();
        if let Some(entry) = buffers.entries.get_mut(&row.device_table) {
            let old_buffer = std::mem::replace(&mut entry.buffer, device_buffer);
            let old_memory = std::mem::replace(&mut entry.memory, device_memory);
            entry.size = bytes;
            entry.allocation_size = bytes.max(256);
            drop(buffers);
            destroy_raw_buffer(deps.ld, old_buffer, old_memory);
        } else {
            drop(buffers);
            destroy_raw_buffer(deps.ld, device_buffer, device_memory);
            anyhow::bail!("frame table row buffer missing from registry");
        }
    }
    destroy_raw_buffer(deps.ld, old_staging, old_staging_memory);
    write_storage_at_slot(deps.ld, row.table_slot, device_buffer, bytes);
    Ok(())
}

fn write_storage_at_slot(ld: &LogicalDevice, bindless_slot: u32, buffer: sys::Buffer, range: u64) {
    let Some(descriptor_set) = ld.bindless_descriptor_set else {
        return;
    };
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
        ld.device
            .update_descriptor_sets(std::slice::from_ref(&write), &[]);
    }
}

fn destroy_raw_buffer(ld: &LogicalDevice, buffer: sys::Buffer, memory: sys::DeviceMemory) {
    unsafe {
        ld.device.destroy_buffer(buffer);
        ld.device.free_memory(memory);
    }
}

/// Caller guarantees the context's GPU work has fully retired.
pub fn destroy_context(state: &VulkanState, ld: &LogicalDevice, ft: &ContextFrameTable) {
    destroy_context_resources(&state.resources.buffers, ld, ft);
}

pub fn destroy_context_resources(
    buffers: &SharedBufferTable,
    ld: &LogicalDevice,
    ft: &ContextFrameTable,
) {
    let rows = std::mem::take(&mut *ft.rows.lock_unpoisoned());
    let mut buffers_write = buffers.write_unpoisoned();
    let mut handles = Vec::with_capacity(rows.len());
    for row in rows {
        destroy_raw_buffer(ld, row.staging, row.staging_memory);
        if let Some(entry) = buffers_write.entries.remove(&row.device_table) {
            destroy_raw_buffer(ld, entry.buffer, entry.memory);
        }
        handles.push(row.device_table);
    }
    drop(buffers_write);
    let mut registry = ld.descriptors.lock_unpoisoned();
    for handle in handles {
        registry.reclaim_buffer_slots(handle, &[]);
    }
}

fn create_staging_buffer(
    deps: RowDeps<'_>,
    bytes: u64,
) -> Result<(sys::Buffer, sys::DeviceMemory, usize)> {
    let size = bytes.max(256);
    let (buffer, memory) = create_raw_buffer(
        deps,
        size,
        sys::BufferUsage::TRANSFER_SRC.bits(),
        sys::MemoryProperty::HOST_VISIBLE | sys::MemoryProperty::HOST_COHERENT,
    )?;
    let mapped = unsafe { deps.ld.map_memory2(memory, 0, size) }
        .context("frame table staging map_memory2")
        .and_then(|ptr| {
            let ptr = ptr.cast::<u8>();
            if ptr.is_null() {
                anyhow::bail!("frame table staging map returned null");
            }
            Ok(ptr as usize)
        });
    match mapped {
        Ok(ptr) => Ok((buffer, memory, ptr)),
        Err(error) => {
            destroy_raw_buffer(deps.ld, buffer, memory);
            Err(error)
        }
    }
}

fn create_device_buffer(deps: RowDeps<'_>, bytes: u64) -> Result<(sys::Buffer, sys::DeviceMemory)> {
    let usage = sys::BufferUsage::STORAGE_BUFFER
        | sys::BufferUsage::TRANSFER_SRC
        | sys::BufferUsage::TRANSFER_DST;
    create_raw_buffer(
        deps,
        bytes.max(256),
        usage.bits(),
        sys::MemoryProperty::DEVICE_LOCAL,
    )
}

fn create_raw_buffer(
    deps: RowDeps<'_>,
    size: u64,
    usage: u32,
    memory_properties: sys::MemoryProperty,
) -> Result<(sys::Buffer, sys::DeviceMemory)> {
    let qf = deps.ld.concurrent_queue_families();
    let buffer_info = with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: size,
            usage: usage
        }),
        qf.as_ref(),
    );
    let buffer = unsafe { deps.ld.device.create_buffer(&buffer_info) }
        .context("frame table create_buffer")?;
    let bound = (|| -> Result<sys::DeviceMemory> {
        let mem_requirements = unsafe { deps.ld.device.get_buffer_memory_requirements(buffer) };
        let memory_type = find_memory_type(
            deps.instance,
            deps.ld.physical_device,
            mem_requirements.memoryTypeBits,
            memory_properties,
        )
        .context("frame table find_memory_type")?;
        let alloc_info = sys::vk_struct!(sys::VkMemoryAllocateInfo {
            allocationSize: mem_requirements.size,
            memoryTypeIndex: memory_type
        });
        let memory = unsafe { deps.ld.device.allocate_memory(&alloc_info) }
            .context("frame table allocate_memory")?;
        if let Err(error) = unsafe { deps.ld.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe { deps.ld.device.free_memory(memory) };
            return Err(anyhow::Error::from(error).context("frame table bind_buffer_memory"));
        }
        Ok(memory)
    })();
    match bound {
        Ok(memory) => Ok((buffer, memory)),
        Err(error) => {
            unsafe { deps.ld.device.destroy_buffer(buffer) };
            Err(error)
        }
    }
}
