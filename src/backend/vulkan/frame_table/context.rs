use super::super::BufferHandle;
use super::super::types::{self, BufferState, LogicalDevice, SharedContextFrameTable, VulkanState};
use super::super::utils::{find_memory_type, with_buffer_sharing};
use crate::backend::vulkan::sys;
use crate::checked::sat_u32;
use crate::frame_table::{
    FRAME_TABLE_ROWS, FRAME_TABLE_STAGING_BYTES, FRAME_TABLE_TABLE_U32S, FRAME_TABLE_USER_SLOT_BASE,
};
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64};

pub struct ContextFrameTable {
    pub selector: BufferHandle,
    pub device_table: BufferHandle,
    /// Bindless slot of the selector cell (shader `_rs1`).
    pub selector_slot: u32,
    /// Bindless slot of the device-local table (shader `_rs2`).
    pub table_slot: u32,
    pub staging: sys::Buffer,
    pub staging_memory: sys::DeviceMemory,
    pub staging_mapped: usize,
    pub submission_counter: AtomicU32,
    /// Last timeline value per row (`0` free, `ROW_IN_USE` reserved). Reuse waits
    /// on it: backpressure when submission outruns the finite ring.
    pub last_token_for_row: [AtomicU64; FRAME_TABLE_ROWS as usize],
}

/// Stub for the device-owner context; never used for recording.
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

/// Reserves user slots once per device; low protocol slots stay unused.
pub fn reserve_device_bindless_slots(ld: &LogicalDevice) {
    ld.resource_registry
        .ensure_storage_start(FRAME_TABLE_USER_SLOT_BASE);
}

/// Per-context slots from the registry, so contexts never share descriptor
/// slots and no rebinding at execute time is needed (`_rs1`/`_rs2` via push constants).
pub fn init_context(
    state: &VulkanState,
    instance: &sys::Instance,
    device_handle: super::super::DeviceHandle,
    ld: &LogicalDevice,
) -> Result<SharedContextFrameTable> {
    ld.drain_slot_reclamations(&state.contexts.map, device_handle);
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

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "legacy render_to_target path retained for backend parity"
    )
)]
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
    let ft = init_context(state, instance, device_handle, &ld)?;
    *guard = Some(std::sync::Arc::clone(&ft));
    drop(guard);
    Ok(ft)
}

/// Contexts own disjoint heap indices, so concurrent inits may write the shared
/// descriptor set (non-overlapping bindings).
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

/// Caller guarantees the context's GPU work has fully retired.
pub fn destroy_context(state: &VulkanState, ld: &LogicalDevice, ft: &ContextFrameTable) {
    destroy_context_resources(&state.resources.buffers, ld, ft);
}

pub fn destroy_context_resources(
    buffers: &super::super::types::SharedBufferTable,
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
    registry.reclaim_buffer_slots(ft.selector, &[]);
    registry.reclaim_buffer_slots(ft.device_table, &[]);
}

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
        registry.reclaim_buffer_slots(handle, &[]);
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
    let bound = (|| -> Result<(sys::DeviceMemory, usize)> {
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
        let mapped = (|| -> Result<usize> {
            unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) }
                .context("frame table staging bind_buffer_memory")?;
            let mapped = unsafe { ld.map_memory2(memory, 0, size) }
                .context("frame table staging map_memory2")?;
            let ptr = mapped.cast::<u8>();
            if ptr.is_null() {
                anyhow::bail!("frame table staging map returned null");
            }
            Ok(ptr as usize)
        })();
        match mapped {
            Ok(ptr) => Ok((memory, ptr)),
            Err(error) => {
                unsafe { ld.device.free_memory(memory) };
                Err(error)
            }
        }
    })();
    match bound {
        Ok((memory, ptr)) => Ok((buffer, memory, ptr)),
        Err(error) => {
            unsafe { ld.device.destroy_buffer(buffer) };
            Err(error)
        }
    }
}

fn create_scattered_u32_buffer_registered(
    state: &VulkanState,
    instance: &sys::Instance,
    device_handle: super::super::DeviceHandle,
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
    let bound = (|| -> Result<sys::DeviceMemory> {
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
        if let Err(error) = unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe { ld.device.free_memory(memory) };
            return Err(anyhow::Error::from(error).context("frame table buffer bind_buffer_memory"));
        }
        Ok(memory)
    })();
    let memory = match bound {
        Ok(memory) => memory,
        Err(error) => {
            unsafe { ld.device.destroy_buffer(buffer) };
            return Err(error);
        }
    };

    let handle = state.resources.buffers.write_unpoisoned().alloc_handle();
    let bindless_slot = match ld.resource_registry.register_buffer(handle, true) {
        Ok(slot) => slot,
        Err(error) => {
            unsafe {
                ld.device.destroy_buffer(buffer);
                ld.device.free_memory(memory);
            }
            return Err(error);
        }
    };
    state.resources.buffers.write_unpoisoned().entries.insert(
        handle,
        BufferState {
            device_handle,
            buffer,
            memory,
            size: logical_size,
            allocation_size,
            bindless_index: Some(bindless_slot),
            state: super::super::types::BufferStateFlags::STORAGE,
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
