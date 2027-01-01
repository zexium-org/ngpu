use super::super::types::{self, BufferState, BufferStateFlags, SharedBufferTable};
use super::super::utils::{find_memory_type, with_buffer_sharing};
use super::super::{BufferHandle, DeviceHandle};
use crate::backend::BufferKind;
use crate::backend::vulkan::sys;
use crate::handle_map::HandleMapExt;
use crate::sync::RwLockExt;
use crate::types::BufferFlags;
use anyhow::{Context, Result};

use std::collections::HashMap;

fn apply_accel_input_usage(vk_usage: &mut sys::BufferUsage, flags: BufferFlags) {
    if flags.contains(BufferFlags::ACCEL_INPUT) {
        *vk_usage |= sys::BufferUsage::SHADER_DEVICE_ADDRESS
            | sys::BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    }
}

fn allocate_buffer_memory(
    logical_device: &types::LogicalDevice,
    mem_requirements: sys::VkMemoryRequirements,
    memory_type: u32,
    device_address: bool,
) -> Result<sys::DeviceMemory> {
    let mut bda = sys::vk_struct!(sys::VkMemoryAllocateFlagsInfo {
        flags: sys::MemoryAllocate::DEVICE_ADDRESS.bits()
    });
    let alloc_info = sys::chain!(sys::vk_struct!(sys::VkMemoryAllocateInfo {
        allocationSize: mem_requirements.size,
        memoryTypeIndex: memory_type
    }));
    let alloc_info = if device_address {
        alloc_info.push(&mut bda)
    } else {
        alloc_info
    };
    Ok(unsafe { logical_device.device.allocate_memory(&alloc_info) }?)
}

fn usage_for_kind(
    access: BufferKind,
    logical_size: u64,
    flags: BufferFlags,
) -> (sys::BufferUsage, bool) {
    let mut usage = sys::BufferUsage::TRANSFER_SRC | sys::BufferUsage::TRANSFER_DST;
    let is_storage = match access {
        BufferKind::Scattered => {
            usage |= sys::BufferUsage::STORAGE_BUFFER
                | sys::BufferUsage::VERTEX_BUFFER
                | sys::BufferUsage::INDEX_BUFFER;
            if logical_size >= 12 {
                usage |= sys::BufferUsage::INDIRECT_BUFFER;
            }
            true
        }
        BufferKind::Broadcast => {
            usage |= sys::BufferUsage::UNIFORM_BUFFER;
            false
        }
    };
    apply_accel_input_usage(&mut usage, flags);
    (usage, is_storage)
}

fn validate_cpu_flags(flags: BufferFlags, is_storage: bool) -> Result<()> {
    let readable = flags.contains(BufferFlags::CPU_READABLE);
    let writable = flags.contains(BufferFlags::CPU_WRITABLE);
    if readable && !is_storage {
        anyhow::bail!(
            "BufferFlags::CPU_READABLE is only valid for BufferKind::Scattered (storage) buffers"
        );
    }
    if writable && !is_storage {
        anyhow::bail!(
            "BufferFlags::CPU_WRITABLE is only valid for BufferKind::Scattered (storage) buffers"
        );
    }
    if writable && (readable || flags.contains(BufferFlags::GPU_ONLY)) {
        anyhow::bail!("BufferFlags::CPU_WRITABLE cannot be combined with CPU_READABLE or GPU_ONLY");
    }
    Ok(())
}

fn write_bindless_buffer(
    ld: &types::LogicalDevice,
    descriptor_set: sys::DescriptorSet,
    buffer: sys::Buffer,
    index: u32,
    is_storage: bool,
    logical_size: u64,
) {
    let info = sys::vk_plain!(sys::VkDescriptorBufferInfo {
        buffer: buffer.raw(),
        offset: 0,
        range: descriptor_range(ld, is_storage, logical_size)
    });
    let (binding, descriptor_type) = if is_storage {
        (
            types::bindless_bindings::STORAGE_BUFFERS,
            sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_BUFFER,
        )
    } else {
        (
            types::bindless_bindings::UNIFORM_BUFFERS,
            sys::VkDescriptorType::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        )
    };
    let write = sys::vk_struct!(sys::VkWriteDescriptorSet {
        dstSet: descriptor_set.raw(),
        dstBinding: binding,
        dstArrayElement: index,
        descriptorType: descriptor_type,
        descriptorCount: sys::slice_len(std::slice::from_ref(&info)),
        pBufferInfo: sys::slice_ptr(std::slice::from_ref(&info))
    });
    unsafe {
        ld.device
            .update_descriptor_sets(std::slice::from_ref(&write), &[]);
    }
}

/// Signals `Oversubscribed` on memory-allocation failure only.
fn create_bound_buffer(
    instance: &sys::Instance,
    ld: &types::LogicalDevice,
    allocation_size: u64,
    usage: sys::BufferUsage,
    is_storage: bool,
    cpu_accessible: bool,
    accel_input: bool,
) -> Result<(sys::Buffer, sys::DeviceMemory)> {
    let qf = ld.concurrent_queue_families();
    let buffer_info = with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: allocation_size,
            usage: usage.bits()
        }),
        qf.as_ref(),
    );
    let buffer =
        unsafe { ld.device.create_buffer(&buffer_info) }.context("Failed to create buffer")?;
    let mem_requirements = unsafe { ld.device.get_buffer_memory_requirements(buffer) };
    // Requirements can exceed the requested size (alignment padding).
    if let Err(error) = ld.limits.validate_memory_allocation(mem_requirements.size) {
        unsafe { ld.device.destroy_buffer(buffer) };
        return Err(error);
    }

    let desired_flags = if is_storage && !cpu_accessible {
        sys::MemoryProperty::DEVICE_LOCAL
    } else {
        sys::MemoryProperty::HOST_VISIBLE | sys::MemoryProperty::HOST_COHERENT
    };
    let bound = (|| -> Result<sys::DeviceMemory> {
        let memory_type = find_memory_type(
            instance,
            ld.physical_device,
            mem_requirements.memoryTypeBits,
            desired_flags,
        )
        .context("Failed to find suitable memory type")?;
        let memory = allocate_buffer_memory(ld, mem_requirements, memory_type, accel_input)
            .inspect_err(|_e| {
                crate::signal::push_sync_signal(crate::signal::Signal::Oversubscribed {
                    reason: crate::signal::OversubscribedReason::BufferHeap,
                    size_hint: mem_requirements.size,
                });
            })
            .context("Failed to allocate buffer memory")?;
        if let Err(error) = unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe { ld.device.free_memory(memory) };
            return Err(anyhow::Error::from(error).context("Failed to bind buffer memory"));
        }
        Ok(memory)
    })();
    match bound {
        Ok(memory) => Ok((buffer, memory)),
        Err(error) => {
            unsafe { ld.device.destroy_buffer(buffer) };
            Err(error)
        }
    }
}

/// Maps CPU-accessible storage memory; on failure destroys the unpublished
/// buffer and frees its memory.
fn map_host_memory(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    device_handle: DeviceHandle,
    logical_device: &types::LogicalDevice,
    (buffer, memory, allocation_size): (sys::Buffer, sys::DeviceMemory, u64),
    cpu_accessible_storage: bool,
) -> Result<Option<usize>> {
    if !cpu_accessible_storage {
        return Ok(None);
    }
    let mapped = (|| -> Result<usize> {
        let device = devices
            .get(&device_handle)
            .context("Buffer's device is invalid for host map")?;
        let ptr = unsafe { device.map_memory2(memory, 0, allocation_size) }
            .context("Failed to map CPU_READABLE buffer memory")?;
        let p = ptr.cast::<u8>();
        if p.is_null() {
            anyhow::bail!("map_memory2 returned null for CPU_READABLE buffer");
        }
        Ok(p as usize)
    })();
    match mapped {
        Ok(ptr) => Ok(Some(ptr)),
        Err(error) => {
            unsafe {
                logical_device.device.destroy_buffer(buffer);
                logical_device.device.free_memory(memory);
            }
            Err(error)
        }
    }
}

#[expect(clippy::too_many_arguments)]
pub(in crate::backend::vulkan) fn create(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    buffers: &SharedBufferTable,
    instance: &sys::Instance,
    device_handle: DeviceHandle,
    logical_size: u64,
    allocation_size: u64,
    access: BufferKind,
    element_stride: Option<u32>,
    flags: BufferFlags,
) -> Result<BufferHandle> {
    assert!(logical_size <= allocation_size);
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    logical_device.limits.validate_buffer(
        allocation_size,
        logical_size,
        matches!(access, BufferKind::Broadcast),
    )?;
    let (vk_usage, is_storage) = usage_for_kind(access, logical_size, flags);
    let cpu_readable = flags.contains(BufferFlags::CPU_READABLE);
    let cpu_writable = flags.contains(BufferFlags::CPU_WRITABLE);
    validate_cpu_flags(flags, is_storage)?;

    let bindless_descriptor_set = logical_device.bindless_descriptor_set;

    let (buffer, memory) = create_bound_buffer(
        instance,
        logical_device,
        allocation_size,
        vk_usage,
        is_storage,
        cpu_readable || cpu_writable,
        flags.contains(BufferFlags::ACCEL_INPUT),
    )?;

    let (staging_buffer, staging_memory) = (None, None);

    let host_mapped = map_host_memory(
        devices,
        device_handle,
        logical_device,
        (buffer, memory, allocation_size),
        (cpu_readable || cpu_writable) && is_storage,
    )?;

    let handle = buffers.write_unpoisoned().alloc_handle();

    let bindless_index = {
        let registered = (|| -> Result<u32> {
            let logical_device = devices.require(&device_handle)?;
            logical_device
                .resource_registry
                .register_buffer(handle, is_storage)
        })();
        let index = match registered {
            Ok(index) => index,
            Err(error) => {
                if host_mapped.is_some() {
                    let _ = unsafe { logical_device.unmap_memory2(memory) };
                }
                unsafe {
                    logical_device.device.destroy_buffer(buffer);
                    logical_device.device.free_memory(memory);
                }
                return Err(error);
            }
        };
        if let Some(descriptor_set) = bindless_descriptor_set {
            write_bindless_buffer(
                logical_device,
                descriptor_set,
                buffer,
                index,
                is_storage,
                logical_size,
            );
            tracing::trace!(
                "Registered buffer {} at bindless index {} (storage={})",
                handle,
                index,
                is_storage
            );
        }

        Some(index)
    };

    buffers.write_unpoisoned().entries.insert(
        handle,
        BufferState {
            device_handle,
            buffer,
            memory,
            size: logical_size,
            allocation_size,
            bindless_index,
            state: BufferStateFlags::owned(is_storage),
            element_stride,
            staging_buffer,
            staging_memory,
            host_mapped,
            flags,
            sparse_block_size: 0,
            sparse_pages: Vec::new(),
            texture_copy_footprint: None,
        },
    );

    Ok(handle)
}

/// Descriptor range over `bytes`; storage stops at the device storage binding
/// range, the rest of a larger buffer binds through windows.
fn descriptor_range(device: &types::LogicalDevice, is_storage: bool, bytes: u64) -> u64 {
    let bytes = bytes.max(1);
    if is_storage {
        bytes.min(
            device
                .storage_binding_range
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    } else {
        bytes
    }
}
