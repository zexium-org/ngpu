use super::super::types::{self, BufferState, BufferStateFlags, SharedBufferTable};
use super::super::utils::{find_memory_type, with_buffer_sharing};
use super::super::{BufferHandle, DeviceHandle};
use crate::backend::vulkan::sys;
use crate::sync::RwLockExt;
use crate::types::BufferFlags;
use anyhow::{Context, Result};

use std::collections::HashMap;

pub(in crate::backend::vulkan) fn alloc_readback_buffer(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    buffers: &SharedBufferTable,
    device_handle: DeviceHandle,
    size: u64,
) -> Result<BufferHandle> {
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let qf = logical_device.concurrent_queue_families();
    let buffer_info = with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: size,
            usage: sys::BufferUsage::TRANSFER_DST.bits()
        }),
        qf.as_ref(),
    );
    let buffer = unsafe { logical_device.device.create_buffer(&buffer_info) }
        .context("Failed to create readback buffer")?;
    let mapped = (|| -> Result<(sys::DeviceMemory, usize)> {
        let mem_requirements =
            unsafe { logical_device.device.get_buffer_memory_requirements(buffer) };
        let desired_flags = sys::MemoryProperty::HOST_VISIBLE | sys::MemoryProperty::HOST_COHERENT;
        let memory_type = find_memory_type(
            instance,
            logical_device.physical_device,
            mem_requirements.memoryTypeBits,
            desired_flags,
        )
        .context("Failed to find readback memory type")?;
        let alloc_info = sys::vk_struct!(sys::VkMemoryAllocateInfo {
            allocationSize: mem_requirements.size,
            memoryTypeIndex: memory_type
        });
        let memory = unsafe { logical_device.device.allocate_memory(&alloc_info) }
            .context("Failed to allocate readback buffer memory")?;
        let bound = (|| -> Result<usize> {
            unsafe { logical_device.device.bind_buffer_memory(buffer, memory, 0) }
                .context("Failed to bind readback buffer memory")?;
            let ptr = unsafe { logical_device.map_memory2(memory, 0, size) }
                .context("Failed to map withdraw staging buffer")?;
            Ok(ptr as usize)
        })();
        match bound {
            Ok(ptr) => Ok((memory, ptr)),
            Err(error) => {
                unsafe { logical_device.device.free_memory(memory) };
                Err(error)
            }
        }
    })();
    let (memory, host_mapped) = match mapped {
        Ok((memory, ptr)) => (memory, Some(ptr)),
        Err(error) => {
            unsafe { logical_device.device.destroy_buffer(buffer) };
            return Err(error);
        }
    };

    let handle = buffers.write_unpoisoned().alloc_handle();
    buffers.write_unpoisoned().entries.insert(
        handle,
        BufferState {
            device_handle,
            buffer,
            memory,
            size,
            allocation_size: size,
            bindless_index: None,
            state: BufferStateFlags::WITHDRAW_STAGING,
            element_stride: None,
            staging_buffer: None,
            staging_memory: None,
            host_mapped,
            flags: BufferFlags::empty(),
            sparse_block_size: 0,
            sparse_pages: Vec::new(),
            texture_copy_footprint: None,
        },
    );
    Ok(handle)
}

pub(in crate::backend::vulkan) fn query_texture_copy_footprint(
    width: u32,
    height: u32,
    format: crate::types::TextureFormat,
) -> crate::backend::TextureCopyFootprint {
    let row_pitch = width.saturating_mul(format.bytes_per_pixel());
    let logical_bytes = u64::from(row_pitch) * u64::from(height);
    crate::backend::TextureCopyFootprint {
        width,
        height,
        format,
        logical_bytes,
        staging_bytes: logical_bytes,
        row_pitch,
        footprint_offset: 0,
        mip_level: 0,
    }
}

pub(in crate::backend::vulkan) fn alloc_texture_readback_staging(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    buffers: &SharedBufferTable,
    device_handle: DeviceHandle,
    layout: crate::backend::TextureCopyFootprint,
) -> Result<BufferHandle> {
    let handle = alloc_readback_buffer(
        instance,
        devices,
        buffers,
        device_handle,
        layout.staging_bytes,
    )?;
    if let Some(buf) = buffers.write_unpoisoned().entries.get_mut(&handle) {
        buf.texture_copy_footprint = Some(layout);
    }
    Ok(handle)
}

pub(in crate::backend::vulkan) fn read_texture_readback_staging(
    buffers: &SharedBufferTable,
    buffer_handle: BufferHandle,
    layout: crate::backend::TextureCopyFootprint,
    output: &mut [u8],
) -> Result<()> {
    if output.len() as u64 != layout.logical_bytes {
        anyhow::bail!("read_texture_readback_staging size mismatch");
    }
    let buffers_guard = buffers.read_unpoisoned();
    let buffer = buffers_guard
        .entries
        .get(&buffer_handle)
        .context("Invalid buffer handle")?;
    if !buffer.state.contains(BufferStateFlags::WITHDRAW_STAGING) {
        anyhow::bail!("read_texture_readback_staging requires a withdraw staging buffer");
    }
    let base = buffer
        .host_mapped
        .context("texture withdraw staging buffer not mapped")?;
    let row_bytes = layout.tight_row_bytes() as usize;
    let pitch = layout.row_pitch as usize;
    let p = base as *const u8;
    for row in 0..layout.height as usize {
        let src_offset = usize::try_from(layout.footprint_offset)? + row * pitch;
        let dst_offset = row * row_bytes;
        unsafe {
            std::ptr::copy_nonoverlapping(
                p.add(src_offset),
                output.as_mut_ptr().add(dst_offset),
                row_bytes,
            );
        }
    }
    drop(buffers_guard);
    Ok(())
}

pub(in crate::backend::vulkan) fn read_readback_buffer(
    buffers: &SharedBufferTable,
    buffer_handle: BufferHandle,
    output: &mut [u8],
) -> Result<()> {
    let buffers_guard = buffers.read_unpoisoned();
    let buffer = buffers_guard
        .entries
        .get(&buffer_handle)
        .context("Invalid buffer handle")?;
    if !buffer.state.contains(BufferStateFlags::WITHDRAW_STAGING) {
        anyhow::bail!("read_readback_buffer requires a withdraw staging buffer");
    }
    let base = buffer
        .host_mapped
        .context("withdraw staging buffer not mapped")?;
    if output.len() as u64 > buffer.size {
        anyhow::bail!("read_readback_buffer would exceed buffer bounds");
    }
    unsafe {
        std::ptr::copy_nonoverlapping(base as *const u8, output.as_mut_ptr(), output.len());
    }
    drop(buffers_guard);
    Ok(())
}
