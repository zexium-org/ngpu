use super::super::types::{self, BufferStateFlags, SharedBufferTable};
use super::super::utils::{find_memory_type, with_buffer_sharing};
use super::super::{BufferHandle, DeviceHandle};
use crate::backend::vulkan::sys;
use crate::handle_map::HandleMapExt;
use crate::sync::RwLockExt;
use crate::types::BufferFlags;
use anyhow::{Context, Result};

use std::collections::HashMap;

fn submit_copy(
    device: &types::LogicalDevice,
    src: sys::Buffer,
    dst: sys::Buffer,
    src_offset: u64,
    dst_offset: u64,
    size: u64,
) -> Result<()> {
    let cmd = device.acquire_device_cmd_buffer()?;
    let cmd_buffers = [cmd];

    let begin_info = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
        flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
    });

    let region = sys::vk_plain!(sys::VkBufferCopy {
        srcOffset: src_offset,
        dstOffset: dst_offset,
        size: size
    });

    let mut submit_attempted = false;
    let mut submit_succeeded = false;
    let result = (|| -> Result<()> {
        unsafe {
            device.device.begin_command_buffer(cmd, &begin_info)?;
            device
                .device
                .cmd_copy_buffer(cmd, src, dst, std::slice::from_ref(&region));

            // Synchronous path on the graphics queue (idle before the
            // submit); the post-copy side names every buffer use so the
            // write is visible to shader, uniform, vertex/index, and
            // indirect reads in later submissions.
            let mem_barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
                srcStageMask: sys::PipelineStageFlags2::TRANSFER.bits(),
                srcAccessMask: sys::AccessFlags2::TRANSFER_WRITE.bits(),
                dstStageMask: (sys::PipelineStageFlags2::ALL_GRAPHICS
                    | sys::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT
                    | sys::PipelineStageFlags2::COMPUTE_SHADER
                    | sys::PipelineStageFlags2::RAY_TRACING_SHADER_KHR
                    | sys::PipelineStageFlags2::DRAW_INDIRECT)
                    .bits(),
                dstAccessMask: (sys::AccessFlags2::SHADER_READ
                    | sys::AccessFlags2::SHADER_WRITE
                    | sys::AccessFlags2::UNIFORM_READ
                    | sys::AccessFlags2::VERTEX_ATTRIBUTE_READ
                    | sys::AccessFlags2::INDEX_READ
                    | sys::AccessFlags2::INDIRECT_COMMAND_READ)
                    .bits()
            });
            let dep_info = sys::vk_struct!(sys::VkDependencyInfo {
                memoryBarrierCount: sys::slice_len(std::slice::from_ref(&mem_barrier)),
                pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&mem_barrier))
            });
            device.device.cmd_pipeline_barrier2(cmd, &dep_info);

            device.device.end_command_buffer(cmd)?;

            let submit_info = sys::vk_struct!(sys::VkSubmitInfo {
                commandBufferCount: sys::slice_len(&cmd_buffers),
                pCommandBuffers: sys::slice_ptr(&cmd_buffers).cast()
            });
            submit_attempted = true;
            device.synchronized_queue_submit(&[submit_info], sys::Fence::NULL)?;
            submit_succeeded = true;
            device.synchronized_queue_wait_idle()?;
        }
        Ok(())
    })();
    // Recycle only when unsubmitted, or when a failed submit is followed by a
    // confirmed idle queue; a failed wait leaves the buffer possibly pending.
    let recycle = match &result {
        Ok(()) => true,
        Err(_) if !submit_attempted => true,
        Err(_) if !submit_succeeded => device.synchronized_queue_wait_idle().is_ok(),
        Err(_) => false,
    };
    if recycle {
        device.recycle_device_cmd_buffer(cmd);
    }
    result
}

pub(in crate::backend::vulkan) fn ensure_staging(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    buffers: &SharedBufferTable,
    buffer_handle: BufferHandle,
) -> Result<()> {
    let (size, device_handle, needs_staging) = buffers
        .read_unpoisoned()
        .entries
        .get(&buffer_handle)
        .map(|buffer| {
            let needs = buffer.state.contains(BufferStateFlags::STORAGE)
                && buffer.staging_buffer.is_none()
                && !buffer.flags.contains(BufferFlags::CPU_READABLE);
            (buffer.size, buffer.device_handle, needs)
        })
        .context("Invalid buffer handle")?;
    if !needs_staging {
        return Ok(());
    }

    let device = devices
        .get(&device_handle)
        .context("Buffer's device is invalid")?;

    let staging_usage = sys::BufferUsage::TRANSFER_SRC | sys::BufferUsage::TRANSFER_DST;
    let qf = device.concurrent_queue_families();
    let staging_info = with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: size,
            usage: staging_usage.bits()
        }),
        qf.as_ref(),
    );

    let stg_buf = unsafe { device.device.create_buffer(&staging_info) }
        .context("Failed to create staging buffer")?;

    let bound = (|| -> Result<sys::DeviceMemory> {
        let stg_reqs = unsafe { device.device.get_buffer_memory_requirements(stg_buf) };
        let stg_mem_type = find_memory_type(
            instance,
            device.physical_device,
            stg_reqs.memoryTypeBits,
            sys::MemoryProperty::HOST_VISIBLE | sys::MemoryProperty::HOST_COHERENT,
        )
        .context("Failed to find HOST_VISIBLE memory type for staging buffer")?;
        let stg_alloc = sys::vk_struct!(sys::VkMemoryAllocateInfo {
            allocationSize: stg_reqs.size,
            memoryTypeIndex: stg_mem_type
        });
        let stg_mem = unsafe { device.device.allocate_memory(&stg_alloc) }
            .context("Failed to allocate staging buffer memory")?;
        if let Err(error) = unsafe { device.device.bind_buffer_memory(stg_buf, stg_mem, 0) } {
            unsafe { device.device.free_memory(stg_mem) };
            return Err(anyhow::Error::from(error).context("Failed to bind staging buffer memory"));
        }
        Ok(stg_mem)
    })();
    let stg_mem = match bound {
        Ok(stg_mem) => stg_mem,
        Err(error) => {
            unsafe { device.device.destroy_buffer(stg_buf) };
            return Err(error);
        }
    };

    let mut buffers_write = buffers.write_unpoisoned();
    let buf = match buffers_write.entries.require_mut(&buffer_handle) {
        Ok(buf) => buf,
        Err(error) => {
            drop(buffers_write);
            unsafe {
                device.device.destroy_buffer(stg_buf);
                device.device.free_memory(stg_mem);
            }
            return Err(error);
        }
    };
    if buf.staging_buffer.is_some() {
        // A concurrent ensure_staging installed one first; ours is unpublished.
        drop(buffers_write);
        unsafe {
            device.device.destroy_buffer(stg_buf);
            device.device.free_memory(stg_mem);
        }
        return Ok(());
    }
    buf.staging_buffer = Some(stg_buf);
    buf.staging_memory = Some(stg_mem);
    drop(buffers_write);
    Ok(())
}

/// `DEVICE_LOCAL` storage writes go through lazily created staging; host-visible
/// uniform buffers are mapped directly.
pub(in crate::backend::vulkan) fn write(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    buffers: &SharedBufferTable,
    buffer_handle: BufferHandle,
    offset: u64,
    data: &[u8],
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }

    let (size, host_mapped) = buffers
        .read_unpoisoned()
        .entries
        .get(&buffer_handle)
        .map(|buffer| (buffer.size, buffer.host_mapped))
        .context("Invalid buffer handle")?;
    if offset + data.len() as u64 > size {
        anyhow::bail!("Write would exceed buffer bounds");
    }
    if let Some(base) = host_mapped {
        let p = base as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                p.add(usize::try_from(offset)?),
                data.len(),
            );
        }
        return Ok(());
    }
    ensure_staging(instance, devices, buffers, buffer_handle)?;

    let buffers_guard = buffers.read_unpoisoned();
    let buffer = buffers_guard
        .entries
        .get(&buffer_handle)
        .context("Invalid buffer handle")?;

    let device = devices
        .get(&buffer.device_handle)
        .context("Buffer's device is invalid")?;

    if let (Some(stg_buf), Some(stg_mem)) = (buffer.staging_buffer, buffer.staging_memory) {
        unsafe {
            let ptr = device
                .map_memory2(stg_mem, offset, data.len() as u64)
                .context("Failed to map staging buffer")?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
            device
                .unmap_memory2(stg_mem)
                .context("Failed to unmap staging buffer")?;
        }

        submit_copy(
            device,
            stg_buf,
            buffer.buffer,
            offset,
            offset,
            data.len() as u64,
        )?;
    } else {
        unsafe {
            let ptr = device
                .map_memory2(buffer.memory, offset, data.len() as u64)
                .context("Failed to map buffer memory")?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
            device
                .unmap_memory2(buffer.memory)
                .context("Failed to unmap buffer memory")?;
        }
    }

    drop(buffers_guard);
    Ok(())
}

pub(in crate::backend::vulkan) fn bindless_index(
    buffers: &SharedBufferTable,
    buffer_handle: BufferHandle,
) -> Option<u32> {
    buffers
        .read_unpoisoned()
        .entries
        .get(&buffer_handle)
        .and_then(|b| b.bindless_index)
}
