//! [`vkQueueBindSparse`] helpers.
//!
//! [`vkQueueBindSparse`]: https://registry.khronos.org/vulkan/specs/latest/man/html/vkQueueBindSparse.html

use crate::sync::MutexExt;
use anyhow::{Context, Result};
use ash::vk;
use std::sync::{Arc, Mutex};

/// Query sparse **buffer** binding alignment (typically 64 KiB).
pub fn query_sparse_buffer_block_size(device: &ash::Device) -> Result<vk::DeviceSize> {
    let buf_info = vk::BufferCreateInfo::default()
        .size(256 * 1024)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
        .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY);

    unsafe {
        let probe = device
            .create_buffer(&buf_info, None)
            .context("sparse probe create_buffer")?;
        let req = device.get_buffer_memory_requirements(probe);
        device.destroy_buffer(probe, None);
        let align = req.alignment.max(64 * 1024);
        Ok(align)
    }
}

/// Blocking sparse bind (correctness-first).
pub fn queue_bind_sparse_sync(
    device: &ash::Device,
    queue_lock: &Arc<Mutex<()>>,
    bind_queue: vk::Queue,
    buffer: vk::Buffer,
    binds: &[vk::SparseMemoryBind],
) -> Result<()> {
    if binds.is_empty() {
        return Ok(());
    }
    let buffer_bind = vk::SparseBufferMemoryBindInfo::default()
        .buffer(buffer)
        .binds(binds);

    let bind_info = vk::BindSparseInfo::default().buffer_binds(std::slice::from_ref(&buffer_bind));

    let fence_info = vk::FenceCreateInfo::default();
    let fence = unsafe {
        device
            .create_fence(&fence_info, None)
            .context("sparse fence")?
    };

    let queue_lock = Arc::clone(queue_lock);
    let _queue_guard = queue_lock.lock_unpoisoned();
    unsafe {
        device
            .queue_bind_sparse(bind_queue, std::slice::from_ref(&bind_info), fence)
            .context("queue_bind_sparse")?;
        device
            .wait_for_fences(&[fence], true, u64::MAX)
            .context("wait_for_fences after sparse")?;
        device.destroy_fence(fence, None);
    }
    Ok(())
}

pub fn collect_sparse_binds_for_teardown(
    block_size: u64,
    page_map: &[Option<(vk::DeviceMemory, vk::DeviceSize)>],
) -> Vec<(u64, vk::DeviceMemory, vk::DeviceSize)> {
    let mut out = Vec::new();
    for (i, slot) in page_map.iter().enumerate() {
        if let Some((mem, off)) = *slot {
            let resource_offset = (i as u64).saturating_mul(block_size);
            out.push((resource_offset, mem, off));
        }
    }
    out
}
