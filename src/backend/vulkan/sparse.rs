use super::types::LogicalDevice;
use crate::backend::vulkan::sys;
use crate::sync::MutexExt;
use anyhow::{Context, Result};

use std::sync::{Arc, Mutex};

pub fn query_sparse_buffer_block_size(device: &sys::Device) -> Result<sys::VkDeviceSize> {
    let buf_info = sys::vk_struct!(sys::VkBufferCreateInfo {
        size: 256 * 1024,
        usage: (sys::BufferUsage::TRANSFER_SRC | sys::BufferUsage::TRANSFER_DST).bits(),
        flags: (sys::BufferCreate::SPARSE_BINDING | sys::BufferCreate::SPARSE_RESIDENCY).bits()
    });

    unsafe {
        let probe = device
            .create_buffer(&buf_info)
            .context("sparse probe create_buffer")?;
        let req = device.get_buffer_memory_requirements(probe);
        device.destroy_buffer(probe);
        // The measured sparse block size; no floor is assumed here.
        anyhow::ensure!(
            req.alignment > 0,
            "sparse buffer memory requirements report alignment 0"
        );
        Ok(req.alignment)
    }
}

/// Blocking sparse bind (correctness-first).
pub fn queue_bind_sparse_sync(
    ld: &LogicalDevice,
    queue_lock: &Arc<Mutex<()>>,
    bind_queue: sys::Queue,
    buffer: sys::Buffer,
    binds: &[sys::VkSparseMemoryBind],
) -> Result<()> {
    if binds.is_empty() {
        return Ok(());
    }
    let buffer_bind = sys::vk_plain!(sys::VkSparseBufferMemoryBindInfo {
        buffer: buffer.raw(),
        bindCount: sys::slice_len(binds),
        pBinds: sys::slice_ptr(binds)
    });

    let bind_info = sys::vk_struct!(sys::VkBindSparseInfo {
        bufferBindCount: sys::slice_len(std::slice::from_ref(&buffer_bind)),
        pBufferBinds: sys::slice_ptr(std::slice::from_ref(&buffer_bind))
    });

    let device = &ld.device;
    let fence_info = sys::vk_struct!(sys::VkFenceCreateInfo {});
    let fence = unsafe { device.create_fence(&fence_info).context("sparse fence")? };

    let queue_lock = Arc::clone(queue_lock);
    let _queue_guard = queue_lock.lock_unpoisoned();
    let bind_result =
        unsafe { device.queue_bind_sparse(bind_queue, std::slice::from_ref(&bind_info), fence) };
    ld.note_sys_result(&bind_result);
    let result = bind_result.context("queue_bind_sparse").and_then(|()| {
        ld.wait_fences_sliced(&[fence])
            .context("wait_for_fences after sparse")
    });
    unsafe {
        device.destroy_fence(fence);
    }
    result?;
    Ok(())
}

pub fn collect_sparse_binds_for_teardown(
    block_size: u64,
    page_map: &[Option<(sys::DeviceMemory, sys::VkDeviceSize)>],
) -> Vec<(u64, sys::DeviceMemory, sys::VkDeviceSize)> {
    let mut out = Vec::new();
    for (i, slot) in page_map.iter().enumerate() {
        if let Some((mem, off)) = *slot {
            let resource_offset = (i as u64).saturating_mul(block_size);
            out.push((resource_offset, mem, off));
        }
    }
    out
}
