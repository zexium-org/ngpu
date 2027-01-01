use super::super::BufferHandle;
use super::super::sparse;
use super::super::types::{self, BufferStateFlags};
use crate::backend::vulkan::sys;
use crate::sync::{MutexExt, RwLockExt};

/// Deferred deletion of the Vk resources and bindless index; for views only the
/// index is deferred, as the parent owns the `VkBuffer`/memory.
pub(in crate::backend::vulkan) fn destroy(
    state: &super::super::types::VulkanState,
    buffer_handle: BufferHandle,
) {
    let buffer = {
        let mut buffers = state.resources.buffers.write_unpoisoned();
        buffers.entries.remove(&buffer_handle)
    };
    let Some(buffer) = buffer else {
        return;
    };
    if let Some(device) = state.devices.logical.get(&buffer.device_handle) {
        let ctx_h = super::super::context::destroy_attribution_context(state, buffer.device_handle);
        let base =
            super::super::context::reclamation_requirements(state, buffer.device_handle, ctx_h);
        let requirements = {
            let registry = device.descriptors.lock_unpoisoned();
            registry.bindless_retirement_requirements_for_buffer(buffer_handle, base)
        };

        if buffer.state.contains(BufferStateFlags::VIEW) {
            let deletion = types::PendingDeletion::BufferView { buffer_handle };
            queue_pending_deletion(device, requirements, deletion, 0);
            return;
        }

        if buffer
            .state
            .contains(BufferStateFlags::TRANSIENT_HEAP_SUBALLOC)
        {
            device
                .descriptors
                .lock_unpoisoned()
                .reclaim_buffer_slots(buffer_handle, &requirements);
            unsafe {
                device.device.destroy_buffer(buffer.buffer);
            }
            return;
        }
        if buffer.host_mapped.is_some()
            && !buffer.state.contains(BufferStateFlags::SPARSE)
            && let Err(e) = unsafe { device.unmap_memory2(buffer.memory) }
        {
            tracing::warn!(
                ?e,
                "unmap_memory2 failed for CPU_READABLE buffer on destroy"
            );
        }
        let sparse_teardown = if buffer.state.contains(BufferStateFlags::SPARSE) {
            Some(types::SparseBufferTeardown {
                allocation_size: buffer.allocation_size,
                block_size: buffer.sparse_block_size,
                binds: sparse::collect_sparse_binds_for_teardown(
                    buffer.sparse_block_size,
                    &buffer.sparse_pages,
                ),
            })
        } else {
            None
        };
        let deletion = types::PendingDeletion::Buffer {
            buffer_handle,
            buffer: buffer.buffer,
            memory: if buffer.state.contains(BufferStateFlags::SPARSE) {
                sys::DeviceMemory::NULL
            } else {
                buffer.memory
            },
            staging_buffer: buffer.staging_buffer,
            staging_memory: buffer.staging_memory,
            sparse_teardown,
        };
        queue_pending_deletion(device, requirements, deletion, buffer.allocation_size);
    }
}

fn queue_pending_deletion(
    device: &types::SharedLogicalDevice,
    requirements: Vec<(super::super::ContextHandle, u64)>,
    deletion: types::PendingDeletion,
    estimated_bytes: u64,
) {
    device
        .deletion_queue
        .lock_unpoisoned()
        .queue_sized(requirements, deletion, estimated_bytes);
}
