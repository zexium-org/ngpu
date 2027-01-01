use super::super::BufferHandle;
use super::super::types::{BufferTraits, Dx12State};
use crate::sync::{MutexExt, RwLockExt};
use windows::Win32::Graphics::Direct3D12::D3D12_RANGE;

/// Queues resources and descriptor slots for deferred deletion; views defer
/// only their slots.
pub(in crate::backend::dx12) fn destroy(state: &Dx12State, buffer_handle: BufferHandle) {
    let Some(buffer) = ({
        let mut buffers = state.resources.buffers.write_unpoisoned();
        buffers.entries.remove(&buffer_handle)
    }) else {
        return;
    };
    let Some(device) = state.devices.logical.get(&buffer.device_handle) else {
        return;
    };
    let ctx_h = super::super::context::destroy_attribution_context(state, buffer.device_handle);
    let base = super::super::context::reclamation_requirements(state, buffer.device_handle, ctx_h);
    let requirements = {
        let registry = device.descriptors.lock_unpoisoned();
        registry.bindless_retirement_requirements_for_buffer(buffer_handle, base)
    };
    if buffer.traits.contains(BufferTraits::VIEW) {
        let deletion = super::super::types::PendingDeletion::BufferView { buffer_handle };
        queue_pending_deletion(device, requirements, deletion, 0);
        return;
    }

    if buffer.traits.contains(BufferTraits::TRANSIENT_PLACED) {
        device
            .descriptors
            .lock_unpoisoned()
            .reclaim_buffer_slots(buffer_handle, &requirements);
        return;
    }
    if buffer.coherent_readback_mapped.is_some() {
        let no_write = D3D12_RANGE { Begin: 0, End: 0 };
        if buffer.is_withdraw_staging() {
            unsafe { buffer.resource.Unmap(0, Some(&raw const no_write)) };
        } else if let Some(ref rb) = buffer.coherent_readback {
            unsafe { rb.Unmap(0, Some(&raw const no_write)) };
        }
    }
    let deletion = super::super::types::PendingDeletion::Buffer {
        buffer_handle,
        resource: buffer.resource,
        upload_buffer: buffer.upload_buffer,
        coherent_readback: buffer.coherent_readback,
        reserved_tiles: if buffer.traits.contains(BufferTraits::RESERVED) {
            Some(buffer.reserved_tiles)
        } else {
            None
        },
    };
    queue_pending_deletion(device, requirements, deletion, buffer.allocation_size);
}

/// Always device-level: `requirements` may list several contexts, and a
/// per-context queue drains against only its own fence.
fn queue_pending_deletion(
    device: &super::super::types::LogicalDevice,
    requirements: Vec<(super::super::ContextHandle, u64)>,
    deletion: super::super::types::PendingDeletion,
    estimated_bytes: u64,
) {
    device
        .deletion_queue
        .lock_unpoisoned()
        .queue_sized(requirements, deletion, estimated_bytes);
}
