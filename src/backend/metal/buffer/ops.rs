use super::super::super::BufferHandle;
use super::super::mtl;
use super::super::types::MetalState;
use crate::sync::MutexExt;
use crate::types::BufferFlags;
use anyhow::{Context, Result};
use mtl::{
    MTLBlitCommandEncoder as _, MTLBuffer as _, MTLCommandBuffer as _, MTLCommandEncoder as _,
    MTLCommandQueue as _, MTLDevice as _,
};

/// Slot recycling and physical teardown use per-slot `slot_last_seen` epochs
/// (max, merged with any reclamation barrier), never a device-wide guess that
/// could free a slot another context still references.
pub(in crate::backend::metal) fn destroy(state: &mut MetalState, buffer_handle: BufferHandle) {
    let gpu_idle = super::super::gpu_is_idle(state);
    if let Some(buffer) = state.resources.buffers.remove(&buffer_handle) {
        let device_handle = buffer.device_handle;
        let ctx_h = super::super::context::context_handle_for_thread(state, device_handle);
        let base_barrier =
            super::super::context::reclamation_barrier(state, device_handle, gpu_idle);
        let base = ctx_h
            .filter(|_| !gpu_idle && base_barrier > 0)
            .map_or_default(|h| vec![(h, base_barrier)]);

        // Usage recording misses some paths (dispatch batches, binds
        // without category metadata); gate slot reuse on every context's
        // last submission, and never retire the buffer itself earlier
        // than the reclamation barrier.
        let fallback =
            super::super::context::snapshot_context_submitted_values(state, device_handle);
        let barrier = state
            .devices
            .logical
            .get(&device_handle)
            .map_or(base_barrier, |device| {
                let mut registry = device.descriptors.lock_unpoisoned();
                let requirements =
                    registry.bindless_retirement_requirements_for_buffer(buffer_handle, base);
                let barrier = requirements
                    .iter()
                    .map(|(_, seq)| *seq)
                    .max()
                    .unwrap_or(0)
                    .max(base_barrier);
                registry.reclaim_buffer_slots(buffer_handle, &fallback);
                barrier
            });

        let deletion = super::super::types::PendingDeletion::Buffer {
            buffer: buffer.buffer,
        };
        if let Some(h) = ctx_h
            && let Some(sc_arc) = state.contexts.map.get(&h)
        {
            sc_arc
                .lock_unpoisoned()
                .deletion_queue
                .queue_sized(barrier, deletion, buffer.size);
            return;
        }
        if let Some(device) = state.devices.logical.get(&device_handle) {
            device
                .deletion_queue
                .lock_unpoisoned()
                .queue_sized(barrier, deletion, buffer.size);
        }
    }
}

/// `CPU_WRITABLE` buffers are persistently mapped; callers write only when settled
/// or fresh. Other buffers also get a queue-ordered blit copy, since a host
/// `contents()` write alone is not ordered before later dispatches (stale reads).
pub(in crate::backend::metal) fn write(
    state: &MetalState,
    buffer_handle: BufferHandle,
    offset: u64,
    data: &[u8],
) -> Result<()> {
    let buffer = state
        .resources
        .buffers
        .get(&buffer_handle)
        .context("Invalid buffer handle")?;

    if offset + data.len() as u64 > buffer.size {
        anyhow::bail!("Write would exceed buffer bounds");
    }

    if data.is_empty() {
        return Ok(());
    }

    let needs_blit =
        !(buffer.flags.contains(BufferFlags::CPU_WRITABLE) && buffer.placement.host_mapped());
    if needs_blit {
        // Fail before the host-mapped copy below mutates anything.
        state
            .devices
            .logical
            .get(&buffer.device_handle)
            .context("Invalid device handle")?
            .ensure_alive()?;
    }

    if buffer.placement.host_mapped() {
        let offset = usize::try_from(offset)?;
        unsafe {
            let ptr = buffer.buffer.contents().add(offset);
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>().as_ptr(), data.len());
        }
    }

    if buffer.flags.contains(BufferFlags::CPU_WRITABLE) && buffer.placement.host_mapped() {
        return Ok(());
    }

    let device_handle = buffer.device_handle;
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;

    let staging = unsafe {
        logical_device.device.newBufferWithBytes_length_options(
            std::ptr::NonNull::from(data).cast(),
            mtl::ns_uint(data.len()),
            mtl::staging_options(),
        )
    }
    .map(mtl::Buffer::from)
    .ok_or_else(|| anyhow::anyhow!("newBufferWithBytes_length_options returned nil"))?;
    mtl::flush_staging(&staging, data.len() as u64);

    let command_buffer = logical_device
        .command_queue
        .commandBuffer()
        .map(mtl::CommandBuffer::from)
        .ok_or_else(|| anyhow::anyhow!("commandBuffer returned nil"))?;
    let blit = command_buffer
        .blitCommandEncoder()
        .ok_or_else(|| anyhow::anyhow!("blitCommandEncoder returned nil"))?;
    unsafe {
        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
            &staging,
            0,
            &buffer.buffer,
            mtl::ns_uint(offset),
            mtl::ns_uint(data.len()),
        );
    }
    blit.endEncoding();
    // Ordered after queued submissions, status-checked; never a direct
    // commit that overtakes the submission worker.
    super::super::pending_submit::commit_synchronous(
        logical_device,
        &command_buffer,
        "buffer-write",
    )?;

    Ok(())
}

pub(in crate::backend::metal) fn bindless_index(
    state: &MetalState,
    buffer_handle: BufferHandle,
) -> Option<u32> {
    state
        .resources
        .buffers
        .get(&buffer_handle)
        .map(|b| b.arg_buffer_index)
}
