//! Buffer management logic.

use super::super::{BufferHandle, DeviceHandle};
use super::mtl;
use mtl::{MTLArgumentEncoder as _, MTLBlitCommandEncoder as _, MTLBuffer as _, MTLCommandBuffer as _, MTLCommandEncoder as _, MTLCommandQueue as _, MTLDevice as _, MTLResource as _};
use super::types::{
    ARGUMENT_BUFFER_SIZE, BufferState, MAX_HEAP_SIZE, MetalState, ResourceRegistry,
};
use crate::backend::BufferKind;
use crate::sync::MutexExt;
use crate::types::BufferFlags;
use anyhow::{Context, Result};
use mtl::MTLResourceOptions;

/// Heap allocation, or a direct device buffer when the heap cannot hold this resource.
///
/// Host-visible buffers are Shared. On Apple-family GPUs they come from the
/// Shared heap. On Intel and discrete Macs the heap is Private, so those
/// buffers are standalone Shared allocations. Ngpu does not use Managed
/// storage. GPU-only buffers are Private: Apple silicon keeps the historical
/// device allocation, and non-Apple GPUs place them in the Private heap.
///
/// When the heap is saturated (overflow cap reached), performs a non-blocking
/// drain-and-retry first, then if still full, waits for the oldest in-flight command
/// buffer to complete, drains again, and retries. This makes the Metal backend
/// self-regulating: the caller never sees heap exhaustion in steady state.
fn allocate_mtl_storage_buffer(
    state: &MetalState,
    device_handle: DeviceHandle,
    allocation_size: u64,
    kind: BufferKind,
    flags: BufferFlags,
) -> Result<(
    mtl::Buffer,
    bool,
    crate::backend::metal_storage::MetalBufferPlacement,
)> {
    use crate::backend::metal_storage::{MetalBufferPlacement, buffer_is_host_visible};

    let discrete = state
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?
        .memory
        .discrete;
    let host = buffer_is_host_visible(kind, flags, discrete);
    let oversize = allocation_size > MAX_HEAP_SIZE;
    let placement = match (host, discrete, oversize) {
        (true, false, false) => MetalBufferPlacement::SharedHeap,
        (true, _, _) => MetalBufferPlacement::SharedDevice,
        (false, true, false) => MetalBufferPlacement::PrivateHeap,
        (false, _, _) => MetalBufferPlacement::PrivateDevice,
    };
    let options = match placement {
        MetalBufferPlacement::SharedHeap | MetalBufferPlacement::SharedDevice => {
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::CPUCacheModeDefaultCache
        }
        MetalBufferPlacement::PrivateHeap | MetalBufferPlacement::PrivateDevice => {
            MTLResourceOptions::StorageModePrivate
        }
    };

    if !placement.is_from_heap() {
        let logical_device = state
            .devices
            .get(&device_handle)
            .context("Invalid device handle")?;
        let buf = logical_device.device.newBufferWithLength_options(mtl::ns_uint(allocation_size), options).map(mtl::Buffer::from).ok_or_else(|| anyhow::anyhow!("newBufferWithLength_options returned nil"))?;
        debug_assert_not_managed(&buf);
        return Ok((buf, true, placement));
    }

    {
        let logical_device = state
            .devices
            .get(&device_handle)
            .context("Invalid device handle")?;
        let allocated = logical_device
            .heap_allocator
            .lock_unpoisoned()
            .allocate(allocation_size, options);
        if let Some(buf) = allocated {
            debug_assert_not_managed(&buf);
            return Ok((buf, false, placement));
        }
    }

    {
        let _tz = crate::tracy_zone!("mtl.heap_allocator.drain_reclaim");
        let retired = super::context::device_retired(state, device_handle);
        let logical_device = state
            .devices
            .get(&device_handle)
            .context("Invalid device handle")?;
        let completed = super::context::snapshot_context_completed_values(state, device_handle);
        logical_device.process_deletion_queue_up_to(retired, Some(&completed));
        logical_device
            .heap_allocator
            .lock_unpoisoned()
            .compact_overflow();
    }
    {
        let logical_device = state
            .devices
            .get(&device_handle)
            .context("Invalid device handle")?;
        let allocated = logical_device
            .heap_allocator
            .lock_unpoisoned()
            .allocate(allocation_size, options);
        if let Some(buf) = allocated {
            debug_assert_not_managed(&buf);
            return Ok((buf, false, placement));
        }
    }

    crate::signal::push_sync_signal(crate::signal::Signal::Oversubscribed {
        reason: crate::signal::OversubscribedReason::BufferHeap,
        size_hint: allocation_size,
    });
    let logical_device = state
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let buf = logical_device.device.newBufferWithLength_options(mtl::ns_uint(allocation_size), options).map(mtl::Buffer::from).ok_or_else(|| anyhow::anyhow!("newBufferWithLength_options returned nil"))?;
    debug_assert_not_managed(&buf);
    let placement = match placement {
        MetalBufferPlacement::SharedHeap => MetalBufferPlacement::SharedDevice,
        MetalBufferPlacement::PrivateHeap => MetalBufferPlacement::PrivateDevice,
        other => other,
    };
    Ok((buf, true, placement))
}

fn debug_assert_not_managed(buffer: &mtl::BufferRef) {
    debug_assert_ne!(
        buffer.storageMode(),
        mtl::MTLStorageMode::Managed,
        "Ngpu does not allocate MTLStorageModeManaged buffers"
    );
}

#[expect(clippy::too_many_arguments)]
fn insert_buffer_common(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    handle: BufferHandle,
    buffer: mtl::Buffer,
    logical_size: u64,
    is_device_allocated: bool,
    placement: crate::backend::metal_storage::MetalBufferPlacement,
    access: BufferKind,
    element_stride: Option<u32>,
    flags: BufferFlags,
) -> Result<()> {
    let cpu_readable = flags.contains(BufferFlags::CPU_READABLE);
    let is_storage = access == BufferKind::Scattered;

    let logical_device = state
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let arg_buffer_index = {
        let mut registry = logical_device.descriptors.lock_unpoisoned();
        match access {
            BufferKind::Broadcast => registry.resource_registry.register_uniform_buffer(handle),
            BufferKind::Scattered => registry.resource_registry.register_storage_buffer(handle),
        }
    };
    let encoding_index = match access {
        BufferKind::Broadcast => ResourceRegistry::uniform_global_index(arg_buffer_index),
        BufferKind::Scattered => arg_buffer_index,
    };
    tracing::debug!(
        "Allocated buffer {} (device heap={}) at bindless index {}",
        handle,
        is_device_allocated,
        arg_buffer_index
    );

    let encoded_length = mtl::u64_from_ns(logical_device.argument_encoder.lock_unpoisoned().encodedLength());
    let offset = u64::from(encoding_index) * encoded_length;
    if offset + encoded_length <= ARGUMENT_BUFFER_SIZE {
        // SAFETY: the encoder is open on this command buffer and used by one thread; indices and
        // offsets lie within the resource sizes checked by the caller; referenced resources
        // are retained by the resource tables until the timeline value completes.
        unsafe { logical_device
            .argument_encoder
            .lock_unpoisoned().setArgumentBuffer_offset(Some(logical_device.argument_buffer.as_ref()), mtl::ns_uint(offset)) };
        // SAFETY: the encoder is open on this command buffer and used by one thread; indices and
        // offsets lie within the resource sizes checked by the caller; referenced resources
        // are retained by the resource tables until the timeline value completes.
        unsafe { logical_device.argument_encoder.lock_unpoisoned().setBuffer_offset_atIndex(Some(buffer.as_ref()), 0, 0); }
        tracing::trace!(
            "Encoded buffer {} at arg buffer offset {} (slot {})",
            handle,
            offset,
            arg_buffer_index,
        );
    }

    if cpu_readable && is_storage {
        let ptr = buffer.contents().cast::<u8>();
        if ptr.is_null() {
            anyhow::bail!("Metal buffer contents() returned null for CPU_READABLE");
        }
    }

    state.buffers.insert(
        &handle,
        BufferState {
            device_handle,
            buffer,
            size: logical_size,
            #[cfg(test)]
            is_device_allocated,
            placement,
            arg_buffer_index,
            flags,
            element_stride,
            access,
            is_withdraw_staging: false,
            texture_copy_footprint: None,
        },
    );

    Ok(())
}

/// Create a buffer with the given size and access pattern.
pub(super) fn create(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    size: u64,
    access: BufferKind,
    element_stride: Option<u32>,
    flags: BufferFlags,
) -> Result<BufferHandle> {
    let cpu_readable = flags.contains(BufferFlags::CPU_READABLE);
    let cpu_writable = flags.contains(BufferFlags::CPU_WRITABLE);
    let is_storage = access == BufferKind::Scattered;
    if cpu_readable && !is_storage {
        anyhow::bail!(
            "BufferFlags::CPU_READABLE is only valid for BufferKind::Scattered (storage) buffers"
        );
    }
    if cpu_writable && !is_storage {
        anyhow::bail!(
            "BufferFlags::CPU_WRITABLE is only valid for BufferKind::Scattered (storage) buffers"
        );
    }
    if cpu_readable && flags.contains(BufferFlags::GPU_ONLY) {
        anyhow::bail!("BufferFlags::GPU_ONLY cannot be combined with CPU_READABLE");
    }
    if cpu_writable && flags.contains(BufferFlags::GPU_ONLY) {
        anyhow::bail!("BufferFlags::GPU_ONLY cannot be combined with CPU_WRITABLE");
    }
    if cpu_writable && cpu_readable {
        anyhow::bail!("BufferFlags::CPU_WRITABLE cannot be combined with CPU_READABLE");
    }

    let handle = state.next_buffer_handle;
    state.next_buffer_handle += 1;

    let (buffer, is_device_allocated, placement) =
        allocate_mtl_storage_buffer(state, device_handle, size, access, flags)?;

    insert_buffer_common(
        state,
        device_handle,
        handle,
        buffer,
        size,
        is_device_allocated,
        placement,
        access,
        element_stride,
        flags,
    )?;

    Ok(handle)
}

/// Destroy a buffer, unregistering it from the bindless registry.
///
/// Slot recycling is gated on per-slot last-use epochs stamped at submit time
/// (`slot_last_seen`). Physical `MTLBuffer` teardown uses the max of those epochs
/// (merged with any reclamation-context barrier) — never a device-wide
/// `timeline_scheduled_max` guess that could free a slot still referenced by
/// another context's in-flight work.
pub(super) fn destroy(state: &mut MetalState, buffer_handle: BufferHandle) {
    let gpu_idle = super::gpu_is_idle(state);
    if let Some(buffer) = state.buffers.remove(&buffer_handle) {
        let device_handle = buffer.device_handle;
        let ctx_h = super::context::context_handle_for_thread(state, device_handle);
        let base_barrier = super::context::reclamation_barrier(state, device_handle, gpu_idle);
        let base = ctx_h
            .filter(|_| !gpu_idle && base_barrier > 0)
            .map_or_default(|h| vec![(h, base_barrier)]);

        let barrier = state
            .devices
            .get(&device_handle)
            .map_or(base_barrier, |device| {
                let mut registry = device.descriptors.lock_unpoisoned();
                let requirements =
                    registry.bindless_retirement_requirements_for_buffer(buffer_handle, base);
                let barrier = requirements.iter().map(|(_, seq)| *seq).max().unwrap_or(0);
                registry.reclaim_buffer_slots(buffer_handle);
                barrier
            });

        let deletion = super::types::PendingDeletion::Buffer {
            buffer: buffer.buffer,
        };
        if let Some(h) = ctx_h
            && let Some(sc_arc) = state.contexts.get(&h)
        {
            sc_arc
                .lock_unpoisoned()
                .deletion_queue
                .queue(barrier, deletion);
            return;
        }
        if let Some(device) = state.devices.get(&device_handle) {
            device
                .deletion_queue
                .lock_unpoisoned()
                .queue(barrier, deletion);
        }
    }
}

/// View tightly packed bytes in a CPU-writable storage buffer's shared mapping.
pub(super) fn cpu_writable_flat_slice(
    buffers: &std::collections::HashMap<BufferHandle, super::types::BufferState>,
    buffer_handle: BufferHandle,
    offset: u64,
    len: usize,
) -> Result<&[u8]> {
    let buffer = buffers
        .get(&buffer_handle)
        .context("cpu_writable_flat_slice: invalid buffer handle")?;
    if !buffer.flags.contains(BufferFlags::CPU_WRITABLE) {
        anyhow::bail!("cpu_writable_flat_slice: buffer is not CPU_WRITABLE");
    }
    if offset + len as u64 > buffer.size {
        anyhow::bail!("cpu_writable_flat_slice: slice exceeds buffer bounds");
    }
    let offset = usize::try_from(offset)?;
    Ok(unsafe {
        std::slice::from_raw_parts(buffer.buffer.contents().add(offset) as *const u8, len)
    })
}

/// Write data to a buffer at the specified offset.
///
/// [`BufferFlags::CPU_WRITABLE`] buffers are persistently mapped (Shared storage). A host
/// `contents()` memcpy is sufficient and matches Vulkan host-visible writes / DX12's
/// UPLOAD mapping. Per the public [`crate::Buffer::write`] contract, callers must only
/// write when the buffer is **settled** or **fresh** — there is no queue-ordered blit to
/// serialize behind in-flight GPU readers.
///
/// For other buffers, see [`clear`] for the full rationale. The short version: a CPU
/// `copy_nonoverlapping` on `contents()` is **not** queue-ordered with subsequent compute
/// dispatches, so we pair it with a queue-ordered blit copy (from a transient staging
/// buffer) so the next command buffer submitted to this device queue is guaranteed to
/// observe the written bytes. The observable symptom was the `config`
/// uniform buffer returning stale `config.lines_size` to the binning shader, which then
/// flagged `STAGE_FLATTEN` overflow even when the actual flatten output was tiny — only
/// visible around scene transitions where the previous frame's config had happened to be
/// re-uploaded into the same pool-recycled physical buffer.
pub(super) fn write(
    state: &MetalState,
    buffer_handle: BufferHandle,
    offset: u64,
    data: &[u8],
) -> Result<()> {
    let buffer = state
        .buffers
        .get(&buffer_handle)
        .context("Invalid buffer handle")?;

    if offset + data.len() as u64 > buffer.size {
        anyhow::bail!("Write would exceed buffer bounds");
    }

    if data.is_empty() {
        return Ok(());
    }

    if buffer.placement.host_mapped() {
        let offset = usize::try_from(offset)?;
        unsafe {
            let ptr = buffer.buffer.contents().add(offset);
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
        }
    }

    if buffer.flags.contains(BufferFlags::CPU_WRITABLE) && buffer.placement.host_mapped() {
        return Ok(());
    }

    let device_handle = buffer.device_handle;
    let logical_device = state
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    // SAFETY: the arguments are valid for the call and the referenced objects outlive it.
    let staging = unsafe { logical_device.device.newBufferWithBytes_length_options(std::ptr::NonNull::from(data).cast(), mtl::ns_uint(data.len()), MTLResourceOptions::StorageModeShared) }.map(mtl::Buffer::from).ok_or_else(|| anyhow::anyhow!("newBufferWithBytes_length_options returned nil"))?;

    let command_buffer = logical_device.command_queue.commandBuffer().map(mtl::CommandBuffer::from).ok_or_else(|| anyhow::anyhow!("commandBuffer returned nil"))?;
    let blit = command_buffer.blitCommandEncoder().ok_or_else(|| anyhow::anyhow!("blitCommandEncoder returned nil"))?;
    // SAFETY: the arguments are valid for the call and the referenced objects outlive it.
    unsafe { blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&staging, 0, &buffer.buffer, mtl::ns_uint(offset), mtl::ns_uint(data.len())); }
    blit.endEncoding();
    command_buffer.commit();
    command_buffer.waitUntilCompleted();

    Ok(())
}

/// Get the bindless index for a buffer.
pub(super) fn bindless_index(state: &MetalState, buffer_handle: BufferHandle) -> Option<u32> {
    state
        .buffers
        .get(&buffer_handle)
        .map(|b| b.arg_buffer_index)
}

/// Allocate a shared-storage staging buffer for withdraw staging (no argument-buffer slot).
pub(super) fn alloc_readback_buffer(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    size: u64,
) -> Result<BufferHandle> {
    use super::mtl;
    let logical_device = state
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let buffer = logical_device.device.newBufferWithLength_options(mtl::ns_uint(size), mtl::MTLResourceOptions::StorageModeShared
            | mtl::MTLResourceOptions::CPUCacheModeDefaultCache).map(mtl::Buffer::from).ok_or_else(|| anyhow::anyhow!("newBufferWithLength_options returned nil"))?;
    let handle = state.next_buffer_handle;
    state.next_buffer_handle += 1;
    state.buffers.insert(
        &handle,
        BufferState {
            device_handle,
            buffer,
            size,
            #[cfg(test)]
            is_device_allocated: true,
            placement: crate::backend::metal_storage::MetalBufferPlacement::SharedDevice,
            arg_buffer_index: 0,
            flags: BufferFlags::empty(),
            element_stride: None,
            access: BufferKind::Scattered,
            is_withdraw_staging: true,
            texture_copy_footprint: None,
        },
    );
    Ok(handle)
}

pub(super) fn query_texture_copy_footprint(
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

pub(super) fn alloc_texture_readback_staging(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    layout: crate::backend::TextureCopyFootprint,
) -> Result<BufferHandle> {
    let handle = alloc_readback_buffer(state, device_handle, layout.staging_bytes)?;
    state.buffers.replace_with(&handle, |cur| {
        let mut next = cur.clone();
        next.texture_copy_footprint = Some(layout);
        next
    });
    Ok(handle)
}

pub(super) fn read_texture_readback_staging(
    state: &MetalState,
    buffer_handle: BufferHandle,
    layout: crate::backend::TextureCopyFootprint,
    output: &mut [u8],
) -> Result<()> {
    if output.len() as u64 != layout.logical_bytes {
        anyhow::bail!("read_texture_readback_staging size mismatch");
    }
    let buffer = state
        .buffers
        .get(&buffer_handle)
        .context("Invalid buffer handle")?;
    if !buffer.is_withdraw_staging {
        anyhow::bail!("read_texture_readback_staging requires a withdraw staging buffer");
    }
    let row_bytes = layout.tight_row_bytes() as usize;
    let pitch = layout.row_pitch as usize;
    let footprint_offset = usize::try_from(layout.footprint_offset)?;
    unsafe {
        let ptr = buffer.buffer.contents() as *const u8;
        for row in 0..layout.height as usize {
            let src_offset = footprint_offset + row * pitch;
            let dst_offset = row * row_bytes;
            std::ptr::copy_nonoverlapping(
                ptr.add(src_offset),
                output.as_mut_ptr().add(dst_offset),
                row_bytes,
            );
        }
    }
    Ok(())
}

/// Read bytes from a withdraw staging staging buffer.
pub(super) fn read_readback_buffer(
    state: &MetalState,
    buffer_handle: BufferHandle,
    output: &mut [u8],
) -> Result<()> {
    let buffer = state
        .buffers
        .get(&buffer_handle)
        .context("Invalid buffer handle")?;
    if !buffer.is_withdraw_staging {
        anyhow::bail!("read_readback_buffer requires a withdraw staging buffer");
    }
    if output.len() as u64 > buffer.size {
        anyhow::bail!("read_readback_buffer would exceed buffer bounds");
    }
    unsafe {
        let ptr = buffer.buffer.contents() as *const u8;
        std::ptr::copy_nonoverlapping(ptr, output.as_mut_ptr(), output.len());
    }
    Ok(())
}
