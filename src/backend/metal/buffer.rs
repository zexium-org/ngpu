use super::super::{BufferHandle, DeviceHandle};
use super::mtl;
use super::types::{
    ARGUMENT_BUFFER_SIZE, BufferState, MAX_HEAP_SIZE, MetalState, ResourceRegistry,
};
use crate::backend::BufferKind;
use crate::sync::MutexExt;
use crate::types::BufferFlags;
use anyhow::{Context, Result};
use mtl::MTLResourceOptions;
use mtl::{
    MTLBlitCommandEncoder as _, MTLBuffer as _, MTLCommandBuffer as _, MTLCommandEncoder as _,
    MTLCommandQueue as _, MTLDevice as _, MTLResource as _,
};

/// Heap buffer, or standalone when the heap cannot hold it. Host-visible buffers
/// are Shared (heap on Apple-family, standalone where the heap is Private);
/// GPU-only buffers are Private. On heap saturation: drain-and-retry, then wait
/// for the oldest in-flight command buffer and retry.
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

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let discrete = logical_device.memory.discrete;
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
        let buf = logical_device
            .device
            .newBufferWithLength_options(mtl::ns_uint(allocation_size), options)
            .map(mtl::Buffer::from)
            .ok_or_else(|| anyhow::anyhow!("newBufferWithLength_options returned nil"))?;
        debug_assert_not_managed(&buf);
        return Ok((buf, true, placement));
    }

    {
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
        let completed = super::context::snapshot_context_completed_values(state, device_handle);
        logical_device.process_deletion_queue_up_to(retired, Some(&completed));
        logical_device
            .heap_allocator
            .lock_unpoisoned()
            .compact_overflow();
    }
    {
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
    let buf = logical_device
        .device
        .newBufferWithLength_options(mtl::ns_uint(allocation_size), options)
        .map(mtl::Buffer::from)
        .ok_or_else(|| anyhow::anyhow!("newBufferWithLength_options returned nil"))?;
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
    element_stride: Option<u32>,
    access: BufferKind,
    flags: BufferFlags,
) -> Result<()> {
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;

    let arg_buffer_index = match access {
        BufferKind::Broadcast => logical_device
            .resource_registry
            .register_uniform_buffer(handle),
        BufferKind::Scattered => logical_device
            .resource_registry
            .register_storage_buffer(handle),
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

    let encoded_length = mtl::u64_from_ns(logical_device.argument_encoder.encoded_length());
    let offset = u64::from(encoding_index) * encoded_length;
    if offset + encoded_length <= ARGUMENT_BUFFER_SIZE {
        logical_device.argument_encoder.encode_buffer(
            logical_device.argument_buffer.as_ref(),
            offset,
            buffer.as_ref(),
        );
        tracing::trace!(
            "Encoded buffer {} at arg buffer offset {} (slot {})",
            handle,
            offset,
            arg_buffer_index,
        );
    }

    state.resources.buffers.insert(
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

    let handle = state.resources.next_buffer_handle;
    state.resources.next_buffer_handle += 1;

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
        element_stride,
        access,
        flags,
    )?;

    Ok(handle)
}

/// Slot recycling and physical teardown use per-slot `slot_last_seen` epochs
/// (max, merged with any reclamation barrier), never a device-wide guess that
/// could free a slot another context still references.
pub(super) fn destroy(state: &mut MetalState, buffer_handle: BufferHandle) {
    let gpu_idle = super::gpu_is_idle(state);
    if let Some(buffer) = state.resources.buffers.remove(&buffer_handle) {
        let device_handle = buffer.device_handle;
        let ctx_h = super::context::context_handle_for_thread(state, device_handle);
        let base_barrier = super::context::reclamation_barrier(state, device_handle, gpu_idle);
        let base = ctx_h
            .filter(|_| !gpu_idle && base_barrier > 0)
            .map_or_default(|h| vec![(h, base_barrier)]);

        let barrier = state
            .devices
            .logical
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
            && let Some(sc_arc) = state.contexts.map.get(&h)
        {
            sc_arc
                .lock_unpoisoned()
                .deletion_queue
                .queue(barrier, deletion);
            return;
        }
        if let Some(device) = state.devices.logical.get(&device_handle) {
            device
                .deletion_queue
                .lock_unpoisoned()
                .queue(barrier, deletion);
        }
    }
}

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
        std::slice::from_raw_parts(
            buffer.buffer.contents().cast::<u8>().add(offset).as_ptr(),
            len,
        )
    })
}

/// `CPU_WRITABLE` buffers are persistently mapped; callers write only when settled
/// or fresh. Other buffers also get a queue-ordered blit copy, since a host
/// `contents()` write alone is not ordered before later dispatches (stale reads).
pub(super) fn write(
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
    command_buffer.commit();
    command_buffer.waitUntilCompleted();

    Ok(())
}

pub(super) fn bindless_index(state: &MetalState, buffer_handle: BufferHandle) -> Option<u32> {
    state
        .resources
        .buffers
        .get(&buffer_handle)
        .map(|b| b.arg_buffer_index)
}

/// Shared staging buffer for withdraw staging; no argument-buffer slot.
pub(super) fn alloc_readback_buffer(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    size: u64,
) -> Result<BufferHandle> {
    use super::mtl;
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let buffer = logical_device
        .device
        .newBufferWithLength_options(
            mtl::ns_uint(size),
            mtl::MTLResourceOptions::StorageModeShared
                | mtl::MTLResourceOptions::CPUCacheModeDefaultCache,
        )
        .map(mtl::Buffer::from)
        .ok_or_else(|| anyhow::anyhow!("newBufferWithLength_options returned nil"))?;
    let handle = state.resources.next_buffer_handle;
    state.resources.next_buffer_handle += 1;
    state.resources.buffers.insert(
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
    state.resources.buffers.replace_with(&handle, |cur| {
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
        .resources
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
        let ptr = buffer.buffer.contents().cast::<u8>().as_ptr().cast_const();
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

pub(super) fn read_readback_buffer(
    state: &MetalState,
    buffer_handle: BufferHandle,
    output: &mut [u8],
) -> Result<()> {
    let buffer = state
        .resources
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
        let ptr = buffer.buffer.contents().cast::<u8>().as_ptr().cast_const();
        std::ptr::copy_nonoverlapping(ptr, output.as_mut_ptr(), output.len());
    }
    Ok(())
}
