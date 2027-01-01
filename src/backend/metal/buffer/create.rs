use super::super::super::{BufferHandle, DeviceHandle};
use super::super::mtl;
use super::super::types::{BufferState, MetalState};
use crate::backend::BufferKind;
use crate::sync::MutexExt;
use crate::types::BufferFlags;
use anyhow::{Context, Result};
use mtl::MTLResourceOptions;
use mtl::{MTLDevice as _, MTLResource as _};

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
    anyhow::ensure!(allocation_size > 0, "buffer size must be non-zero");
    let max_buffer = mtl::u64_from_ns(logical_device.device.maxBufferLength());
    anyhow::ensure!(
        allocation_size <= max_buffer,
        "buffer size {allocation_size} exceeds maxBufferLength {max_buffer}"
    );
    let discrete = logical_device.memory.discrete;
    let host = buffer_is_host_visible(kind, flags, discrete);
    // No size threshold: heap allocation is attempted at any size the
    // device reports as a legal buffer length, and the standalone path
    // below is the fallback when the driver refuses a heap for it.
    let placement = match (host, discrete) {
        (true, false) => MetalBufferPlacement::SharedHeap,
        (true, true) => MetalBufferPlacement::SharedDevice,
        (false, true) => MetalBufferPlacement::PrivateHeap,
        (false, false) => MetalBufferPlacement::PrivateDevice,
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
        let retired = super::super::context::device_retired(state, device_handle);
        let completed =
            super::super::context::snapshot_context_completed_values(state, device_handle);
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

    // On exhaustion the native buffer drops with this error; no slot or
    // handle mapping was recorded.
    let arg_buffer_index = match access {
        BufferKind::Broadcast => logical_device
            .resource_registry
            .register_uniform_buffer(handle)?,
        BufferKind::Scattered => logical_device
            .resource_registry
            .register_storage_buffer(handle)?,
    };
    let encoding_index = match access {
        BufferKind::Broadcast => logical_device
            .resource_registry
            .uniform_global_index(arg_buffer_index),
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
    if offset + encoded_length > logical_device.argument_buffer_size {
        for key in logical_device
            .resource_registry
            .extract_buffer_slots(handle)
        {
            logical_device.resource_registry.free_slot(key);
        }
        anyhow::bail!(
            "buffer argument buffer overflow: offset {offset} + encoded_length \
             {encoded_length} exceeds argument buffer size {}",
            logical_device.argument_buffer_size
        );
    }
    logical_device.argument_encoder.encode_buffer(
        logical_device.argument_buffer.as_ref(),
        offset,
        buffer.as_ref(),
    );
    logical_device.mark_argument_dirty(offset, encoded_length);
    tracing::trace!(
        "Encoded buffer {} at arg buffer offset {} (slot {})",
        handle,
        offset,
        arg_buffer_index,
    );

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

pub(in crate::backend::metal) fn create(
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
