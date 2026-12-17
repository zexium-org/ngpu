//! Buffer management logic.

use super::barriers;
use super::cast::saturating_u32;
use super::types::{BufferState, Dx12State};
use super::{BufferHandle, DeviceHandle};
use crate::backend::BufferKind;
use crate::sync::{MutexExt, RwLockExt};
use crate::types::BufferFlags;
use anyhow::{Context, Result};
use windows::Win32::Graphics::{
    Direct3D12::{
        D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_SYNC_COPY, D3D12_BUFFER_SRV, D3D12_BUFFER_SRV_FLAG_NONE, D3D12_BUFFER_UAV,
        D3D12_BUFFER_UAV_FLAG_NONE, D3D12_COMMAND_LIST_TYPE_DIRECT,
        D3D12_CONSTANT_BUFFER_VIEW_DESC, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD,
        D3D12_MEMORY_POOL_UNKNOWN, D3D12_RANGE, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_SHADER_RESOURCE_VIEW_DESC,
        D3D12_SHADER_RESOURCE_VIEW_DESC_0, D3D12_SRV_DIMENSION_BUFFER,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_UAV_DIMENSION_BUFFER,
        D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC_0,
        ID3D12CommandAllocator, ID3D12CommandList, ID3D12GraphicsCommandList,
        ID3D12GraphicsCommandList7, ID3D12Resource,
    },
    Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC},
};
use windows::core::Interface;

/// Minimum committed width for a uniform (upload) buffer so a CBV can be created.
///
/// [`D3D12_CONSTANT_BUFFER_VIEW_DESC::SizeInBytes`] must be a multiple of 256
/// ([`D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT`]). We align the logical
/// constant data size to that; the resource must be at least that wide.
#[inline]
fn uniform_buffer_allocation_width(logical_size: u64, requested_width: u64) -> u64 {
    debug_assert!(logical_size <= requested_width);
    let cbv_range = (logical_size + 255) & !255;
    requested_width.max(cbv_range)
}

/// Create a buffer with the given size and access pattern.
pub(super) fn create(
    state: &Dx12State,
    device_handle: DeviceHandle,
    logical_size: u64,
    allocation_size: u64,
    access: BufferKind,
    element_stride: Option<u32>,
    flags: BufferFlags,
) -> Result<BufferHandle> {
    debug_assert!(logical_size <= allocation_size);
    let allocation_size = if access == BufferKind::Broadcast {
        uniform_buffer_allocation_width(logical_size, allocation_size)
    } else {
        allocation_size
    };
    let cpu_readable = flags.contains(BufferFlags::CPU_READABLE);
    let cpu_writable = flags.contains(BufferFlags::CPU_WRITABLE);
    let (
        resource,
        upload_buffer,
        is_storage,
        coherent_readback,
        coherent_readback_mapped,
        cpu_writable_upload_mapped,
    ) = {
        let logical_device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Invalid device handle")?;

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
        if cpu_writable && (cpu_readable || flags.contains(BufferFlags::GPU_ONLY)) {
            anyhow::bail!(
                "BufferFlags::CPU_WRITABLE cannot be combined with CPU_READABLE or GPU_ONLY"
            );
        }

        let (heap_type, resource_flags) = if is_storage {
            (
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
        } else {
            (D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE)
        };

        let heap_properties = D3D12_HEAP_PROPERTIES {
            Type: heap_type,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
            MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
            CreationNodeMask: 0,
            VisibleNodeMask: 0,
        };

        let resource_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: allocation_size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: resource_flags,
        };

        let initial_state = if heap_type == D3D12_HEAP_TYPE_UPLOAD {
            D3D12_RESOURCE_STATE_GENERIC_READ
        } else {
            D3D12_RESOURCE_STATE_COMMON
        };

        let mut resource: Option<ID3D12Resource> = None;
        let hr = unsafe {
            logical_device.device.CreateCommittedResource(
                &raw const heap_properties,
                D3D12_HEAP_FLAG_NONE,
                &raw const resource_desc,
                initial_state,
                None,
                &raw mut resource,
            )
        };
        if hr.is_err() {
            crate::signal::push_sync_signal(crate::signal::Signal::Oversubscribed {
                reason: crate::signal::OversubscribedReason::BufferHeap,
                size_hint: allocation_size,
            });
        }
        hr.context("Failed to create buffer resource")?;

        let resource = resource.context("CreateCommittedResource returned null")?;

        let (upload_buffer, cpu_writable_upload_mapped) = if cpu_writable && is_storage {
            let upload_heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_UPLOAD,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
                MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
                CreationNodeMask: 0,
                VisibleNodeMask: 0,
            };
            let upload_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: allocation_size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
            };
            let mut upload: Option<ID3D12Resource> = None;
            unsafe {
                logical_device.device.CreateCommittedResource(
                    &raw const upload_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &raw const upload_desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &raw mut upload,
                )
            }
            .context("Failed to create CPU_WRITABLE upload buffer")?;
            let upload = upload.context("CreateCommittedResource upload returned null")?;
            let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
            let no_read = D3D12_RANGE { Begin: 0, End: 0 };
            unsafe { upload.Map(0, Some(&raw const no_read), Some(&raw mut mapped)) }
                .context("Failed to map CPU_WRITABLE upload buffer")?;
            let p = mapped.cast::<u8>();
            if p.is_null() {
                anyhow::bail!("Map returned null for CPU_WRITABLE upload");
            }
            (Some(upload), Some(p as usize))
        } else {
            (None, None)
        };

        let (coherent_readback, coherent_readback_mapped) = if cpu_readable && is_storage {
            let readback_heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
                MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
                CreationNodeMask: 0,
                VisibleNodeMask: 0,
            };
            let readback_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: allocation_size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
            };
            let mut rb: Option<ID3D12Resource> = None;
            unsafe {
                logical_device.device.CreateCommittedResource(
                    &raw const readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &raw const readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &raw mut rb,
                )
            }
            .context("Failed to create CPU_READABLE readback buffer")?;
            let rb = rb.context("CreateCommittedResource readback returned null")?;
            let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
            let no_read = D3D12_RANGE { Begin: 0, End: 0 };
            unsafe { rb.Map(0, Some(&raw const no_read), Some(&raw mut mapped)) }
                .context("Failed to map CPU_READABLE readback buffer")?;
            let p = mapped.cast::<u8>();
            if p.is_null() {
                anyhow::bail!("Map returned null for CPU_READABLE readback");
            }
            (Some(rb), Some(p as usize))
        } else {
            (None, None)
        };

        (
            resource,
            upload_buffer,
            is_storage,
            coherent_readback,
            coherent_readback_mapped,
            cpu_writable_upload_mapped,
        )
    };
    let handle = state.resources.buffers.write_unpoisoned().alloc_handle();

    let is_uniform = access == BufferKind::Broadcast;
    let (bindless_offset, bindless_srv_offset) = if is_storage || is_uniform {
        let logical_device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Invalid device handle")?;

        if is_storage {
            let stride = element_stride.unwrap_or(4);
            debug_assert!(
                stride > 0
                    && u32::try_from(logical_size).is_ok_and(|size| size.is_multiple_of(stride)),
                "buffer logical size {logical_size} not evenly divisible by element stride {stride} — \
                 likely a stride mismatch (set BufferProxy::element_stride or \
                 update element_stride_for_buffer)"
            );
            let num_elements = saturating_u32(logical_size) / stride;

            let uav_offset = logical_device.resource_registry.register_buffer_uav(handle);

            let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: num_elements,
                        StructureByteStride: stride,
                        CounterOffsetInBytes: 0,
                        Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                    },
                },
            };

            let uav_cpu_handle = unsafe {
                let mut cpu_handle = logical_device
                    .cbv_srv_uav_heap
                    .GetCPUDescriptorHandleForHeapStart();
                cpu_handle.ptr +=
                    (uav_offset * logical_device.cbv_srv_uav_descriptor_size) as usize;
                cpu_handle
            };

            unsafe {
                logical_device.device.CreateUnorderedAccessView(
                    &resource,
                    None,
                    Some(&raw const uav_desc),
                    uav_cpu_handle,
                );
            }

            let srv_offset = logical_device.resource_registry.register_buffer_srv(handle);

            let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: num_elements,
                        StructureByteStride: stride,
                        Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                    },
                },
            };

            let srv_cpu_handle = unsafe {
                let mut cpu_handle = logical_device
                    .cbv_srv_uav_heap
                    .GetCPUDescriptorHandleForHeapStart();
                cpu_handle.ptr +=
                    (srv_offset * logical_device.cbv_srv_uav_descriptor_size) as usize;
                cpu_handle
            };

            unsafe {
                logical_device.device.CreateShaderResourceView(
                    &resource,
                    Some(&raw const srv_desc),
                    srv_cpu_handle,
                );
            }

            tracing::debug!(
                "Created UAV at {} and SRV at {} for storage buffer {}",
                uav_offset,
                srv_offset,
                handle
            );
            (Some(uav_offset), Some(srv_offset))
        } else {
            let cbv_offset = logical_device.resource_registry.register_buffer_cbv(handle);

            let aligned_size = (logical_size + 255) & !255;

            if aligned_size > allocation_size {
                anyhow::bail!(
                    "uniform buffer CBV size {aligned_size} exceeds allocation {allocation_size}"
                );
            }

            let cbv_desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: unsafe { resource.GetGPUVirtualAddress() },
                SizeInBytes: saturating_u32(aligned_size),
            };

            let cbv_handle = unsafe {
                let mut cpu_handle = logical_device
                    .cbv_srv_uav_heap
                    .GetCPUDescriptorHandleForHeapStart();
                cpu_handle.ptr +=
                    (cbv_offset * logical_device.cbv_srv_uav_descriptor_size) as usize;
                cpu_handle
            };

            unsafe {
                logical_device
                    .device
                    .CreateConstantBufferView(Some(&raw const cbv_desc), cbv_handle);
            }

            tracing::debug!(
                "Created CBV for buffer {} at heap offset {}",
                handle,
                cbv_offset
            );
            (Some(cbv_offset), None)
        }
    } else {
        (None, None)
    };

    state.resources.buffers.write_unpoisoned().entries.insert(
        handle,
        BufferState {
            device_handle,
            resource,
            size: logical_size,
            allocation_size,
            bindless_offset,
            bindless_srv_offset,
            is_storage,
            upload_buffer,
            element_stride,
            is_view: false,
            coherent_readback,
            coherent_readback_mapped,
            cpu_writable_upload_mapped,
            flags,
            transient_placed: false,
            parent_for_view: None,
            view_byte_offset: None,
            is_reserved: false,
            tile_byte_size: 0,
            reserved_tiles: Vec::new(),
            is_withdraw_staging: false,
            texture_copy_footprint: None,
        },
    );

    Ok(handle)
}

/// Destroy a buffer, queueing both the D3D12 resources and the bindless
/// descriptor slots for deferred deletion after in-flight GPU work completes.
/// For views, only the descriptor slots are deferred.
pub(super) fn destroy(state: &Dx12State, buffer_handle: BufferHandle) {
    let Some(buffer) = ({
        let mut buffers = state.resources.buffers.write_unpoisoned();
        buffers.entries.remove(&buffer_handle)
    }) else {
        return;
    };
    let Some(device) = state.devices.logical.get(&buffer.device_handle) else {
        return;
    };
    let ctx_h = super::context::destroy_attribution_context(state, buffer.device_handle);
    let base = super::context::reclamation_requirements(state, buffer.device_handle, ctx_h);
    let requirements = {
        let registry = device.descriptors.lock_unpoisoned();
        registry.bindless_retirement_requirements_for_buffer(buffer_handle, base)
    };
    if buffer.is_view {
        let deletion = super::types::PendingDeletion::BufferView { buffer_handle };
        queue_pending_deletion(device, requirements, deletion);
        return;
    }

    if buffer.transient_placed {
        device
            .descriptors
            .lock_unpoisoned()
            .reclaim_buffer_slots(buffer_handle);
        return;
    }
    if buffer.coherent_readback_mapped.is_some() {
        let no_write = D3D12_RANGE { Begin: 0, End: 0 };
        if buffer.is_withdraw_staging {
            unsafe { buffer.resource.Unmap(0, Some(&raw const no_write)) };
        } else if let Some(ref rb) = buffer.coherent_readback {
            unsafe { rb.Unmap(0, Some(&raw const no_write)) };
        }
    }
    let deletion = super::types::PendingDeletion::Buffer {
        buffer_handle,
        resource: buffer.resource,
        upload_buffer: buffer.upload_buffer,
        coherent_readback: buffer.coherent_readback,
        reserved_tiles: if buffer.is_reserved {
            Some(buffer.reserved_tiles)
        } else {
            None
        },
    };
    queue_pending_deletion(device, requirements, deletion);
}

/// Queue a bindless-tracked (buffer/view) deletion on the device-level requirement-gated
/// queue. Always device-level, never a per-context queue: `requirements` may legitimately
/// list more than one context (any live context that has referenced the bindless slot), and
/// a per-context queue can only ever be drained against its own single fence.
fn queue_pending_deletion(
    device: &super::types::LogicalDevice,
    requirements: Vec<(super::ContextHandle, u64)>,
    deletion: super::types::PendingDeletion,
) {
    device
        .deletion_queue
        .lock_unpoisoned()
        .queue(requirements, deletion);
}

/// Max size for the staging/upload buffer used in chunked writes.
/// Large uploads are split into chunks of this size to avoid massive staging allocations.
const UPLOAD_CHUNK_SIZE: u64 = 16 * 1024 * 1024;

/// Size of the per-device zero-filled UPLOAD-heap buffer used as the source for
/// `CopyBufferRegion` clears. Matches `UPLOAD_CHUNK_SIZE` so any single chunk fits.
pub(super) const ZERO_BUFFER_SIZE: u64 = UPLOAD_CHUNK_SIZE;

/// Ensure the upload (staging) buffer exists for a DEFAULT-heap storage buffer.
///
/// Called by `ComputeCommand::WriteBuffer` handling in `compute::submit` so the
/// upload resource is ready before command recording begins.
pub(super) fn ensure_upload_buffer(
    state: &Dx12State,
    buffer_handle: BufferHandle,
    min_size: u64,
) -> Result<()> {
    let needed = min_size.clamp(1, UPLOAD_CHUNK_SIZE);
    let device_handle = {
        let buffers_read = state.resources.buffers.read_unpoisoned();
        let buffer = buffers_read
            .entries
            .get(&buffer_handle)
            .context("ensure_upload_buffer: invalid handle")?;
        if let Some(existing) = buffer.upload_buffer.as_ref() {
            let width = unsafe { existing.GetDesc().Width };
            if width >= needed {
                return Ok(());
            }
        }
        let owned = buffer.device_handle;
        drop(buffers_read);
        owned
    };
    let chunk_size = UPLOAD_CHUNK_SIZE;
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("ensure_upload_buffer: invalid device")?;
    let upload_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    };
    let upload_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: chunk_size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut upload: Option<ID3D12Resource> = None;
    unsafe {
        logical_device.device.CreateCommittedResource(
            &raw const upload_heap,
            D3D12_HEAP_FLAG_NONE,
            &raw const upload_desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &raw mut upload,
        )
    }
    .context("ensure_upload_buffer: create failed")?;
    state
        .resources
        .buffers
        .write_unpoisoned()
        .entries
        .get_mut(&buffer_handle)
        .context("Invalid buffer handle")?
        .upload_buffer = Some(upload.context("Upload buffer is null")?);
    Ok(())
}

/// View tightly packed bytes in a CPU-writable storage buffer's upload mapping.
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
    let base = buffer
        .cpu_writable_upload_mapped
        .context("cpu_writable_flat_slice: missing upload mapping")?;
    Ok(unsafe {
        std::slice::from_raw_parts((base as *const u8).add(usize::try_from(offset)?), len)
    })
}

/// Write data to a buffer at the specified offset.
///
/// For storage buffers (DEFAULT heap), uses a capped-size upload buffer and copies
/// in chunks to avoid doubling memory for huge buffers. For UPLOAD heap buffers
/// (uniform), maps directly.
pub(super) fn write(
    state: &Dx12State,
    buffer_handle: BufferHandle,
    offset: u64,
    data: &[u8],
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }

    let buffers_read = state.resources.buffers.read_unpoisoned();
    let buffer = buffers_read
        .entries
        .get(&buffer_handle)
        .context("Invalid buffer handle")?;

    if offset + data.len() as u64 > buffer.size {
        anyhow::bail!("Write would exceed buffer bounds");
    }

    if buffer.is_storage
        && let Some(stride) = buffer.element_stride
        && stride > 0
        && !u32::try_from(data.len())?.is_multiple_of(stride)
    {
        tracing::warn!(
            "write of {} bytes to buffer (handle={}) with element stride {} \
                     — data length is not a multiple of stride, possible type mismatch",
            data.len(),
            buffer_handle,
            stride,
        );
    }

    if buffer.flags.contains(BufferFlags::CPU_WRITABLE)
        && let Some(base) = buffer.cpu_writable_upload_mapped
    {
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                (base as *mut u8).add(usize::try_from(offset)?),
                data.len(),
            );
        }
        return Ok(());
    }

    if !buffer.is_storage {
        let mut mapped_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let read_range = D3D12_RANGE { Begin: 0, End: 0 };
        unsafe {
            buffer
                .resource
                .Map(0, Some(&raw const read_range), Some(&raw mut mapped_ptr))
        }
        .context("Failed to map buffer")?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                mapped_ptr.cast::<u8>().add(usize::try_from(offset)?),
                data.len(),
            );
        }
        let written_range = D3D12_RANGE {
            Begin: usize::try_from(offset)?,
            End: usize::try_from(offset)? + data.len(),
        };
        unsafe { buffer.resource.Unmap(0, Some(&raw const written_range)) };
        return Ok(());
    }

    let data_len = data.len() as u64;
    let needed_chunk = data_len.min(UPLOAD_CHUNK_SIZE);

    let device_handle = buffer.device_handle;
    let main_resource = buffer.resource.clone();
    drop(buffers_read);

    ensure_upload_buffer(state, buffer_handle, needed_chunk)?;

    let upload_buf = state
        .resources
        .buffers
        .read_unpoisoned()
        .entries
        .get(&buffer_handle)
        .context("Invalid buffer handle")?
        .upload_buffer
        .as_ref()
        .context("Upload buffer not allocated")?
        .clone();
    let upload_buf_size = unsafe { upload_buf.GetDesc().Width }.clamp(1, UPLOAD_CHUNK_SIZE);

    let mut written = 0u64;
    while written < data_len {
        let this_chunk = (data_len - written).min(upload_buf_size);
        let src_slice = data
            .get(usize::try_from(written)?..usize::try_from(written + this_chunk)?)
            .context("upload write range out of bounds")?;

        let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
        let no_read = D3D12_RANGE { Begin: 0, End: 0 };
        unsafe { upload_buf.Map(0, Some(&raw const no_read), Some(&raw mut mapped)) }
            .context("Failed to map upload buffer")?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                src_slice.as_ptr(),
                mapped.cast::<u8>(),
                usize::try_from(this_chunk)?,
            );
        }
        let write_range = D3D12_RANGE {
            Begin: 0,
            End: usize::try_from(this_chunk)?,
        };
        unsafe { upload_buf.Unmap(0, Some(&raw const write_range)) };

        let device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Invalid device handle")?;

        let alloc: ID3D12CommandAllocator = unsafe {
            device
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
        }
        .context("Failed to create command allocator")?;
        let cmd: ID3D12GraphicsCommandList = unsafe {
            device
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
        }
        .context("Failed to create command list")?;
        let cmd7: ID3D12GraphicsCommandList7 = cmd.cast().context("ID3D12GraphicsCommandList7")?;

        let dst_offset = offset + written;
        let mut b_pre = [barriers::buffer_barrier_full(
            &main_resource,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_COMMON,
            D3D12_BARRIER_ACCESS_COPY_DEST,
        )];
        unsafe {
            barriers::barrier_buffers(&cmd7, &b_pre);
            barriers::drop_buffer_barriers(&mut b_pre);
            cmd.CopyBufferRegion(&main_resource, dst_offset, &upload_buf, 0, this_chunk);
        }
        let mut b_post = [barriers::buffer_barrier_full(
            &main_resource,
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_ACCESS_COPY_DEST,
            D3D12_BARRIER_ACCESS_COMMON,
        )];
        unsafe {
            barriers::barrier_buffers(&cmd7, &b_post);
            barriers::drop_buffer_barriers(&mut b_post);
        }
        unsafe { cmd.Close() }.context("Failed to close command list")?;

        let lists: [Option<ID3D12CommandList>; 1] = [Some(cmd.cast()?)];
        let fence_value = super::utils::execute_command_lists_and_signal_device(device, &lists)?;
        super::utils::wait_for_fence(&device.fence, fence_value)?;

        written += this_chunk;
    }

    Ok(())
}

/// Get the bindless descriptor index for a buffer, if any.
pub(super) fn bindless_index(state: &Dx12State, buffer_handle: BufferHandle) -> Option<u32> {
    state
        .resources
        .buffers
        .read_unpoisoned()
        .entries
        .get(&buffer_handle)
        .and_then(|b| b.bindless_offset)
}

/// Resolve which SRV/UAV/CBV view a bindless heap index refers to.
pub(super) fn bindless_slot_kind_for_index(
    buffers: &std::collections::HashMap<super::BufferHandle, super::types::BufferState>,
    device_handle: super::DeviceHandle,
    index: u32,
) -> Option<crate::types::BindlessSlotKind> {
    use crate::types::BindlessSlotKind;
    for b in buffers.values() {
        if b.device_handle != device_handle {
            continue;
        }
        if b.bindless_srv_offset == Some(index) {
            return Some(BindlessSlotKind::ReadOnlySrv);
        }
        if b.bindless_offset == Some(index) {
            return Some(if b.is_storage {
                BindlessSlotKind::StorageUav
            } else {
                BindlessSlotKind::UniformCbv
            });
        }
    }
    None
}
/// Get the SRV (read-only / `StructuredBuffer`) bindless index for a storage buffer.
/// Scattered buffers have both a UAV (at `bindless_offset`) and an SRV (at `bindless_srv_offset`).
pub(super) fn bindless_srv_index(state: &Dx12State, buffer_handle: BufferHandle) -> Option<u32> {
    state
        .resources
        .buffers
        .read_unpoisoned()
        .entries
        .get(&buffer_handle)
        .and_then(|b| b.bindless_srv_offset.or(b.bindless_offset))
}

/// Allocate a persistently mapped READBACK staging buffer for withdraw staging.
pub(super) fn alloc_readback_buffer(
    state: &Dx12State,
    device_handle: DeviceHandle,
    size: u64,
) -> Result<BufferHandle> {
    use windows::Win32::Graphics::{
        Direct3D12::{
            D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_TYPE_READBACK, D3D12_MEMORY_POOL_UNKNOWN, D3D12_RANGE, D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Resource,
        },
        Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC},
    };

    let device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let readback_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    };
    let readback_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        device.device.CreateCommittedResource(
            &raw const readback_heap,
            D3D12_HEAP_FLAG_NONE,
            &raw const readback_desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &raw mut resource,
        )
    }
    .context("Failed to create withdraw staging buffer")?;
    let resource = resource.context("CreateCommittedResource readback returned null")?;
    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
    let no_read = D3D12_RANGE { Begin: 0, End: 0 };
    unsafe { resource.Map(0, Some(&raw const no_read), Some(&raw mut mapped)) }
        .context("Failed to map withdraw staging buffer")?;
    let mapped_addr = mapped as usize;

    let handle = state.resources.buffers.write_unpoisoned().alloc_handle();
    state.resources.buffers.write_unpoisoned().entries.insert(
        handle,
        BufferState {
            device_handle,
            resource,
            size,
            allocation_size: size,
            bindless_offset: None,
            bindless_srv_offset: None,
            is_storage: false,
            upload_buffer: None,
            element_stride: None,
            is_view: false,
            coherent_readback: None,
            coherent_readback_mapped: Some(mapped_addr),
            cpu_writable_upload_mapped: None,
            flags: BufferFlags::empty(),
            transient_placed: false,
            parent_for_view: None,
            view_byte_offset: None,
            is_reserved: false,
            tile_byte_size: 0,
            reserved_tiles: Vec::new(),
            is_withdraw_staging: true,
            texture_copy_footprint: None,
        },
    );
    Ok(handle)
}

/// Allocate a persistently mapped READBACK staging buffer for texture withdraw staging.
pub(super) fn alloc_texture_readback_staging(
    state: &Dx12State,
    device_handle: DeviceHandle,
    layout: crate::backend::TextureCopyFootprint,
) -> Result<BufferHandle> {
    use windows::Win32::Graphics::{
        Direct3D12::{
            D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_TYPE_READBACK, D3D12_MEMORY_POOL_UNKNOWN, D3D12_RANGE, D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Resource,
        },
        Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC},
    };

    let device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let readback_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    };
    let readback_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: layout.staging_bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        device.device.CreateCommittedResource(
            &raw const readback_heap,
            D3D12_HEAP_FLAG_NONE,
            &raw const readback_desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &raw mut resource,
        )
    }
    .context("Failed to create texture withdraw staging buffer")?;
    let resource = resource.context("CreateCommittedResource texture readback returned null")?;
    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
    let no_read = D3D12_RANGE { Begin: 0, End: 0 };
    unsafe { resource.Map(0, Some(&raw const no_read), Some(&raw mut mapped)) }
        .context("Failed to map texture withdraw staging buffer")?;
    let mapped_addr = mapped as usize;

    let handle = state.resources.buffers.write_unpoisoned().alloc_handle();
    state.resources.buffers.write_unpoisoned().entries.insert(
        handle,
        BufferState {
            device_handle,
            resource,
            size: layout.staging_bytes,
            allocation_size: layout.staging_bytes,
            bindless_offset: None,
            bindless_srv_offset: None,
            is_storage: false,
            upload_buffer: None,
            element_stride: None,
            is_view: false,
            coherent_readback: None,
            coherent_readback_mapped: Some(mapped_addr),
            cpu_writable_upload_mapped: None,
            flags: BufferFlags::empty(),
            transient_placed: false,
            parent_for_view: None,
            view_byte_offset: None,
            is_reserved: false,
            tile_byte_size: 0,
            reserved_tiles: Vec::new(),
            is_withdraw_staging: true,
            texture_copy_footprint: Some(layout),
        },
    );
    Ok(handle)
}

/// Read tight linear bytes from a texture withdraw staging staging buffer.
pub(super) fn read_texture_readback_staging(
    buffers: &std::collections::HashMap<BufferHandle, BufferState>,
    buffer_handle: BufferHandle,
    layout: crate::backend::TextureCopyFootprint,
    output: &mut [u8],
) -> Result<()> {
    let buffer = buffers
        .get(&buffer_handle)
        .context("Invalid buffer handle")?;
    if !buffer.is_withdraw_staging {
        anyhow::bail!("read_texture_readback_staging requires a withdraw staging buffer");
    }
    if output.len() as u64 != layout.logical_bytes {
        anyhow::bail!("read_texture_readback_staging size mismatch");
    }
    let base = buffer
        .coherent_readback_mapped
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
    Ok(())
}

/// Read bytes from a withdraw staging staging buffer.
pub(super) fn read_readback_buffer(
    buffers: &std::collections::HashMap<BufferHandle, BufferState>,
    buffer_handle: BufferHandle,
    output: &mut [u8],
) -> Result<()> {
    let Some(buffer) = buffers.get(&buffer_handle) else {
        anyhow::bail!("Invalid buffer handle");
    };
    if !buffer.is_withdraw_staging {
        anyhow::bail!("read_readback_buffer requires a withdraw staging buffer");
    }
    let base = buffer
        .coherent_readback_mapped
        .context("withdraw staging buffer not mapped")?;
    if output.len() as u64 > buffer.size {
        anyhow::bail!("read_readback_buffer would exceed buffer bounds");
    }
    let p = base as *const u8;
    unsafe {
        std::ptr::copy_nonoverlapping(p, output.as_mut_ptr(), output.len());
    }
    Ok(())
}
