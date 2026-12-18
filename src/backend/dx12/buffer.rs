//! Buffer management logic.

use super::barriers;
use super::cast::saturating_u32;
use super::types::{BufferState, BufferTraits, Dx12State, LogicalDevice};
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
        D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_HEAP_TYPE, D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATES,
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
    let is_storage = access == BufferKind::Scattered;
    let is_uniform = access == BufferKind::Broadcast;
    validate_buffer_flags(flags, is_storage)?;

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let resource = create_main_resource(logical_device, is_storage, allocation_size)?;

    let (upload_buffer, cpu_writable_upload_mapped) =
        if flags.contains(BufferFlags::CPU_WRITABLE) && is_storage {
            let (upload, mapped) = create_mapped_buffer(
                logical_device,
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                allocation_size,
                "CPU_WRITABLE upload buffer",
            )?;
            (Some(upload), Some(mapped))
        } else {
            (None, None)
        };
    let (coherent_readback, coherent_readback_mapped) =
        if flags.contains(BufferFlags::CPU_READABLE) && is_storage {
            let (readback, mapped) = create_mapped_buffer(
                logical_device,
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
                allocation_size,
                "CPU_READABLE readback buffer",
            )?;
            (Some(readback), Some(mapped))
        } else {
            (None, None)
        };

    let handle = state.resources.buffers.write_unpoisoned().alloc_handle();
    let (bindless_offset, bindless_srv_offset) = if is_storage {
        let (uav, srv) =
            create_storage_views(logical_device, handle, &resource, logical_size, element_stride);
        (Some(uav), Some(srv))
    } else if is_uniform {
        let cbv =
            create_uniform_view(logical_device, handle, &resource, logical_size, allocation_size)?;
        (Some(cbv), None)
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
            traits: if is_storage {
                BufferTraits::STORAGE
            } else {
                BufferTraits::empty()
            },
            upload_buffer,
            element_stride,
            coherent_readback,
            coherent_readback_mapped,
            cpu_writable_upload_mapped,
            flags,
            parent_for_view: None,
            view_byte_offset: None,
            tile_byte_size: 0,
            reserved_tiles: Vec::new(),
            texture_copy_footprint: None,
        },
    );

    Ok(handle)
}

/// Rejects CPU access flags that are invalid for the buffer kind or mutually exclusive.
fn validate_buffer_flags(flags: BufferFlags, is_storage: bool) -> Result<()> {
    let cpu_readable = flags.contains(BufferFlags::CPU_READABLE);
    let cpu_writable = flags.contains(BufferFlags::CPU_WRITABLE);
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
        anyhow::bail!("BufferFlags::CPU_WRITABLE cannot be combined with CPU_READABLE or GPU_ONLY");
    }
    Ok(())
}

const fn buffer_heap(heap_type: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    }
}

const fn buffer_resource_desc(width: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    }
}

/// Creates a committed buffer of `width` bytes; `Ok(None)` when D3D12 returns no resource.
fn create_committed_buffer(
    device: &LogicalDevice,
    heap_type: D3D12_HEAP_TYPE,
    resource_flags: D3D12_RESOURCE_FLAGS,
    width: u64,
    initial_state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<Option<ID3D12Resource>> {
    let heap = buffer_heap(heap_type);
    let desc = buffer_resource_desc(width, resource_flags);
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: `heap`, `desc` and `resource` are locals that outlive the call.
    unsafe {
        device.device.CreateCommittedResource(
            &raw const heap,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            initial_state,
            None,
            &raw mut resource,
        )
    }?;
    Ok(resource)
}

/// Creates the GPU-visible resource; signals oversubscription when the heap allocation fails.
fn create_main_resource(
    device: &LogicalDevice,
    is_storage: bool,
    allocation_size: u64,
) -> Result<ID3D12Resource> {
    let (heap_type, resource_flags, initial_state) = if is_storage {
        (
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
    } else {
        (
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
    };
    let created =
        create_committed_buffer(device, heap_type, resource_flags, allocation_size, initial_state);
    if created.is_err() {
        crate::signal::push_sync_signal(crate::signal::Signal::Oversubscribed {
            reason: crate::signal::OversubscribedReason::BufferHeap,
            size_hint: allocation_size,
        });
    }
    created
        .context("Failed to create buffer resource")?
        .context("CreateCommittedResource returned null")
}

/// Creates a buffer on `heap_type` and maps it for the lifetime of the resource.
///
/// The mapping is never unmapped explicitly: D3D12 releases it with the resource, and the
/// returned address stays valid while the resource is alive (the caller stores both together).
fn create_mapped_buffer(
    device: &LogicalDevice,
    heap_type: D3D12_HEAP_TYPE,
    initial_state: D3D12_RESOURCE_STATES,
    width: u64,
    label: &str,
) -> Result<(ID3D12Resource, usize)> {
    let resource = create_committed_buffer(
        device,
        heap_type,
        D3D12_RESOURCE_FLAG_NONE,
        width,
        initial_state,
    )
    .with_context(|| format!("Failed to create {label}"))?
    .with_context(|| format!("CreateCommittedResource {label} returned null"))?;

    let no_read = D3D12_RANGE { Begin: 0, End: 0 };
    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: subresource 0 of a buffer; `no_read` and `mapped` outlive the call.
    unsafe { resource.Map(0, Some(&raw const no_read), Some(&raw mut mapped)) }
        .with_context(|| format!("Failed to map {label}"))?;
    let address = mapped.cast::<u8>();
    anyhow::ensure!(!address.is_null(), "Map returned null for {label}");
    Ok((resource, address as usize))
}

/// CPU descriptor handle of slot `offset` in the device's CBV/SRV/UAV heap.
fn cbv_srv_uav_cpu_handle(device: &LogicalDevice, offset: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    // SAFETY: `cbv_srv_uav_heap` is a live descriptor heap owned by `device`.
    let mut handle = unsafe { device.cbv_srv_uav_heap.GetCPUDescriptorHandleForHeapStart() };
    handle.ptr += (offset * device.cbv_srv_uav_descriptor_size) as usize;
    handle
}

/// Registers and writes the UAV and SRV of a storage buffer; returns `(uav, srv)` heap offsets.
fn create_storage_views(
    device: &LogicalDevice,
    handle: BufferHandle,
    resource: &ID3D12Resource,
    logical_size: u64,
    element_stride: Option<u32>,
) -> (u32, u32) {
    let stride = element_stride.unwrap_or(4);
    debug_assert!(
        stride > 0 && u32::try_from(logical_size).is_ok_and(|size| size.is_multiple_of(stride)),
        "buffer logical size {logical_size} not evenly divisible by element stride {stride} — \
         likely a stride mismatch (set BufferProxy::element_stride or \
         update element_stride_for_buffer)"
    );
    let num_elements = saturating_u32(logical_size) / stride;

    let uav_offset = device.resource_registry.register_buffer_uav(handle);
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
    // SAFETY: `resource` is live; the destination handle addresses the slot just registered.
    unsafe {
        device.device.CreateUnorderedAccessView(
            resource,
            None,
            Some(&raw const uav_desc),
            cbv_srv_uav_cpu_handle(device, uav_offset),
        );
    }

    let srv_offset = device.resource_registry.register_buffer_srv(handle);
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
    // SAFETY: as above, for the SRV slot.
    unsafe {
        device.device.CreateShaderResourceView(
            resource,
            Some(&raw const srv_desc),
            cbv_srv_uav_cpu_handle(device, srv_offset),
        );
    }

    tracing::debug!(
        "Created UAV at {} and SRV at {} for storage buffer {}",
        uav_offset,
        srv_offset,
        handle
    );
    (uav_offset, srv_offset)
}

/// Registers and writes the CBV of a uniform buffer; returns its heap offset.
fn create_uniform_view(
    device: &LogicalDevice,
    handle: BufferHandle,
    resource: &ID3D12Resource,
    logical_size: u64,
    allocation_size: u64,
) -> Result<u32> {
    let aligned_size = (logical_size + 255) & !255;
    anyhow::ensure!(
        aligned_size <= allocation_size,
        "uniform buffer CBV size {aligned_size} exceeds allocation {allocation_size}"
    );
    let cbv_offset = device.resource_registry.register_buffer_cbv(handle);
    let cbv_desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        // SAFETY: `resource` is a live buffer.
        BufferLocation: unsafe { resource.GetGPUVirtualAddress() },
        SizeInBytes: saturating_u32(aligned_size),
    };
    // SAFETY: the destination handle addresses the slot just registered.
    unsafe {
        device
            .device
            .CreateConstantBufferView(Some(&raw const cbv_desc), cbv_srv_uav_cpu_handle(device, cbv_offset));
    }
    tracing::debug!(
        "Created CBV for buffer {} at heap offset {}",
        handle,
        cbv_offset
    );
    Ok(cbv_offset)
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
    if buffer.traits.contains(BufferTraits::VIEW) {
        let deletion = super::types::PendingDeletion::BufferView { buffer_handle };
        queue_pending_deletion(device, requirements, deletion);
        return;
    }

    if buffer.traits.contains(BufferTraits::TRANSIENT_PLACED) {
        device
            .descriptors
            .lock_unpoisoned()
            .reclaim_buffer_slots(buffer_handle);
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
    let deletion = super::types::PendingDeletion::Buffer {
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

    check_write_range(buffer, offset, data.len())?;
    warn_on_stride_mismatch(buffer, buffer_handle, data.len())?;

    if buffer.flags.contains(BufferFlags::CPU_WRITABLE)
        && let Some(base) = buffer.cpu_writable_upload_mapped
    {
        // SAFETY: `base` is the persistent mapping of `buffer.resource` (upload heap, `buffer.size`
        // bytes), alive while `buffers_read` borrows `buffer`; `check_write_range` bounds the range.
        return unsafe { copy_to_mapped(base as *mut u8, offset, data) };
    }

    if !buffer.is_storage() {
        return write_via_map(buffer, offset, data);
    }

    let device_handle = buffer.device_handle;
    let main_resource = buffer.resource.clone();
    drop(buffers_read);

    write_via_upload(state, buffer_handle, device_handle, &main_resource, offset, data)
}

/// Rejects ranges that overflow `u64` or exceed `buffer.size`.
fn check_write_range(buffer: &BufferState, offset: u64, len: usize) -> Result<()> {
    let end = offset
        .checked_add(len as u64)
        .context("Write range overflows u64")?;
    anyhow::ensure!(end <= buffer.size, "Write would exceed buffer bounds");
    Ok(())
}

/// Logs a warning when a storage-buffer write is not a whole number of elements.
fn warn_on_stride_mismatch(buffer: &BufferState, handle: BufferHandle, len: usize) -> Result<()> {
    if buffer.is_storage()
        && let Some(stride) = buffer.element_stride
        && stride > 0
        && !u32::try_from(len)?.is_multiple_of(stride)
    {
        tracing::warn!(
            "write of {len} bytes to buffer (handle={handle}) with element stride {stride} \
             — data length is not a multiple of stride, possible type mismatch",
        );
    }
    Ok(())
}

/// Copies `data` to `base + offset`.
///
/// # Safety
/// - `base` points to a live mapping of at least `offset + data.len()` bytes.
/// - The mapping does not overlap `data` (host slice vs. GPU-visible mapping).
unsafe fn copy_to_mapped(base: *mut u8, offset: u64, data: &[u8]) -> Result<()> {
    let offset = usize::try_from(offset)?;
    // SAFETY: range containment and non-overlap are guaranteed by the caller.
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), base.add(offset), data.len()) };
    Ok(())
}

/// Writes to a non-storage (upload/readback heap) buffer through `Map`/`Unmap`.
fn write_via_map(buffer: &BufferState, offset: u64, data: &[u8]) -> Result<()> {
    let begin = usize::try_from(offset)?;
    let written_range = D3D12_RANGE {
        Begin: begin,
        End: begin + data.len(),
    };
    let read_range = D3D12_RANGE { Begin: 0, End: 0 };
    let mut mapped_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: subresource 0 of a buffer; `read_range` and `mapped_ptr` outlive the call.
    unsafe {
        buffer
            .resource
            .Map(0, Some(&raw const read_range), Some(&raw mut mapped_ptr))
    }
    .context("Failed to map buffer")?;
    // SAFETY: `Map` succeeded, so `mapped_ptr` addresses `buffer.size` bytes until `Unmap`;
    // the caller bounded `offset + data.len()` by `buffer.size`.
    let copied = unsafe { copy_to_mapped(mapped_ptr.cast::<u8>(), offset, data) };
    // SAFETY: balances the successful `Map` above.
    unsafe { buffer.resource.Unmap(0, Some(&raw const written_range)) };
    copied
}

/// Writes to a storage buffer by staging chunks in its upload buffer and copying on the GPU.
fn write_via_upload(
    state: &Dx12State,
    buffer_handle: BufferHandle,
    device_handle: DeviceHandle,
    main_resource: &ID3D12Resource,
    offset: u64,
    data: &[u8],
) -> Result<()> {
    let data_len = data.len() as u64;
    ensure_upload_buffer(state, buffer_handle, data_len.min(UPLOAD_CHUNK_SIZE))?;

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
    // SAFETY: `upload_buf` is a live resource.
    let upload_buf_size = unsafe { upload_buf.GetDesc().Width }.clamp(1, UPLOAD_CHUNK_SIZE);
    let device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;

    let mut written = 0u64;
    while written < data_len {
        let chunk_len = (data_len - written).min(upload_buf_size);
        let src = data
            .get(usize::try_from(written)?..usize::try_from(written + chunk_len)?)
            .context("upload write range out of bounds")?;
        stage_chunk(&upload_buf, src)?;
        copy_chunk_and_wait(device, main_resource, offset + written, &upload_buf, chunk_len)?;
        written += chunk_len;
    }
    Ok(())
}

/// Copies `src` to the start of `upload_buf` through `Map`/`Unmap`.
fn stage_chunk(upload_buf: &ID3D12Resource, src: &[u8]) -> Result<()> {
    let no_read = D3D12_RANGE { Begin: 0, End: 0 };
    let write_range = D3D12_RANGE {
        Begin: 0,
        End: src.len(),
    };
    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: subresource 0 of a buffer; `no_read` and `mapped` outlive the call.
    unsafe { upload_buf.Map(0, Some(&raw const no_read), Some(&raw mut mapped)) }
        .context("Failed to map upload buffer")?;
    // SAFETY: `Map` succeeded; `src.len() <= upload_buf_size` (chunk clamp in `write_via_upload`),
    // so the mapping covers the range; the host slice does not overlap the mapping.
    let copied = unsafe { copy_to_mapped(mapped.cast::<u8>(), 0, src) };
    // SAFETY: balances the successful `Map` above.
    unsafe { upload_buf.Unmap(0, Some(&raw const write_range)) };
    copied
}

/// Records `upload_buf[0..len] -> dst[dst_offset..]`, submits it, and waits for completion.
fn copy_chunk_and_wait(
    device: &LogicalDevice,
    dst: &ID3D12Resource,
    dst_offset: u64,
    upload_buf: &ID3D12Resource,
    len: u64,
) -> Result<()> {
    // SAFETY: `device.device` is a live ID3D12Device.
    let alloc: ID3D12CommandAllocator = unsafe {
        device
            .device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
    }
    .context("Failed to create command allocator")?;
    // SAFETY: `alloc` is a live DIRECT allocator.
    let cmd: ID3D12GraphicsCommandList = unsafe {
        device
            .device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
    }
    .context("Failed to create command list")?;
    let cmd7: ID3D12GraphicsCommandList7 = cmd.cast().context("ID3D12GraphicsCommandList7")?;

    let mut b_pre = [barriers::buffer_barrier_full(
        dst,
        D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_ACCESS_COMMON,
        D3D12_BARRIER_ACCESS_COPY_DEST,
    )];
    // SAFETY: `cmd`/`cmd7` are open lists; barrier structs reference `dst`, alive for the call.
    unsafe {
        barriers::barrier_buffers(&cmd7, &b_pre);
        barriers::drop_buffer_barriers(&mut b_pre);
        cmd.CopyBufferRegion(dst, dst_offset, upload_buf, 0, len);
    }
    let mut b_post = [barriers::buffer_barrier_full(
        dst,
        D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_ACCESS_COPY_DEST,
        D3D12_BARRIER_ACCESS_COMMON,
    )];
    // SAFETY: as above.
    unsafe {
        barriers::barrier_buffers(&cmd7, &b_post);
        barriers::drop_buffer_barriers(&mut b_post);
    }
    // SAFETY: `cmd` is open and recorded.
    unsafe { cmd.Close() }.context("Failed to close command list")?;

    let lists: [Option<ID3D12CommandList>; 1] = [Some(cmd.cast()?)];
    let fence_value = super::utils::execute_command_lists_and_signal_device(device, &lists)?;
    super::utils::wait_for_fence(&device.fence, fence_value)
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
            return Some(if b.is_storage() {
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
            traits: BufferTraits::empty() | BufferTraits::WITHDRAW_STAGING,
            upload_buffer: None,
            element_stride: None,
            coherent_readback: None,
            coherent_readback_mapped: Some(mapped_addr),
            cpu_writable_upload_mapped: None,
            flags: BufferFlags::empty(),
            parent_for_view: None,
            view_byte_offset: None,
            tile_byte_size: 0,
            reserved_tiles: Vec::new(),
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
            traits: BufferTraits::empty() | BufferTraits::WITHDRAW_STAGING,
            upload_buffer: None,
            element_stride: None,
            coherent_readback: None,
            coherent_readback_mapped: Some(mapped_addr),
            cpu_writable_upload_mapped: None,
            flags: BufferFlags::empty(),
            parent_for_view: None,
            view_byte_offset: None,
            tile_byte_size: 0,
            reserved_tiles: Vec::new(),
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
    if !buffer.is_withdraw_staging() {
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
    if !buffer.is_withdraw_staging() {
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
