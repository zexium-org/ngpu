use super::super::cast::saturating_u32;
use super::super::types::{BufferState, BufferTraits, Dx12State, LogicalDevice};
use super::super::{BufferHandle, DeviceHandle};
use crate::backend::BufferKind;
use crate::sync::RwLockExt;
use crate::types::BufferFlags;
use anyhow::{Context, Result};
use windows::Win32::Graphics::{
    Direct3D12::{
        D3D12_BUFFER_SRV, D3D12_BUFFER_SRV_FLAG_NONE, D3D12_BUFFER_UAV, D3D12_BUFFER_UAV_FLAG_NONE,
        D3D12_CONSTANT_BUFFER_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE,
        D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_MEMORY_POOL_UNKNOWN, D3D12_RANGE,
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAGS,
        D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATES, D3D12_SHADER_RESOURCE_VIEW_DESC,
        D3D12_SHADER_RESOURCE_VIEW_DESC_0, D3D12_SRV_DIMENSION_BUFFER,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_UAV_DIMENSION_BUFFER,
        D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC_0, ID3D12Resource,
    },
    Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC},
};

/// CBV `SizeInBytes` must be a multiple of 256
/// ([`D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT`]); the resource must be that wide.
#[inline]
fn uniform_buffer_allocation_width(logical_size: u64, requested_width: u64) -> u64 {
    debug_assert!(logical_size <= requested_width);
    let cbv_range = (logical_size + 255) & !255;
    requested_width.max(cbv_range)
}

pub(in crate::backend::dx12) fn create(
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
    logical_device.drain_slot_reclamations(&state.contexts.fences);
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
        let (uav, srv) = create_storage_views(
            logical_device,
            handle,
            &resource,
            logical_size,
            element_stride,
        )?;
        (Some(uav), Some(srv))
    } else if is_uniform {
        let cbv = create_uniform_view(
            logical_device,
            handle,
            &resource,
            logical_size,
            allocation_size,
        )?;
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
                BufferTraits::UPLOAD_HEAP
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

/// `Ok(None)` when D3D12 returns no resource.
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

/// Signals oversubscription when the heap allocation fails.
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
    let created = create_committed_buffer(
        device,
        heap_type,
        resource_flags,
        allocation_size,
        initial_state,
    );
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

/// Never explicitly unmapped: D3D12 releases the mapping with the resource, and
/// the address stays valid while it lives (caller stores both together).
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
    unsafe { resource.Map(0, Some(&raw const no_read), Some(&raw mut mapped)) }
        .with_context(|| format!("Failed to map {label}"))?;
    let address = mapped.cast::<u8>();
    anyhow::ensure!(!address.is_null(), "Map returned null for {label}");
    Ok((resource, address as usize))
}

fn cbv_srv_uav_cpu_handle(device: &LogicalDevice, offset: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    let mut handle = unsafe { device.cbv_srv_uav_heap.GetCPUDescriptorHandleForHeapStart() };
    handle.ptr += (offset * device.cbv_srv_uav_descriptor_size) as usize;
    handle
}

fn create_storage_views(
    device: &LogicalDevice,
    handle: BufferHandle,
    resource: &ID3D12Resource,
    logical_size: u64,
    element_stride: Option<u32>,
) -> Result<(u32, u32)> {
    let stride = element_stride.unwrap_or(4);
    debug_assert!(
        stride > 0 && u32::try_from(logical_size).is_ok_and(|size| size.is_multiple_of(stride)),
        "buffer logical size {logical_size} not evenly divisible by element stride {stride} — \
         likely a stride mismatch (set BufferProxy::element_stride or \
         update element_stride_for_buffer)"
    );
    let num_elements = saturating_u32(logical_size) / stride;

    let uav_offset = device.resource_registry.register_buffer_uav(handle)?;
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
    unsafe {
        device.device.CreateUnorderedAccessView(
            resource,
            None,
            Some(&raw const uav_desc),
            cbv_srv_uav_cpu_handle(device, uav_offset),
        );
    }

    let srv_offset = match device.resource_registry.register_buffer_srv(handle) {
        Ok(offset) => offset,
        Err(error) => {
            // Never submitted: free the UAV slot immediately.
            for slot in device.resource_registry.extract_buffer_slots(handle) {
                device.resource_registry.free_cbv_srv_uav_slot(slot);
            }
            return Err(error);
        }
    };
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
    Ok((uav_offset, srv_offset))
}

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
    let cbv_offset = device.resource_registry.register_buffer_cbv(handle)?;
    let cbv_desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        BufferLocation: unsafe { resource.GetGPUVirtualAddress() },
        SizeInBytes: saturating_u32(aligned_size),
    };
    unsafe {
        device.device.CreateConstantBufferView(
            Some(&raw const cbv_desc),
            cbv_srv_uav_cpu_handle(device, cbv_offset),
        );
    }
    tracing::debug!(
        "Created CBV for buffer {} at heap offset {}",
        handle,
        cbv_offset
    );
    Ok(cbv_offset)
}
