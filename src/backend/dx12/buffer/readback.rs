use super::super::types::{BufferState, BufferTraits, Dx12State};
use super::super::{BufferHandle, DeviceHandle};
use crate::sync::RwLockExt;
use crate::types::BufferFlags;
use anyhow::{Context, Result};

pub(in crate::backend::dx12) fn alloc_readback_buffer(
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

pub(in crate::backend::dx12) fn alloc_texture_readback_staging(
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

pub(in crate::backend::dx12) fn read_texture_readback_staging(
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

pub(in crate::backend::dx12) fn read_readback_buffer(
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
