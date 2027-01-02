use super::super::barriers;
use super::super::types::{BufferState, Dx12State, LogicalDevice};
use super::super::{BufferHandle, DeviceHandle};
use crate::sync::RwLockExt;
use crate::types::BufferFlags;
use anyhow::{Context, Result};
use windows::Win32::Graphics::{
    Direct3D12::{
        D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_SYNC_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD,
        D3D12_MEMORY_POOL_UNKNOWN, D3D12_RANGE, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12CommandAllocator,
        ID3D12CommandList, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
    },
    Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC},
};
use windows::core::Interface;

/// Zero-filled source size for chunked `CopyBufferRegion` clears:
/// a sixteenth of the retained budget (1 byte at budget 0, so
/// clears still complete, in 1-byte chunks), independent of
/// upload-buffer sizing. Clears loop over chunks of the created
/// buffer's actual width.
pub(in crate::backend::dx12) const fn zero_buffer_size(retained_budget: u64) -> u64 {
    let size = retained_budget / 16;
    if size == 0 { 1 } else { size }
}

/// Upload-buffer width for `needed` bytes given the existing width:
/// next power of two of the request, at least double the existing
/// width, exact when the request is too large to round up.
const fn upload_buffer_size(needed: u64, existing: u64) -> u64 {
    let rounded = match needed.checked_next_power_of_two() {
        Some(rounded) => rounded,
        None => needed,
    };
    let doubled = existing.saturating_mul(2);
    if rounded > doubled { rounded } else { doubled }
}

/// Called before recording so the upload resource is ready.
pub(in crate::backend::dx12) fn ensure_upload_buffer(
    state: &Dx12State,
    buffer_handle: BufferHandle,
    min_size: u64,
) -> Result<()> {
    let needed = min_size.max(1);
    let (device_handle, existing_width) = {
        let buffers_read = state.resources.buffers.read_unpoisoned();
        let buffer = buffers_read
            .entries
            .get(&buffer_handle)
            .context("ensure_upload_buffer: invalid handle")?;
        let existing_width = buffer
            .upload_buffer
            .as_ref()
            .map_or(0, |existing| unsafe { existing.GetDesc().Width });
        let device_handle = buffer.device_handle;
        drop(buffers_read);
        if existing_width >= needed {
            return Ok(());
        }
        (device_handle, existing_width)
    };
    let chunk_size = upload_buffer_size(needed, existing_width);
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

pub(in crate::backend::dx12) fn cpu_writable_flat_slice(
    buffers: &std::collections::HashMap<BufferHandle, super::super::types::BufferState>,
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

/// Storage buffers stage capped chunks via the upload buffer; upload-heap
/// buffers map directly.
pub(in crate::backend::dx12) fn write(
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
        return unsafe { copy_to_mapped(base as *mut u8, offset, data) };
    }

    if !buffer.is_storage() {
        return write_via_map(buffer, offset, data);
    }

    let device_handle = buffer.device_handle;
    let main_resource = buffer.resource.clone();
    drop(buffers_read);

    write_via_upload(
        state,
        buffer_handle,
        device_handle,
        &main_resource,
        offset,
        data,
    )
}

fn check_write_range(buffer: &BufferState, offset: u64, len: usize) -> Result<()> {
    let end = offset
        .checked_add(len as u64)
        .context("Write range overflows u64")?;
    anyhow::ensure!(end <= buffer.size, "Write would exceed buffer bounds");
    Ok(())
}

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

/// # Safety
/// `base` is a live mapping of at least `offset + data.len()` bytes, not overlapping `data`.
unsafe fn copy_to_mapped(base: *mut u8, offset: u64, data: &[u8]) -> Result<()> {
    let offset = usize::try_from(offset)?;
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), base.add(offset), data.len()) };
    Ok(())
}

fn write_via_map(buffer: &BufferState, offset: u64, data: &[u8]) -> Result<()> {
    let begin = usize::try_from(offset)?;
    let written_range = D3D12_RANGE {
        Begin: begin,
        End: begin + data.len(),
    };
    let read_range = D3D12_RANGE { Begin: 0, End: 0 };
    let mut mapped_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    unsafe {
        buffer
            .resource
            .Map(0, Some(&raw const read_range), Some(&raw mut mapped_ptr))
    }
    .context("Failed to map buffer")?;
    let copied = unsafe { copy_to_mapped(mapped_ptr.cast::<u8>(), offset, data) };
    unsafe { buffer.resource.Unmap(0, Some(&raw const written_range)) };
    copied
}

fn write_via_upload(
    state: &Dx12State,
    buffer_handle: BufferHandle,
    device_handle: DeviceHandle,
    main_resource: &ID3D12Resource,
    offset: u64,
    data: &[u8],
) -> Result<()> {
    let data_len = data.len() as u64;
    ensure_upload_buffer(state, buffer_handle, data_len)?;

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
    let upload_buf_size = unsafe { upload_buf.GetDesc().Width }.max(1);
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
        copy_chunk_and_wait(
            device,
            main_resource,
            offset + written,
            &upload_buf,
            chunk_len,
        )?;
        written += chunk_len;
    }
    Ok(())
}

fn stage_chunk(upload_buf: &ID3D12Resource, src: &[u8]) -> Result<()> {
    let no_read = D3D12_RANGE { Begin: 0, End: 0 };
    let write_range = D3D12_RANGE {
        Begin: 0,
        End: src.len(),
    };
    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
    unsafe { upload_buf.Map(0, Some(&raw const no_read), Some(&raw mut mapped)) }
        .context("Failed to map upload buffer")?;
    let copied = unsafe { copy_to_mapped(mapped.cast::<u8>(), 0, src) };
    unsafe { upload_buf.Unmap(0, Some(&raw const write_range)) };
    copied
}

fn copy_chunk_and_wait(
    device: &LogicalDevice,
    dst: &ID3D12Resource,
    dst_offset: u64,
    upload_buf: &ID3D12Resource,
    len: u64,
) -> Result<()> {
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

    let mut b_pre = [barriers::buffer_barrier_full(
        dst,
        D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_ACCESS_COMMON,
        D3D12_BARRIER_ACCESS_COPY_DEST,
    )];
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
    unsafe {
        barriers::barrier_buffers(&cmd7, &b_post);
        barriers::drop_buffer_barriers(&mut b_post);
    }
    unsafe { cmd.Close() }.context("Failed to close command list")?;

    let lists: [Option<ID3D12CommandList>; 1] = [Some(cmd.cast()?)];
    let fence_value = super::super::utils::execute_command_lists_and_signal_device(device, &lists)?;
    super::super::utils::wait_for_fence(&device.fence, fence_value)
}

#[cfg(test)]
mod tests {
    use super::{upload_buffer_size, zero_buffer_size};

    #[test]
    fn upload_buffer_grows_by_request_and_existing_width() {
        assert_eq!(upload_buffer_size(1, 0), 1);
        assert_eq!(upload_buffer_size(100, 0), 128);
        assert_eq!(upload_buffer_size(100, 64), 128);
        assert_eq!(upload_buffer_size(100, 96), 192);
        assert_eq!(upload_buffer_size(u64::MAX, 0), u64::MAX);
    }

    #[test]
    fn zero_buffer_scales_with_retained_budget() {
        assert_eq!(zero_buffer_size(256 << 20), 16 << 20);
        assert_eq!(zero_buffer_size(16), 1);
        assert_eq!(zero_buffer_size(0), 1);
    }
}
