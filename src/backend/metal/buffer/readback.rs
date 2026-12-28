use super::super::super::{BufferHandle, DeviceHandle};
use super::super::mtl;
use super::super::types::{BufferState, MetalState};
use crate::backend::BufferKind;
use crate::types::BufferFlags;
use anyhow::{Context, Result};
use mtl::{MTLBuffer as _, MTLDevice as _};

/// Shared staging buffer for withdraw staging; no argument-buffer slot.
pub(in crate::backend::metal) fn alloc_readback_buffer(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    size: u64,
) -> Result<BufferHandle> {
    use super::super::mtl;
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

pub(in crate::backend::metal) fn query_texture_copy_footprint(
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

pub(in crate::backend::metal) fn alloc_texture_readback_staging(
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

pub(in crate::backend::metal) fn read_texture_readback_staging(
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

pub(in crate::backend::metal) fn read_readback_buffer(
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
