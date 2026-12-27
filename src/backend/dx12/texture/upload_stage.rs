use super::{
    BufferToTextureCopy, Context, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE, D3D12_SUBRESOURCE_FOOTPRINT,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_SAMPLE_DESC, DeviceHandle, Result, StagedTextureUpload,
    TextureHandle, TextureUploadRegion, TextureUploadSource, format_to_dxgi, level_extent,
};

pub(in crate::backend::dx12) fn stage_texture_upload_full(
    devices: &std::collections::HashMap<DeviceHandle, super::super::types::SharedLogicalDevice>,
    textures: &std::collections::HashMap<TextureHandle, super::super::types::TextureState>,
    pool: &mut super::super::staging::TextureStagingPool,
    texture_handle: TextureHandle,
    data: &[u8],
    width: u32,
    height: u32,
) -> Result<StagedTextureUpload> {
    let texture = textures
        .get(&texture_handle)
        .context("Invalid texture handle")?;

    if texture.width != width || texture.height != height {
        anyhow::bail!("Texture dimensions mismatch");
    }

    let device_handle = texture.device_handle;
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let resource_desc = unsafe { texture.resource.GetDesc() };
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut num_rows: u32 = 0;
    let mut row_size: u64 = 0;
    let mut total_bytes: u64 = 0;
    unsafe {
        logical_device.device.GetCopyableFootprints(
            &raw const resource_desc,
            0,
            1,
            0,
            Some(&raw mut footprint),
            Some(&raw mut num_rows),
            Some(&raw mut row_size),
            Some(&raw mut total_bytes),
        );
    }
    let staging_size = total_bytes;

    let staging_entry = pool.acquire(logical_device, staging_size)?;

    let mapped_ptr = staging_entry.mapped_ptr();
    let texture_format = texture.format;
    let bytes_per_row = (width * texture_format.bytes_per_pixel()) as usize;
    let row_pitch_bytes = footprint.Footprint.RowPitch as usize;
    for row in 0..height {
        let src_offset = (row as usize) * bytes_per_row;
        let dst_offset =
            usize::try_from(footprint.Offset + u64::from(row) * row_pitch_bytes as u64)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr().add(src_offset),
                mapped_ptr.add(dst_offset),
                bytes_per_row,
            );
        }
    }

    let layout_before = texture.last_layout;

    Ok(StagedTextureUpload {
        source: TextureUploadSource::Pooled(staging_entry),
        footprint,
        texture_handle,
        dst_x: 0,
        dst_y: 0,
        mip_level: 0,
        layout_before,
    })
}

pub(in crate::backend::dx12) fn stage_texture_upload_region(
    devices: &std::collections::HashMap<DeviceHandle, super::super::types::SharedLogicalDevice>,
    textures: &std::collections::HashMap<TextureHandle, super::super::types::TextureState>,
    pool: &mut super::super::staging::TextureStagingPool,
    region: TextureUploadRegion<'_>,
) -> Result<StagedTextureUpload> {
    let TextureUploadRegion {
        texture_handle,
        mip_level,
        x,
        y,
        width,
        height,
        data,
    } = region;
    let texture = textures
        .get(&texture_handle)
        .context("Invalid texture handle")?;

    let (level_width, level_height) = level_extent(texture, mip_level)?;
    if x + width > level_width || y + height > level_height {
        anyhow::bail!(
            "Region out of bounds: {width}x{height} at ({x},{y}) exceeds {level_width}x{level_height} mip {mip_level}"
        );
    }

    let expected_size = (width * height * texture.format.bytes_per_pixel()) as usize;
    if data.len() != expected_size {
        anyhow::bail!(
            "Data size mismatch: expected {}, got {}",
            expected_size,
            data.len()
        );
    }

    let device_handle = texture.device_handle;
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let region_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format_to_dxgi(texture.format),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut num_rows: u32 = 0;
    let mut row_size: u64 = 0;
    let mut total_bytes: u64 = 0;
    unsafe {
        logical_device.device.GetCopyableFootprints(
            &raw const region_desc,
            0,
            1,
            0,
            Some(&raw mut footprint),
            Some(&raw mut num_rows),
            Some(&raw mut row_size),
            Some(&raw mut total_bytes),
        );
    }
    let staging_size = total_bytes;

    let staging_entry = pool.acquire(logical_device, staging_size)?;

    let texture_format = texture.format;
    let bytes_per_row = (width * texture_format.bytes_per_pixel()) as usize;
    let mapped_ptr = staging_entry.mapped_ptr();

    let row_pitch_bytes = footprint.Footprint.RowPitch as usize;
    for row in 0..height {
        let src_offset = (row as usize) * bytes_per_row;
        let dst_offset =
            usize::try_from(footprint.Offset + u64::from(row) * row_pitch_bytes as u64)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr().add(src_offset),
                mapped_ptr.add(dst_offset),
                bytes_per_row,
            );
        }
    }

    let layout_before = texture.last_layout;

    Ok(StagedTextureUpload {
        source: TextureUploadSource::Pooled(staging_entry),
        footprint,
        texture_handle,
        dst_x: x,
        dst_y: y,
        mip_level,
        layout_before,
    })
}

/// `src_row_pitch == 0`: tightly packed, repacked into pooled staging.
/// Otherwise the source is already footprint-pitched and used directly.
pub(in crate::backend::dx12) fn stage_copy_buffer_to_texture_upload(
    devices: &std::collections::HashMap<DeviceHandle, super::super::types::SharedLogicalDevice>,
    textures: &std::collections::HashMap<TextureHandle, super::super::types::TextureState>,
    buffers: &std::collections::HashMap<
        super::super::super::BufferHandle,
        super::super::types::BufferState,
    >,
    pool: &mut super::super::staging::TextureStagingPool,
    copy: BufferToTextureCopy,
) -> Result<StagedTextureUpload> {
    let BufferToTextureCopy {
        src,
        src_offset,
        src_row_pitch,
        dst: texture_handle,
        region,
    } = copy;
    let crate::backend::TextureRegion {
        mip_level,
        x,
        y,
        width,
        height,
    } = region;
    let texture = textures
        .get(&texture_handle)
        .context("Invalid texture handle")?;
    let (level_width, level_height) = level_extent(texture, mip_level)?;
    if x + width > level_width || y + height > level_height {
        anyhow::bail!(
            "CopyBufferToTexture: {width}x{height} at ({x},{y}) exceeds {level_width}x{level_height} mip {mip_level}"
        );
    }

    if src_row_pitch > 0 {
        let buffer_state = buffers
            .get(&src)
            .context("CopyBufferToTexture: invalid source buffer")?;
        let upload_resource = buffer_state
            .upload_buffer
            .as_ref()
            .context("CopyBufferToTexture: source buffer has no upload heap (not CPU_WRITABLE?)")?
            .clone();
        let layout_before = texture.last_layout;
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: src_offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: format_to_dxgi(texture.format),
                Width: width,
                Height: height,
                Depth: 1,
                RowPitch: src_row_pitch,
            },
        };
        return Ok(StagedTextureUpload {
            source: TextureUploadSource::Direct(upload_resource),
            footprint,
            texture_handle,
            dst_x: x,
            dst_y: y,
            mip_level,
            layout_before,
        });
    }

    let bpp = texture.format.bytes_per_pixel();
    let flat_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|h| h.checked_mul(bpp as usize))
        .context("CopyBufferToTexture: flat byte size overflow")?;
    let data = super::super::buffer::cpu_writable_flat_slice(buffers, src, src_offset, flat_len)?;
    if mip_level == 0 && x == 0 && y == 0 && width == texture.width && height == texture.height {
        stage_texture_upload_full(devices, textures, pool, texture_handle, data, width, height)
    } else {
        stage_texture_upload_region(
            devices,
            textures,
            pool,
            TextureUploadRegion {
                texture_handle,
                mip_level,
                x,
                y,
                width,
                height,
                data,
            },
        )
    }
}
