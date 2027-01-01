use super::{
    BufferHandle, Context, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_LAYOUT_COPY_SOURCE,
    D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_SUBRESOURCE_FOOTPRINT,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_SAMPLE_DESC, DeviceHandle, Dx12State,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, Result, TextureFormat, TextureHandle,
    TextureState, access_for_layout, barriers, format_to_dxgi, level_extent,
    post_copy_texture_state,
};

pub(in crate::backend::dx12) fn query_texture_copy_footprint(
    state: &Dx12State,
    device_handle: DeviceHandle,
    width: u32,
    height: u32,
    format: TextureFormat,
) -> Result<crate::backend::TextureCopyFootprint> {
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let dxgi_format = format_to_dxgi(format);
    let res_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: dxgi_format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut num_rows: u32 = 0;
    let mut row_size: u64 = 0;
    let mut total_bytes: u64 = 0;
    unsafe {
        logical_device.device.GetCopyableFootprints(
            &raw const res_desc,
            0,
            1,
            0,
            Some(&raw mut footprint),
            Some(&raw mut num_rows),
            Some(&raw mut row_size),
            Some(&raw mut total_bytes),
        );
    }
    let logical_bytes = u64::from(width) * u64::from(height) * u64::from(format.bytes_per_pixel());
    let row_pitch = footprint.Footprint.RowPitch;
    let footprint_offset = footprint.Offset;
    let min_from_pitch =
        footprint_offset.saturating_add(u64::from(row_pitch).saturating_mul(u64::from(height)));
    Ok(crate::backend::TextureCopyFootprint {
        width,
        height,
        format,
        logical_bytes,
        staging_bytes: total_bytes.max(min_from_pitch).max(logical_bytes),
        row_pitch,
        footprint_offset,
        mip_level: 0,
    })
}

#[expect(clippy::too_many_arguments)]
pub(in crate::backend::dx12) fn record_copy_texture_to_readback(
    command_list: &ID3D12GraphicsCommandList,
    command_list7: &ID3D12GraphicsCommandList7,
    textures: &mut std::collections::HashMap<TextureHandle, TextureState>,
    buffers: &std::collections::HashMap<BufferHandle, super::super::types::BufferState>,
    src: TextureHandle,
    dst: BufferHandle,
    layout: crate::backend::TextureCopyFootprint,
    on_direct_queue: bool,
) -> Result<()> {
    let (src_resource, dst_resource, layout_before, is_storage, dxgi_format) = {
        let texture = textures
            .get(&src)
            .context("CopyTextureToReadback: src texture not found")?;
        level_extent(texture, layout.mip_level)?;
        let dst_buf = buffers
            .get(&dst)
            .context("CopyTextureToReadback: dst buffer not found")?;
        anyhow::ensure!(
            dst_buf.is_withdraw_staging(),
            "CopyTextureToReadback: dst is not readback staging"
        );
        (
            texture.resource.clone(),
            dst_buf.resource.clone(),
            texture.last_layout.get(),
            texture.is_storage,
            format_to_dxgi(layout.format),
        )
    };

    let layout_before_barrier =
        super::super::texture_layout_for_command_list(layout_before, on_direct_queue);

    let mut b_to_src = barriers::texture_barrier_full(
        &src_resource,
        D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_SYNC_COPY,
        access_for_layout(layout_before),
        D3D12_BARRIER_ACCESS_COPY_SOURCE,
        layout_before_barrier,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE,
    );
    unsafe {
        barriers::barrier_textures(command_list7, std::slice::from_ref(&b_to_src));
        barriers::drop_texture_barriers(std::slice::from_mut(&mut b_to_src));
    };

    let src_location = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&src_resource) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: layout.mip_level,
        },
    };
    let dst_location = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&dst_resource) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: layout.footprint_offset,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: dxgi_format,
                    Width: layout.width,
                    Height: layout.height,
                    Depth: 1,
                    RowPitch: layout.row_pitch,
                },
            },
        },
    };
    unsafe {
        command_list.CopyTextureRegion(
            &raw const dst_location,
            0,
            0,
            0,
            &raw const src_location,
            None,
        );
    };

    let (post_access, post_layout) = post_copy_texture_state(is_storage, on_direct_queue);
    let mut b_back = barriers::texture_barrier_full(
        &src_resource,
        D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_ACCESS_COPY_SOURCE,
        post_access,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE,
        post_layout,
    );
    unsafe {
        barriers::barrier_textures(command_list7, std::slice::from_ref(&b_back));
        barriers::drop_texture_barriers(std::slice::from_mut(&mut b_back));
    };

    if let Some(tex) = textures.get_mut(&src) {
        tex.last_layout.set(post_layout);
    }

    Ok(())
}
