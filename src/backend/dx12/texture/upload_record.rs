use super::super::compute::claim_pending_texture_inits_for_device;
use super::{
    Context, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Dx12State,
    ID3D12CommandList, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, Interface, Result,
    RwLockExt, StagedTextureUpload, TextureHandle, TextureState, TextureUploadRegion,
    TextureUploadSource, access_for_layout, barriers, execute_command_lists_and_signal_device,
    post_copy_texture_state, stage_texture_upload_region, wait_for_fence,
};

pub(in crate::backend::dx12) fn record_staged_texture_upload(
    command_list: &ID3D12GraphicsCommandList,
    command_list7: &ID3D12GraphicsCommandList7,
    textures: &mut std::collections::HashMap<TextureHandle, TextureState>,
    upload: &StagedTextureUpload,
    on_direct_queue: bool,
) -> Result<()> {
    let texture = textures
        .get(&upload.texture_handle)
        .context("record_staged_texture_upload: invalid texture")?;
    // Current resting layout at record time: earlier commands in this
    // submit may have transitioned the texture since staging.
    let layout_before = texture.last_layout.get();
    let layout_before_barrier =
        super::super::texture_layout_for_command_list(layout_before, on_direct_queue);
    let is_storage = texture.is_storage;
    let (post_access, after_layout) = post_copy_texture_state(is_storage, on_direct_queue);

    let mut b_to_copy = [barriers::texture_barrier_full(
        &texture.resource,
        D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_SYNC_COPY,
        access_for_layout(layout_before),
        D3D12_BARRIER_ACCESS_COPY_DEST,
        layout_before_barrier,
        D3D12_BARRIER_LAYOUT_COPY_DEST,
    )];
    unsafe { barriers::barrier_textures(command_list7, &b_to_copy) };
    unsafe { barriers::drop_texture_barriers(&mut b_to_copy) };

    let src_location = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(upload.source.resource()) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: upload.footprint.Offset,
                Footprint: upload.footprint.Footprint,
            },
        },
    };

    let dst_location = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&texture.resource) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: upload.mip_level,
        },
    };

    unsafe {
        command_list.CopyTextureRegion(
            &raw const dst_location,
            upload.dst_x,
            upload.dst_y,
            0,
            &raw const src_location,
            None,
        );
    }

    let mut b_to_shader = [barriers::texture_barrier_full(
        &texture.resource,
        D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_ACCESS_COPY_DEST,
        post_access,
        D3D12_BARRIER_LAYOUT_COPY_DEST,
        after_layout,
    )];
    unsafe { barriers::barrier_textures(command_list7, &b_to_shader) };
    unsafe { barriers::drop_texture_barriers(&mut b_to_shader) };

    if let Some(tex) = textures.get_mut(&upload.texture_handle) {
        tex.last_layout.set(after_layout);
    }
    Ok(())
}

pub(in crate::backend::dx12) fn write_region(
    state: &Dx12State,
    texture_handle: TextureHandle,
    region: crate::backend::TextureRegion,
    data: &[u8],
) -> Result<()> {
    let staged = {
        // One-shot pool: retain nothing past this upload.
        let mut pool = super::super::staging::TextureStagingPool::new(0);
        stage_texture_upload_region(
            &state.devices.logical,
            &state.resources.textures.read_unpoisoned().entries,
            &mut pool,
            TextureUploadRegion {
                texture_handle,
                mip_level: region.mip_level,
                x: region.x,
                y: region.y,
                width: region.width,
                height: region.height,
                data,
            },
        )?
    };
    execute_staged_uploads_sync(state, vec![staged])?;
    tracing::debug!(
        "Wrote {}x{} texture region at ({},{}) mip {} (sync upload)",
        region.width,
        region.height,
        region.x,
        region.y,
        region.mip_level,
    );
    Ok(())
}

fn group_copies_by_texture(
    copies: &[StagedTextureUpload],
) -> (
    Vec<TextureHandle>,
    std::collections::HashMap<TextureHandle, Vec<usize>>,
) {
    let mut texture_order: Vec<TextureHandle> = Vec::new();
    let mut groups: std::collections::HashMap<TextureHandle, Vec<usize>> =
        std::collections::HashMap::new();
    for (i, copy) in copies.iter().enumerate() {
        groups
            .entry(copy.texture_handle)
            .or_insert_with(|| {
                texture_order.push(copy.texture_handle);
                Vec::new()
            })
            .push(i);
    }
    (texture_order, groups)
}

fn record_texture_group(
    state: &Dx12State,
    command_list: &ID3D12GraphicsCommandList,
    command_list7: &ID3D12GraphicsCommandList7,
    copies: &[StagedTextureUpload],
    tex_handle: TextureHandle,
    indices: &[usize],
) -> Result<()> {
    if indices.is_empty() {
        anyhow::bail!("flush_pending_copies: empty texture group");
    }
    // Current resting layout at record time, and the post-copy state for
    // this texture kind: storage textures rest in UAV, not SRV.
    let (resource, layout_before, is_storage) = {
        let textures_read = state.resources.textures.read_unpoisoned();
        let texture = textures_read
            .entries
            .get(&tex_handle)
            .context("flush_pending_copies: texture disappeared")?;
        let result = (
            texture.resource.clone(),
            texture.last_layout.get(),
            texture.is_storage,
        );
        drop(textures_read);
        result
    };
    let (post_access, after_layout) = post_copy_texture_state(is_storage, true);
    let layout_before_barrier = super::super::texture_layout_for_command_list(layout_before, true);

    let mut b_to_copy = [barriers::texture_barrier_full(
        &resource,
        D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_SYNC_COPY,
        access_for_layout(layout_before),
        D3D12_BARRIER_ACCESS_COPY_DEST,
        layout_before_barrier,
        D3D12_BARRIER_LAYOUT_COPY_DEST,
    )];
    unsafe { barriers::barrier_textures(command_list7, &b_to_copy) };
    unsafe { barriers::drop_texture_barriers(&mut b_to_copy) };

    for &idx in indices {
        let copy = copies
            .get(idx)
            .context("flush_pending_copies: copy index out of range")?;

        let src_location = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(copy.source.resource()) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: copy.footprint.Offset,
                    Footprint: copy.footprint.Footprint,
                },
            },
        };

        let dst_location = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: copy.mip_level,
            },
        };

        unsafe {
            command_list.CopyTextureRegion(
                &raw const dst_location,
                copy.dst_x,
                copy.dst_y,
                0,
                &raw const src_location,
                None,
            );
        }
    }

    let mut b_to_shader = [barriers::texture_barrier_full(
        &resource,
        D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_ACCESS_COPY_DEST,
        post_access,
        D3D12_BARRIER_LAYOUT_COPY_DEST,
        after_layout,
    )];
    unsafe { barriers::barrier_textures(command_list7, &b_to_shader) };
    unsafe { barriers::drop_texture_barriers(&mut b_to_shader) };

    {
        let mut textures_write = state.resources.textures.write_unpoisoned();
        if let Some(tex) = textures_write.entries.get_mut(&tex_handle) {
            tex.last_layout.set(after_layout);
        }
    }

    Ok(())
}

pub(in crate::backend::dx12) fn execute_staged_uploads_sync(
    state: &Dx12State,
    uploads: Vec<StagedTextureUpload>,
) -> Result<()> {
    let copies = uploads;
    let Some(first_copy) = copies.first() else {
        return Ok(());
    };
    let count = copies.len();

    let device_handle = {
        let textures_read = state.resources.textures.read_unpoisoned();
        textures_read
            .entries
            .get(&first_copy.texture_handle)
            .context("flush_pending_copies: invalid texture handle")?
            .device_handle
    };

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("flush_pending_copies: invalid device handle")?;

    unsafe { logical_device.command_allocator.Reset() }
        .context("flush_pending_copies: failed to reset command allocator")?;

    let command_list: ID3D12GraphicsCommandList = unsafe {
        logical_device.device.CreateCommandList(
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &logical_device.command_allocator,
            None,
        )
    }
    .context("flush_pending_copies: failed to create command list")?;
    let command_list7: ID3D12GraphicsCommandList7 =
        command_list.cast().context("ID3D12GraphicsCommandList7")?;

    // This synchronous path bypasses the submit prologue, so claim
    // pending initial DISCARD transitions here, before recording any
    // copy: a freshly placed texture is still UNDEFINED, and the
    // copy barrier below would otherwise transition out of UNDEFINED
    // with a non-NO_ACCESS access (invalid enhanced barrier; the
    // mipmap write_region path hit exactly this).
    claim_pending_texture_inits_for_device(
        logical_device,
        &state.resources.textures,
        &command_list7,
        true,
    );

    let (texture_order, groups) = group_copies_by_texture(&copies);
    for tex_handle in texture_order {
        let indices = groups
            .get(&tex_handle)
            .context("flush_pending_copies: texture group missing")?;
        record_texture_group(
            state,
            &command_list,
            &command_list7,
            &copies,
            tex_handle,
            indices,
        )?;
    }

    unsafe { command_list.Close() }
        .context("flush_pending_copies: failed to close command list")?;

    let cmd_list: ID3D12CommandList = command_list.cast().context("Failed to cast command list")?;
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let fence_value = execute_command_lists_and_signal_device(logical_device, &[Some(cmd_list)])?;
    wait_for_fence(&logical_device.fence, fence_value)?;

    for copy in copies {
        if let TextureUploadSource::Pooled(entry) = copy.source {
            unsafe { entry.destroy() };
        }
    }

    tracing::debug!("Flushed {} pending texture copies in one submission", count);
    Ok(())
}
