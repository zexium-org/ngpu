use super::{
    Context, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_UNKNOWN,
    DXGI_SAMPLE_DESC, DeviceHandle, Dx12State, HeapKind, ID3D12Resource, Result, RwLockExt, Slot,
    TextureFlags, TextureFormat, TextureHandle, TextureKind, TextureLayoutState, TextureState,
    create_texture_views, format_to_dxgi, initialize_placed_texture,
};

/// Placed in a size-class heap block; slot returns to the pool on destroy.
/// Pushes `Signal::Oversubscribed` when allocation fails.
fn create_placed_resource(
    logical_device: &super::super::types::LogicalDevice,
    extent: crate::backend::TextureExtent,
    format: TextureFormat,
    is_storage: bool,
    flags: TextureFlags,
) -> Result<(ID3D12Resource, Slot)> {
    let (width, height) = (extent.width, extent.height);
    let mut resource_flags = if is_storage {
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    } else {
        D3D12_RESOURCE_FLAG_NONE
    };
    let kind = if flags.contains(TextureFlags::RENDER_TARGET) {
        resource_flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        HeapKind::RenderTarget
    } else {
        HeapKind::Sampled
    };

    let resource_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: u16::try_from(extent.mip_levels).context("mip_levels exceeds u16")?,
        Format: format_to_dxgi(format),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: resource_flags,
    };

    let placed =
        logical_device
            .texture_heaps
            .acquire(&logical_device.device, &resource_desc, kind)?;
    let mut resource: Option<ID3D12Resource> = None;
    let created = unsafe {
        logical_device.device.CreatePlacedResource(
            &placed.memory,
            placed.offset,
            &raw const resource_desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &raw mut resource,
        )
    };
    if let Err(error) = created {
        logical_device.texture_heaps.release(Some(placed.slot));
        crate::signal::push_sync_signal(crate::signal::Signal::Oversubscribed {
            reason: crate::signal::OversubscribedReason::TextureHeap,
            size_hint: u64::from(width) * u64::from(height) * 4,
        });
        return Err(anyhow::Error::from(error).context("Failed to create texture"));
    }
    let Some(resource) = resource else {
        logical_device.texture_heaps.release(Some(placed.slot));
        anyhow::bail!("CreatePlacedResource returned null");
    };
    Ok((resource, placed.slot))
}

/// `storage_offsets[mip]` is that level's UAV; `sampled_offset` is one SRV over
/// all levels. Layout tracking is whole-resource.
pub(in crate::backend::dx12) fn create(
    state: &Dx12State,
    device_handle: DeviceHandle,
    extent: crate::backend::TextureExtent,
    format: TextureFormat,
    access: TextureKind,
    flags: TextureFlags,
) -> Result<TextureHandle> {
    extent.validate()?;
    let (width, height) = (extent.width, extent.height);
    let is_storage = matches!(
        access,
        TextureKind::Direct | TextureKind::DirectInterpolated
    );

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    logical_device.drain_slot_reclamations(&state.contexts.fences);

    let (resource, heap_slot) =
        create_placed_resource(logical_device, extent, format, is_storage, flags)?;
    let last_layout =
        match initialize_placed_texture(state, device_handle, &resource, flags, is_storage) {
            Ok(layout) => layout,
            Err(error) => {
                drop(resource);
                logical_device.texture_heaps.release(Some(heap_slot));
                return Err(error);
            }
        };

    let handle = state.resources.textures.write_unpoisoned().alloc_handle();

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let (sampled_offset, storage_offsets) = match create_texture_views(
        logical_device,
        handle,
        &resource,
        (format, extent.mip_levels),
        access,
    ) {
        Ok(views) => views,
        Err(error) => {
            drop(resource);
            logical_device.texture_heaps.release(Some(heap_slot));
            return Err(error);
        }
    };

    state.resources.textures.write_unpoisoned().entries.insert(
        handle,
        TextureState {
            device_handle,
            width,
            height,
            format,
            resource,
            mip_levels: extent.mip_levels,
            sampled_offset,
            storage_offsets,
            last_layout: TextureLayoutState::new(last_layout),
            is_storage,
            transient_placed: false,
            heap_slot: Some(heap_slot),
        },
    );

    tracing::debug!(
        "Created texture {}x{} mips={} (handle={}, storage={})",
        width,
        height,
        extent.mip_levels,
        handle,
        is_storage
    );
    Ok(handle)
}
