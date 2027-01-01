use super::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST,
    D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_COMMON,
    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_SHADER_RESOURCE_VIEW_DESC_0, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEX2D_SRV,
    D3D12_TEX2D_UAV, D3D12_UAV_DIMENSION_TEXTURE2D, D3D12_UNORDERED_ACCESS_VIEW_DESC,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_0, ID3D12Resource, Result, TextureFlags, TextureFormat,
    TextureHandle, TextureKind, TextureState, format_to_dxgi,
};

/// # Errors
/// `mip_level` is not below `texture.mip_levels`.
pub(in crate::backend::dx12) fn level_extent(
    texture: &TextureState,
    mip_level: u32,
) -> Result<(u32, u32)> {
    anyhow::ensure!(
        mip_level < texture.mip_levels,
        "mip_level {mip_level} out of range for {} mip levels",
        texture.mip_levels
    );
    Ok((
        (texture.width >> mip_level).max(1),
        (texture.height >> mip_level).max(1),
    ))
}

pub(in crate::backend::dx12) fn access_for_layout(
    layout: D3D12_BARRIER_LAYOUT,
) -> D3D12_BARRIER_ACCESS {
    if layout == D3D12_BARRIER_LAYOUT_COMMON {
        D3D12_BARRIER_ACCESS_COMMON
    } else if layout == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE
        || layout == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
        || layout == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE
    {
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE
    } else if layout == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS
        || layout == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
        || layout == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS
    {
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
    } else if layout == D3D12_BARRIER_LAYOUT_COPY_DEST {
        D3D12_BARRIER_ACCESS_COPY_DEST
    } else if layout == D3D12_BARRIER_LAYOUT_COPY_SOURCE {
        D3D12_BARRIER_ACCESS_COPY_SOURCE
    } else {
        D3D12_BARRIER_ACCESS_COMMON
    }
}

pub(in crate::backend::dx12) const fn post_copy_texture_state(
    is_storage: bool,
    on_direct_queue: bool,
) -> (D3D12_BARRIER_ACCESS, D3D12_BARRIER_LAYOUT) {
    if is_storage {
        (
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            super::super::storage_uav_layout(on_direct_queue),
        )
    } else {
        (
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            super::super::shader_resource_layout(on_direct_queue),
        )
    }
}

/// Initial DISCARD target for a freshly placed texture, or `None`
/// when no initialization transition is needed (sampled-only).
/// Storage: UNDEFINED -> UAV with DISCARD initializes placed
/// compression metadata; a plain COMMON -> UAV transition leaves it
/// garbage, which real drivers (observed: AMD) can hang on while
/// WARP tolerates it. Render target: D3D12 requires a clear,
/// discard, or copy before other use of placed memory. The discard
/// itself is recorded by the next submission's prologue
/// (`claim_pending_texture_inits`), not at creation.
pub(in crate::backend::dx12) const fn pending_init_layout(
    flags: TextureFlags,
    is_storage: bool,
) -> Option<D3D12_BARRIER_LAYOUT> {
    if is_storage {
        // The discard transition to UAV also initializes placed
        // metadata, so a render-target storage texture needs no
        // separate discard.
        Some(D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS)
    } else if flags.contains(TextureFlags::RENDER_TARGET) {
        Some(D3D12_BARRIER_LAYOUT_COMMON)
    } else {
        None
    }
}

pub(in crate::backend::dx12) fn cbv_srv_uav_cpu_handle(
    logical_device: &super::super::types::LogicalDevice,
    offset: u32,
) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    let mut cpu_handle = unsafe {
        logical_device
            .cbv_srv_uav_heap
            .GetCPUDescriptorHandleForHeapStart()
    };
    cpu_handle.ptr += (offset * logical_device.cbv_srv_uav_descriptor_size) as usize;
    cpu_handle
}

/// Returns `(sampled, storage)`; `storage[mip]` addresses level `mip`.
/// On error every slot registered for `handle` is freed: the texture was
/// never submitted, so no deferred reclamation is needed.
pub(in crate::backend::dx12) fn create_texture_views(
    logical_device: &super::super::types::LogicalDevice,
    handle: TextureHandle,
    resource: &ID3D12Resource,
    (format, mip_levels): (TextureFormat, u32),
    access: TextureKind,
) -> Result<(Option<u32>, Vec<u32>)> {
    let has_storage = matches!(
        access,
        TextureKind::Direct | TextureKind::DirectInterpolated
    );
    let has_sampled = matches!(
        access,
        TextureKind::Interpolated | TextureKind::DirectInterpolated
    );
    let dxgi_format = format_to_dxgi(format);
    let registry = &logical_device.resource_registry;

    let mut storage = Vec::new();
    if has_storage {
        for mip_slice in 0..mip_levels {
            let offset = match registry.register_texture_storage(handle) {
                Ok(offset) => offset,
                Err(error) => {
                    for slot in registry.extract_texture_slots(handle) {
                        registry.free_cbv_srv_uav_slot(slot);
                    }
                    return Err(error);
                }
            };
            let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: dxgi_format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV {
                        MipSlice: mip_slice,
                        PlaneSlice: 0,
                    },
                },
            };
            unsafe {
                logical_device.device.CreateUnorderedAccessView(
                    Some(resource),
                    None,
                    Some(&raw const uav_desc),
                    cbv_srv_uav_cpu_handle(logical_device, offset),
                );
            }
            storage.push(offset);
        }
    }

    let sampled = if has_sampled {
        let offset = match registry.register_texture_sampled(handle) {
            Ok(offset) => offset,
            Err(error) => {
                for slot in registry.extract_texture_slots(handle) {
                    registry.free_cbv_srv_uav_slot(slot);
                }
                return Err(error);
            }
        };
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: dxgi_format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: mip_levels,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        unsafe {
            logical_device.device.CreateShaderResourceView(
                resource,
                Some(&raw const srv_desc),
                cbv_srv_uav_cpu_handle(logical_device, offset),
            );
        }
        Some(offset)
    } else {
        None
    };
    Ok((sampled, storage))
}
