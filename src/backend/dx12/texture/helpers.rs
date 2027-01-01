use super::{
    Context, D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST,
    D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_COMMON,
    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
    D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_0,
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEX2D_SRV, D3D12_TEX2D_UAV, D3D12_TEXTURE_BARRIER,
    D3D12_UAV_DIMENSION_TEXTURE2D, D3D12_UNORDERED_ACCESS_VIEW_DESC,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_0, DeviceHandle, Dx12State, ID3D12CommandList,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource, Interface, Result,
    TextureFlags, TextureFormat, TextureHandle, TextureKind, TextureState, barriers,
    execute_command_lists_and_signal_device, format_to_dxgi,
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

fn submit_init_barrier(
    logical_device: &super::super::types::LogicalDevice,
    mut barrier: D3D12_TEXTURE_BARRIER,
) -> Result<()> {
    unsafe { logical_device.command_allocator.Reset() }
        .context("Failed to reset command allocator for texture init barrier")?;
    let init_cmd: ID3D12GraphicsCommandList = unsafe {
        logical_device.device.CreateCommandList(
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &logical_device.command_allocator,
            None,
        )
    }
    .context("Failed to create init barrier command list")?;
    let init_cmd7: ID3D12GraphicsCommandList7 =
        init_cmd.cast().context("ID3D12GraphicsCommandList7")?;
    unsafe {
        barriers::barrier_textures(&init_cmd7, std::slice::from_ref(&barrier));
        barriers::drop_texture_barriers(std::slice::from_mut(&mut barrier));
        init_cmd.Close()
    }
    .context("Failed to close init barrier command list")?;

    let cmd_list: ID3D12CommandList = init_cmd
        .cast()
        .context("Failed to cast init command list")?;
    let fence_value = execute_command_lists_and_signal_device(logical_device, &[Some(cmd_list)])?;
    super::super::utils::wait_for_fence_on_device(
        &logical_device.fence,
        fence_value,
        Some(logical_device),
    )
}

pub(in crate::backend::dx12) fn init_storage_texture_uav_layout(
    state: &Dx12State,
    device_handle: DeviceHandle,
    resource: &ID3D12Resource,
) -> Result<D3D12_BARRIER_LAYOUT> {
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle for storage texture initial barrier")?;
    let after_layout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    // Placed UAV textures carry compression metadata that only a
    // UNDEFINED -> UAV transition with DISCARD initializes; a plain
    // COMMON -> UAV transition leaves it garbage, which real drivers
    // (observed: AMD) can hang on while WARP tolerates it.
    submit_init_barrier(
        logical_device,
        barriers::texture_barrier_discard(resource, after_layout),
    )?;
    Ok(after_layout)
}

/// D3D12 requires a clear, discard, or copy before other use of placed memory.
fn discard_placed_render_target(
    state: &Dx12State,
    device_handle: DeviceHandle,
    resource: &ID3D12Resource,
) -> Result<()> {
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle for render target initial barrier")?;
    submit_init_barrier(
        logical_device,
        barriers::texture_barrier_discard(resource, D3D12_BARRIER_LAYOUT_COMMON),
    )
}

pub(in crate::backend::dx12) fn initialize_placed_texture(
    state: &Dx12State,
    device_handle: DeviceHandle,
    resource: &ID3D12Resource,
    flags: TextureFlags,
    is_storage: bool,
) -> Result<D3D12_BARRIER_LAYOUT> {
    if is_storage {
        // The discard transition to UAV also initializes placed metadata,
        // so a render-target storage texture needs no separate discard.
        init_storage_texture_uav_layout(state, device_handle, resource)
    } else if flags.contains(TextureFlags::RENDER_TARGET) {
        discard_placed_render_target(state, device_handle, resource)?;
        Ok(D3D12_BARRIER_LAYOUT_COMMON)
    } else {
        Ok(D3D12_BARRIER_LAYOUT_COMMON)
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
