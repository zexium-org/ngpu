use super::{
    Context, D3D12_BARRIER_LAYOUT_COMMON, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
    D3D12_RESOURCE_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_0,
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEX2D_SRV, DXGI_FORMAT_NV12, DXGI_FORMAT_P010,
    DeviceHandle, Dx12State, ID3D12Fence, ID3D12Resource, Result, RwLockExt, TextureFormat,
    TextureHandle, TextureLayoutState, TextureState, cbv_srv_uav_cpu_handle, format_to_dxgi,
    wait_for_fence,
};

/// Plane SRVs are only valid for the resource's real format: NV12/P010
/// resources take R8/Rg8 resp. R16/Rg16 plane views, anything else must
/// match the single plane exactly. A mismatch is a debug-layer error
/// and undefined sampling, so reject it before creating views.
fn validate_external_planes(
    desc: &crate::types::ExternalTextureDesc<'_>,
    resource_desc: &D3D12_RESOURCE_DESC,
) -> Result<()> {
    let first = desc.planes.first().context("external planes are empty")?;
    let plane_formats = desc
        .planes
        .iter()
        .map(|plane| plane.format)
        .collect::<Vec<_>>();
    let expected = match plane_formats.as_slice() {
        [TextureFormat::R8Unorm, TextureFormat::Rg8Unorm] => DXGI_FORMAT_NV12,
        [TextureFormat::R16Unorm, TextureFormat::Rg16Unorm] => DXGI_FORMAT_P010,
        [single] => format_to_dxgi(*single),
        other => anyhow::bail!("unsupported external plane formats for DX12: {other:?}"),
    };
    anyhow::ensure!(
        resource_desc.Format == expected,
        "shared resource format {:?} does not match descriptor planes {plane_formats:?}",
        resource_desc.Format
    );
    anyhow::ensure!(
        resource_desc.Width == u64::from(first.width) && resource_desc.Height == first.height,
        "shared resource is {}x{}, descriptor says {}x{}",
        resource_desc.Width,
        resource_desc.Height,
        first.width,
        first.height
    );
    Ok(())
}

fn wait_external_fence(
    logical_device: &super::super::types::LogicalDevice,
    fence: &crate::types::ExternalFence,
) -> Result<()> {
    use crate::types::ExternalFenceHandle;
    let ExternalFenceHandle::Win32Shared(fence_handle) = &fence.handle else {
        anyhow::bail!("DX12 imports Win32 shared fences only");
    };
    let fence_raw = windows::Win32::Foundation::HANDLE(fence_handle.get() as *mut std::ffi::c_void);
    let mut shared_fence: Option<ID3D12Fence> = None;
    unsafe {
        logical_device
            .device
            .OpenSharedHandle(fence_raw, &raw mut shared_fence)
    }
    .context("OpenSharedHandle failed for the external fence")?;
    let shared_fence = shared_fence.context("OpenSharedHandle returned no external fence")?;
    wait_for_fence(&shared_fence, fence.value)
}

/// `OpenSharedHandle` takes its own COM reference (caller keeps the `HANDLE`);
/// each plane holds a clone. No release barrier: the producer's shared fence is
/// waited on before first GPU use.
pub(in crate::backend::dx12) fn import_external(
    state: &Dx12State,
    device_handle: DeviceHandle,
    desc: &crate::types::ExternalTextureDesc<'_>,
) -> Result<Vec<TextureHandle>> {
    use crate::types::ExternalHandle;
    let ExternalHandle::Win32Shared(shared) = desc.handle else {
        anyhow::bail!("DX12 imports Win32 shared handles only");
    };
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    logical_device.drain_slot_reclamations(&state.contexts.fences);
    let raw = windows::Win32::Foundation::HANDLE(shared.get() as *mut std::ffi::c_void);
    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        logical_device
            .device
            .OpenSharedHandle(raw, &raw mut resource)
    }
    .context("OpenSharedHandle failed for the external texture")?;
    let resource = resource.context("OpenSharedHandle returned no external texture")?;
    let resource_desc = unsafe { resource.GetDesc() };
    validate_external_planes(desc, &resource_desc)?;
    if let Some(fence) = desc.acquire {
        wait_external_fence(logical_device, fence)?;
    }

    // All planes name the same resource: one shared layout cell, so a
    // transition recorded through one plane is the next plane's
    // `LayoutBefore`.
    let last_layout = TextureLayoutState::new(D3D12_BARRIER_LAYOUT_COMMON);
    let mut handles = Vec::with_capacity(desc.planes.len());
    for (plane_slice, plane) in (0u32..).zip(desc.planes) {
        let handle = state.resources.textures.write_unpoisoned().alloc_handle();
        let logical_device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Invalid device handle")?;
        let offset = match logical_device
            .resource_registry
            .register_texture_sampled(handle)
        {
            Ok(offset) => offset,
            Err(error) => {
                for created in handles {
                    super::lifecycle::destroy(state, created);
                }
                return Err(error);
            }
        };
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format_to_dxgi(plane.format),
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    PlaneSlice: if desc.planes.len() > 1 {
                        plane_slice
                    } else {
                        0
                    },
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        unsafe {
            logical_device.device.CreateShaderResourceView(
                &resource,
                Some(&raw const srv_desc),
                cbv_srv_uav_cpu_handle(logical_device, offset),
            );
        }
        state.resources.textures.write_unpoisoned().entries.insert(
            handle,
            TextureState {
                device_handle,
                width: plane.width,
                height: plane.height,
                format: plane.format,
                resource: resource.clone(),
                mip_levels: 1,
                sampled_offset: Some(offset),
                storage_offsets: Vec::new(),
                last_layout: last_layout.clone(),
                is_storage: false,
                transient_placed: false,
                heap_slot: None,
            },
        );
        handles.push(handle);
    }
    Ok(handles)
}
