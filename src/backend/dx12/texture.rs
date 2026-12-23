use super::barriers;
use super::texture_heap::HeapKind;
use super::types::{Dx12State, PendingDeletion, TextureState};
use super::utils::{execute_command_lists_and_signal_device, format_to_dxgi, wait_for_fence};
use super::{BufferHandle, DeviceHandle, TextureHandle};
use crate::backend::slot_heaps::Slot;
use crate::sync::{MutexExt, RwLockExt};
use crate::types::{TextureFlags, TextureFormat, TextureKind};
use anyhow::{Context, Result};
use windows::Win32::Graphics::{
    Direct3D12::{
        D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST,
        D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_NO_ACCESS,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_COMMON,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COPY_DEST,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_SYNC_NONE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_CPU_DESCRIPTOR_HANDLE,
        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, D3D12_SHADER_RESOURCE_VIEW_DESC,
        D3D12_SHADER_RESOURCE_VIEW_DESC_0, D3D12_SRV_DIMENSION_TEXTURE2D,
        D3D12_SUBRESOURCE_FOOTPRINT, D3D12_TEX2D_SRV, D3D12_TEX2D_UAV, D3D12_TEXTURE_BARRIER,
        D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
        D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_UAV_DIMENSION_TEXTURE2D,
        D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC_0, ID3D12CommandList,
        ID3D12Fence, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
    },
    Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_FORMAT_P010, DXGI_SAMPLE_DESC},
};
use windows::core::Interface;

pub(super) enum TextureUploadSource {
    /// Returned to the pool after execution.
    Pooled(super::staging::TextureStagingEntry),
    /// Already footprint-aligned; used directly in `CopyTextureRegion`.
    Direct(windows::Win32::Graphics::Direct3D12::ID3D12Resource),
}

impl TextureUploadSource {
    const fn resource(&self) -> &windows::Win32::Graphics::Direct3D12::ID3D12Resource {
        match self {
            Self::Pooled(entry) => &entry.resource,
            Self::Direct(res) => res,
        }
    }
}

pub(super) struct StagedTextureUpload {
    pub source: TextureUploadSource,
    pub footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub texture_handle: TextureHandle,
    pub dst_x: u32,
    pub dst_y: u32,
    pub mip_level: u32,
    pub layout_before: D3D12_BARRIER_LAYOUT,
}

#[derive(Clone, Copy)]
pub(super) struct TextureUploadRegion<'a> {
    pub texture_handle: TextureHandle,
    pub mip_level: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub data: &'a [u8],
}

/// # Errors
/// `mip_level` is not below `texture.mip_levels`.
fn level_extent(texture: &TextureState, mip_level: u32) -> Result<(u32, u32)> {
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

fn access_for_layout(layout: D3D12_BARRIER_LAYOUT) -> D3D12_BARRIER_ACCESS {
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

const fn post_copy_texture_state(
    is_storage: bool,
    on_direct_queue: bool,
) -> (D3D12_BARRIER_ACCESS, D3D12_BARRIER_LAYOUT) {
    if is_storage {
        (
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            super::storage_uav_layout(on_direct_queue),
        )
    } else {
        (
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            super::shader_resource_layout(on_direct_queue),
        )
    }
}

fn submit_init_barrier(
    logical_device: &super::types::LogicalDevice,
    barrier: D3D12_TEXTURE_BARRIER,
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
        barriers::barrier_textures(&init_cmd7, &[barrier]);
        init_cmd.Close()
    }
    .context("Failed to close init barrier command list")?;

    let cmd_list: ID3D12CommandList = init_cmd
        .cast()
        .context("Failed to cast init command list")?;
    let fence_value = execute_command_lists_and_signal_device(logical_device, &[Some(cmd_list)])?;
    super::utils::wait_for_fence(&logical_device.fence, fence_value)
}

pub(super) fn init_storage_texture_uav_layout(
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
    let barrier = barriers::texture_barrier_full(
        resource,
        D3D12_BARRIER_SYNC_NONE,
        D3D12_BARRIER_SYNC_NONE,
        D3D12_BARRIER_ACCESS_NO_ACCESS,
        D3D12_BARRIER_ACCESS_NO_ACCESS,
        D3D12_BARRIER_LAYOUT_COMMON,
        after_layout,
    );
    submit_init_barrier(logical_device, barrier)?;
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

fn initialize_placed_texture(
    state: &Dx12State,
    device_handle: DeviceHandle,
    resource: &ID3D12Resource,
    flags: TextureFlags,
    is_storage: bool,
) -> Result<D3D12_BARRIER_LAYOUT> {
    if flags.contains(TextureFlags::RENDER_TARGET) {
        discard_placed_render_target(state, device_handle, resource)?;
    }
    if is_storage {
        init_storage_texture_uav_layout(state, device_handle, resource)
    } else {
        Ok(D3D12_BARRIER_LAYOUT_COMMON)
    }
}

fn cbv_srv_uav_cpu_handle(
    logical_device: &super::types::LogicalDevice,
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
fn create_texture_views(
    logical_device: &super::types::LogicalDevice,
    handle: TextureHandle,
    resource: &ID3D12Resource,
    (format, mip_levels): (TextureFormat, u32),
    access: TextureKind,
) -> (Option<u32>, Vec<u32>) {
    let has_storage = matches!(
        access,
        TextureKind::Direct | TextureKind::DirectInterpolated
    );
    let has_sampled = matches!(
        access,
        TextureKind::Interpolated | TextureKind::DirectInterpolated
    );
    let dxgi_format = format_to_dxgi(format);

    let storage: Vec<u32> = if has_storage {
        (0..mip_levels)
            .map(|mip_slice| {
                let offset = logical_device
                    .resource_registry
                    .register_texture_storage(handle);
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
                offset
            })
            .collect()
    } else {
        Vec::new()
    };

    let sampled = has_sampled.then(|| {
        let offset = logical_device
            .resource_registry
            .register_texture_sampled(handle);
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
        offset
    });
    (sampled, storage)
}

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
    logical_device: &super::types::LogicalDevice,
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
pub(super) fn import_external(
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

    let mut handles = Vec::with_capacity(desc.planes.len());
    for (plane_slice, plane) in (0u32..).zip(desc.planes) {
        let handle = state.resources.textures.write_unpoisoned().alloc_handle();
        let logical_device = state
            .devices
            .logical
            .get(&device_handle)
            .context("Invalid device handle")?;
        let offset = logical_device
            .resource_registry
            .register_texture_sampled(handle);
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
                last_layout: D3D12_BARRIER_LAYOUT_COMMON,
                is_storage: false,
                transient_placed: false,
                heap_slot: None,
            },
        );
        handles.push(handle);
    }
    Ok(handles)
}

/// Placed in a size-class heap block; slot returns to the pool on destroy.
/// Pushes `Signal::Oversubscribed` when allocation fails.
fn create_placed_resource(
    logical_device: &super::types::LogicalDevice,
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
pub(super) fn create(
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
    let (sampled_offset, storage_offsets) = create_texture_views(
        logical_device,
        handle,
        &resource,
        (format, extent.mip_levels),
        access,
    );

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
            last_layout,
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

pub(super) fn stage_texture_upload_full(
    devices: &std::collections::HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
    textures: &std::collections::HashMap<TextureHandle, super::types::TextureState>,
    pool: &mut super::staging::TextureStagingPool,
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

pub(super) fn stage_texture_upload_region(
    devices: &std::collections::HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
    textures: &std::collections::HashMap<TextureHandle, super::types::TextureState>,
    pool: &mut super::staging::TextureStagingPool,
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

#[derive(Clone, Copy)]
pub(super) struct BufferToTextureCopy {
    pub src: super::super::BufferHandle,
    pub src_offset: u64,
    /// `0` when tightly packed.
    pub src_row_pitch: u32,
    pub dst: TextureHandle,
    pub region: crate::backend::TextureRegion,
}

/// `src_row_pitch == 0`: tightly packed, repacked into pooled staging.
/// Otherwise the source is already footprint-pitched and used directly.
pub(super) fn stage_copy_buffer_to_texture_upload(
    devices: &std::collections::HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
    textures: &std::collections::HashMap<TextureHandle, super::types::TextureState>,
    buffers: &std::collections::HashMap<super::super::BufferHandle, super::types::BufferState>,
    pool: &mut super::staging::TextureStagingPool,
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
    let data = super::buffer::cpu_writable_flat_slice(buffers, src, src_offset, flat_len)?;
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

pub(super) fn record_staged_texture_upload(
    command_list: &ID3D12GraphicsCommandList,
    command_list7: &ID3D12GraphicsCommandList7,
    textures: &mut std::collections::HashMap<TextureHandle, TextureState>,
    upload: &StagedTextureUpload,
    on_direct_queue: bool,
) -> Result<()> {
    let texture = textures
        .get(&upload.texture_handle)
        .context("record_staged_texture_upload: invalid texture")?;
    let layout_before = upload.layout_before;
    let layout_before_barrier =
        super::texture_layout_for_command_list(layout_before, on_direct_queue);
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
        tex.last_layout = after_layout;
    }
    Ok(())
}

pub(super) fn write_region(
    state: &Dx12State,
    texture_handle: TextureHandle,
    region: crate::backend::TextureRegion,
    data: &[u8],
) -> Result<()> {
    let staged = {
        let mut pool = super::staging::TextureStagingPool::new();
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
    let after_layout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    let layout_before = indices
        .first()
        .and_then(|&first| copies.get(first))
        .context("flush_pending_copies: empty texture group")?
        .layout_before;
    let layout_before_barrier = super::texture_layout_for_command_list(layout_before, true);
    let resource = {
        let textures_read = state.resources.textures.read_unpoisoned();
        textures_read
            .entries
            .get(&tex_handle)
            .context("flush_pending_copies: texture disappeared")?
            .resource
            .clone()
    };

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
                SubresourceIndex: 0,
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
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_COPY_DEST,
        after_layout,
    )];
    unsafe { barriers::barrier_textures(command_list7, &b_to_shader) };
    unsafe { barriers::drop_texture_barriers(&mut b_to_shader) };

    {
        let mut textures_write = state.resources.textures.write_unpoisoned();
        if let Some(tex) = textures_write.entries.get_mut(&tex_handle) {
            tex.last_layout = after_layout;
        }
    }

    Ok(())
}

pub(super) fn execute_staged_uploads_sync(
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

pub(super) fn query_texture_copy_footprint(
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
pub(super) fn record_copy_texture_to_readback(
    command_list: &ID3D12GraphicsCommandList,
    command_list7: &ID3D12GraphicsCommandList7,
    textures: &mut std::collections::HashMap<TextureHandle, TextureState>,
    buffers: &std::collections::HashMap<BufferHandle, super::types::BufferState>,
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
        (
            texture.resource.clone(),
            dst_buf.resource.clone(),
            texture.last_layout,
            texture.is_storage,
            format_to_dxgi(layout.format),
        )
    };

    let layout_before_barrier =
        super::texture_layout_for_command_list(layout_before, on_direct_queue);

    let b_to_src = barriers::texture_barrier_full(
        &src_resource,
        D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_SYNC_COPY,
        access_for_layout(layout_before),
        D3D12_BARRIER_ACCESS_COPY_SOURCE,
        layout_before_barrier,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE,
    );
    unsafe { barriers::barrier_textures(command_list7, &[b_to_src]) };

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
    let b_back = barriers::texture_barrier_full(
        &src_resource,
        D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_ACCESS_COPY_SOURCE,
        post_access,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE,
        post_layout,
    );
    unsafe { barriers::barrier_textures(command_list7, &[b_back]) };

    if let Some(tex) = textures.get_mut(&src) {
        tex.last_layout = post_layout;
    }

    Ok(())
}

/// Queues resource and descriptor slots for deferred deletion.
pub(super) fn destroy(state: &Dx12State, texture_handle: TextureHandle) {
    if let Some(tex) = state
        .resources
        .textures
        .write_unpoisoned()
        .entries
        .remove(&texture_handle)
        && let Some(dev) = state.devices.logical.get(&tex.device_handle)
    {
        if tex.transient_placed {
            dev.descriptors
                .lock_unpoisoned()
                .reclaim_texture_slots(texture_handle);
            return;
        }
        let ctx_h = super::context::destroy_attribution_context(state, tex.device_handle);
        let base = super::context::reclamation_requirements(state, tex.device_handle, ctx_h);
        let requirements = {
            let registry = dev.descriptors.lock_unpoisoned();
            registry.bindless_retirement_requirements_for_texture(texture_handle, base)
        };
        dev.deletion_queue.lock_unpoisoned().queue(
            requirements,
            PendingDeletion::Texture {
                texture_handle,
                resource: tex.resource,
                heap_slot: tex.heap_slot,
            },
        );
    }
}

/// UAV of `mip_level`, or the SRV at mip 0 for sampled-only textures.
pub(super) fn bindless_index(
    state: &Dx12State,
    texture_handle: TextureHandle,
    mip_level: u32,
) -> Option<u32> {
    let textures = state.resources.textures.read_unpoisoned();
    let texture = textures.entries.get(&texture_handle)?;
    let storage = usize::try_from(mip_level)
        .ok()
        .and_then(|level| texture.storage_offsets.get(level).copied());
    let owned = storage.or(if mip_level == 0 {
        texture.sampled_offset
    } else {
        None
    });
    drop(textures);
    owned
}

pub(super) fn bindless_sampled_index(
    state: &Dx12State,
    texture_handle: TextureHandle,
) -> Option<u32> {
    state
        .resources
        .textures
        .read_unpoisoned()
        .entries
        .get(&texture_handle)
        .and_then(|t| t.sampled_offset)
}
