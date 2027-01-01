use super::super::types::RenderTargetState;
use super::super::utils::depth_format_to_dxgi;
use super::super::{DeviceHandle, Dx12State, RenderTargetHandle, TextureHandle};
use crate::sync::RwLockExt;
use crate::types::{RenderTargetSpec, TextureFlags, TextureKind};
use anyhow::{Context, Result};
use windows::{
    Win32::Graphics::{
        Direct3D12::{
            D3D12_BARRIER_LAYOUT_COMMON, D3D12_CLEAR_VALUE, D3D12_CLEAR_VALUE_0,
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
            D3D12_DEPTH_STENCIL_VALUE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
            D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_UNKNOWN, D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_COMMON,
            D3D12_TEXTURE_LAYOUT_UNKNOWN, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7,
            ID3D12Resource,
        },
        Dxgi::Common::DXGI_SAMPLE_DESC,
    },
    core::Interface,
};

fn create_msaa_color(
    state: &Dx12State,
    device_handle: DeviceHandle,
    spec: &RenderTargetSpec<'_>,
    format: crate::types::TextureFormat,
) -> Result<ID3D12Resource> {
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(spec.width),
        Height: spec.height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: super::super::utils::format_to_dxgi(format),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: spec.samples.get(),
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    };
    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        logical_device.device.CreateCommittedResource(
            &raw const heap,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &raw mut resource,
        )
    }
    .context("Failed to create multisampled color resource")?;
    resource.context("CreateCommittedResource returned null for multisampled color")
}

/// On error nothing stays allocated.
fn create_color_attachments(
    state: &Dx12State,
    device_handle: DeviceHandle,
    spec: &RenderTargetSpec<'_>,
) -> Result<(Vec<TextureHandle>, Vec<u32>, Vec<ID3D12Resource>)> {
    let mut colors: Vec<TextureHandle> = Vec::with_capacity(spec.color_formats.len());
    let mut offsets: Vec<u32> = Vec::with_capacity(spec.color_formats.len());
    let mut msaa = Vec::new();
    let result = spec
        .color_formats
        .iter()
        .try_for_each(|&format| -> Result<()> {
            let handle = super::super::texture::create(
                state,
                device_handle,
                crate::backend::TextureExtent::single_level(spec.width, spec.height),
                format,
                TextureKind::Interpolated,
                TextureFlags::RENDER_TARGET | TextureFlags::COPY_SRC,
            )?;
            colors.push(handle);
            let offset = state
                .devices
                .logical
                .get(&device_handle)
                .context("Invalid device handle")?
                .alloc_rtv_slot()?;
            offsets.push(offset);
            let single = state
                .resources
                .textures
                .read_unpoisoned()
                .entries
                .get(&handle)
                .context("Render target color texture missing")?
                .resource
                .clone();
            let resource = if spec.samples == crate::types::SampleCount::X1 {
                single
            } else {
                let multisampled = create_msaa_color(state, device_handle, spec, format)?;
                msaa.push(multisampled.clone());
                multisampled
            };
            let logical_device = state
                .devices
                .logical
                .get(&device_handle)
                .context("Invalid device handle")?;
            let rtv_handle = unsafe {
                let mut cpu = logical_device.rtv_heap.GetCPUDescriptorHandleForHeapStart();
                cpu.ptr += (offset * logical_device.rtv_descriptor_size) as usize;
                cpu
            };
            unsafe {
                logical_device
                    .device
                    .CreateRenderTargetView(&resource, None, rtv_handle);
            };
            Ok(())
        });
    match result {
        Ok(()) => Ok((colors, offsets, msaa)),
        Err(error) => {
            if let Some(logical_device) = state.devices.logical.get(&device_handle) {
                logical_device.free_rtv_slots(offsets);
            }
            for handle in colors {
                super::super::texture::destroy(state, handle);
            }
            Err(error)
        }
    }
}

#[expect(clippy::too_many_lines)]
pub(in crate::backend::dx12) fn create_with_depth(
    state: &Dx12State,
    device_handle: DeviceHandle,
    spec: &RenderTargetSpec<'_>,
) -> Result<RenderTargetHandle> {
    let (width, height, depth_format) = (spec.width, spec.height, spec.depth);
    anyhow::ensure!(
        state.devices.logical.contains_key(&device_handle),
        "Invalid device handle"
    );
    let (colors, rtv_offsets, msaa) = create_color_attachments(state, device_handle, spec)?;
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;

    // Any failure below must release the color attachments and RTV slots
    // already allocated; MSAA/depth resources were never submitted, so
    // dropping them is enough.
    let created = (|| -> Result<(
        Option<ID3D12Resource>,
        Option<u32>,
        ID3D12GraphicsCommandList7,
    )> {
        let heap_properties = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
            MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
            CreationNodeMask: 0,
            VisibleNodeMask: 0,
        };

        let (depth_texture, dsv_offset) = if let Some(df) = depth_format {
            let depth_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: u64::from(width),
                Height: height,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: depth_format_to_dxgi(df),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: spec.samples.get(),
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            };

            let depth_clear = D3D12_CLEAR_VALUE {
                Format: depth_format_to_dxgi(df),
                Anonymous: D3D12_CLEAR_VALUE_0 {
                    DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                        Depth: 1.0,
                        Stencil: 0,
                    },
                },
            };

            let mut depth_tex: Option<ID3D12Resource> = None;
            unsafe {
                logical_device.device.CreateCommittedResource(
                    &raw const heap_properties,
                    D3D12_HEAP_FLAG_NONE,
                    &raw const depth_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    Some(&raw const depth_clear),
                    &raw mut depth_tex,
                )
            }
            .context("Failed to create depth buffer")?;
            let depth_tex = depth_tex.context("CreateCommittedResource returned null for depth")?;

            let dsv_off = logical_device.alloc_dsv_slot()?;

            let dsv_handle = unsafe {
                let mut handle = logical_device.dsv_heap.GetCPUDescriptorHandleForHeapStart();
                handle.ptr += (dsv_off * logical_device.dsv_descriptor_size) as usize;
                handle
            };
            unsafe {
                logical_device
                    .device
                    .CreateDepthStencilView(&depth_tex, None, dsv_handle);
            }

            (Some(depth_tex), Some(dsv_off))
        } else {
            (None, None)
        };

        let command_list: ID3D12GraphicsCommandList = match unsafe {
            logical_device.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &logical_device.command_allocator,
                None,
            )
        } {
            Ok(list) => list,
            Err(error) => {
                if let Some(dsv_off) = dsv_offset {
                    logical_device.free_dsv_slot(dsv_off);
                }
                return Err(error).context("Failed to create command list");
            }
        };
        let command_list: ID3D12GraphicsCommandList7 = match command_list.cast() {
            Ok(list) => list,
            Err(error) => {
                if let Some(dsv_off) = dsv_offset {
                    logical_device.free_dsv_slot(dsv_off);
                }
                return Err(error).context("ID3D12GraphicsCommandList7");
            }
        };

        unsafe { command_list.Close() }.ok();
        Ok((depth_texture, dsv_offset, command_list))
    })();
    let (depth_texture, dsv_offset, command_list) = match created {
        Ok(created) => created,
        Err(error) => {
            logical_device.free_rtv_slots(rtv_offsets);
            for color in colors {
                super::super::texture::destroy(state, color);
            }
            drop(msaa);
            return Err(error);
        }
    };

    let handle = state
        .resources
        .render_targets
        .write_unpoisoned()
        .alloc_handle();

    state
        .resources
        .render_targets
        .write_unpoisoned()
        .entries
        .insert(
            handle,
            RenderTargetState {
                device_handle,
                width,
                height,
                colors,
                rtv_offsets,
                msaa_last_layouts: msaa
                    .iter()
                    .map(|_| std::sync::atomic::AtomicI32::new(D3D12_BARRIER_LAYOUT_COMMON.0))
                    .collect(),
                msaa,
                depth_format,
                depth_texture,
                dsv_offset,
                depth_last_layout: std::sync::atomic::AtomicI32::new(D3D12_BARRIER_LAYOUT_COMMON.0),
                command_list,
            },
        );

    tracing::debug!(
        "Created render target {}x{} (handle={}, depth={:?})",
        width,
        height,
        handle,
        depth_format
    );
    Ok(handle)
}

pub(in crate::backend::dx12) fn destroy(state: &Dx12State, target: RenderTargetHandle) {
    let Some(rt) = state
        .resources
        .render_targets
        .write_unpoisoned()
        .entries
        .remove(&target)
    else {
        return;
    };
    super::super::context::queue_deferred_deletion(
        state,
        rt.device_handle,
        super::super::types::PendingDeletion::RenderTarget {
            msaa: rt.msaa,
            depth_texture: rt.depth_texture,
            command_list: rt.command_list,
            rtv_offsets: rt.rtv_offsets,
            dsv_offset: rt.dsv_offset,
        },
    );
    for color in rt.colors {
        super::super::texture::destroy(state, color);
    }
}
