//! Render target management logic.
//!
//! Handles creation, destruction, rendering, and readback of off-screen render targets.

use super::barriers;
use super::cast::exact_f32;
use super::types::RenderTargetState;
use super::utils::{depth_format_to_dxgi, execute_command_lists_and_signal_device, wait_for_fence};
use super::{DeviceHandle, Dx12State, RenderTargetHandle, TextureHandle, render_commands};
use crate::backend::ContextHandle;
use crate::backend::RenderCommand;
use crate::sync::RwLockExt;
use crate::types::{ColorPassOps, LoadOp, RenderTargetSpec, TextureFlags, TextureKind};
use anyhow::{Context, Result};
use windows::{
    Win32::{
        Foundation::RECT,
        Graphics::{
            Direct3D12::{
                D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON,
                D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_RENDER_TARGET,
                D3D12_BARRIER_ACCESS_RESOLVE_DEST, D3D12_BARRIER_ACCESS_RESOLVE_SOURCE,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT,
                D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
                D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                D3D12_BARRIER_LAYOUT_RESOLVE_DEST, D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE,
                D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_RENDER_TARGET,
                D3D12_BARRIER_SYNC_RESOLVE, D3D12_CLEAR_FLAG_DEPTH, D3D12_CLEAR_VALUE,
                D3D12_CLEAR_VALUE_0, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_CPU_DESCRIPTOR_HANDLE,
                D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_DEPTH_STENCIL_VALUE, D3D12_HEAP_FLAG_NONE,
                D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_UNKNOWN,
                D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_VIEWPORT,
                ID3D12CommandList, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7,
                ID3D12Resource,
            },
            Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC},
        },
    },
    core::Interface,
};

/// Create a multisampled color resource in the `COMMON` state.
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
        Format: super::utils::format_to_dxgi(format),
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

/// Create the color textures and their RTVs. On error nothing stays allocated.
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
            let handle = super::texture::create(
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
                super::texture::destroy(state, handle);
            }
            Err(error)
        }
    }
}

/// One color attachment resolved for recording.
struct ColorAttachmentRecord {
    texture_handle: TextureHandle,
    resource: ID3D12Resource,
    last_layout: D3D12_BARRIER_LAYOUT,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    ops: ColorPassOps,
    /// Multisampled render resource; `resource` is then the resolve destination.
    msaa: Option<(ID3D12Resource, DXGI_FORMAT)>,
}

/// Resolve multisampled attachments into their textures, leaving the textures in
/// `sampled_layout` and the multisampled resources in `COMMON`.
fn resolve_msaa(
    cmd_list: &ID3D12GraphicsCommandList7,
    attachments: &[ColorAttachmentRecord],
    sampled_layout: D3D12_BARRIER_LAYOUT,
) {
    for attachment in attachments {
        let Some((source, format)) = &attachment.msaa else {
            continue;
        };
        let mut before = [
            barriers::texture_barrier_full(
                source,
                D3D12_BARRIER_SYNC_RENDER_TARGET,
                D3D12_BARRIER_SYNC_RESOLVE,
                D3D12_BARRIER_ACCESS_RENDER_TARGET,
                D3D12_BARRIER_ACCESS_RESOLVE_SOURCE,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE,
            ),
            barriers::texture_barrier_full(
                &attachment.resource,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_RESOLVE,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_BARRIER_ACCESS_RESOLVE_DEST,
                attachment.last_layout,
                D3D12_BARRIER_LAYOUT_RESOLVE_DEST,
            ),
        ];
        let mut after = [
            barriers::texture_barrier_full(
                source,
                D3D12_BARRIER_SYNC_RESOLVE,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_ACCESS_RESOLVE_SOURCE,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE,
                D3D12_BARRIER_LAYOUT_COMMON,
            ),
            barriers::texture_barrier_full(
                &attachment.resource,
                D3D12_BARRIER_SYNC_RESOLVE,
                D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_ACCESS_RESOLVE_DEST,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                D3D12_BARRIER_LAYOUT_RESOLVE_DEST,
                sampled_layout,
            ),
        ];
        unsafe {
            barriers::barrier_textures(cmd_list, &before);
            cmd_list.ResolveSubresource(&attachment.resource, 0, source, 0, *format);
            barriers::barrier_textures(cmd_list, &after);
            barriers::drop_texture_barriers(&mut before);
            barriers::drop_texture_barriers(&mut after);
        }
    }
}

/// Create a render target with 1 to `MAX_COLOR_TARGETS` color attachments and an optional depth buffer.
#[expect(clippy::too_many_lines)]
pub(super) fn create_with_depth(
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

    let command_list: ID3D12GraphicsCommandList = unsafe {
        logical_device.device.CreateCommandList(
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &logical_device.command_allocator,
            None,
        )
    }
    .context("Failed to create command list")?;
    let command_list: ID3D12GraphicsCommandList7 =
        command_list.cast().context("ID3D12GraphicsCommandList7")?;

    unsafe { command_list.Close() }.ok();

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

/// Destroy an offscreen render target and recycle its RTV/DSV descriptor slots.
pub(super) fn destroy(state: &Dx12State, target: RenderTargetHandle) {
    let Some(rt) = state
        .resources
        .render_targets
        .write_unpoisoned()
        .entries
        .remove(&target)
    else {
        return;
    };
    if let Some(logical_device) = state.devices.logical.get(&rt.device_handle) {
        logical_device.free_rtv_slots(rt.rtv_offsets);
        if let Some(dsv) = rt.dsv_offset {
            logical_device.free_dsv_slot(dsv);
        }
    }
    for color in rt.colors {
        super::texture::destroy(state, color);
    }
}

/// Barrier "before" state for the depth buffer at pass start:
/// `(sync, access, layout)` transitioning into `DEPTH_STENCIL_WRITE`.
///
/// Contents are discarded (`UNDEFINED`, no synchronization) when the pass
/// clears, or when the buffer still rests in its creation layout (`COMMON`,
/// never written). A load-style pass (`depth_clear: None`) over a written
/// buffer transitions from the layout it actually rests in —
/// `DEPTH_STENCIL_WRITE` after a standalone pass, `DEPTH_STENCIL_READ` after
/// a graph pass — so the previous depth survives and the barrier's
/// layout-before matches reality.
const fn depth_barrier_before(
    clear_depth: Option<f32>,
    last_layout: D3D12_BARRIER_LAYOUT,
) -> (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_LAYOUT,
) {
    let discard = (
        D3D12_BARRIER_SYNC_NONE,
        D3D12_BARRIER_ACCESS_NO_ACCESS,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
    );
    if clear_depth.is_some() {
        return discard;
    }
    match last_layout {
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE => (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS(
                D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
                    | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0,
            ),
            last_layout,
        ),
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ => (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
            last_layout,
        ),
        // `COMMON` (never written) or any layout no path should leave the
        // depth buffer in: contents cannot be preserved from there.
        _ => discard,
    }
}

/// Records color/depth barriers into attachment layouts, clears, viewport/scissor,
/// descriptor heap binding, draw commands, and the color barrier into the sampled
/// layout into `cmd_list`. Does NOT close/execute/signal. Leaves the depth buffer
/// in `DEPTH_STENCIL_WRITE`.
#[expect(clippy::too_many_lines)]
#[expect(clippy::too_many_arguments)]
pub(super) fn record_render_pass_to_list_with_record(
    record: &super::submit_session::Dx12RecordState<'_>,
    device_handle: DeviceHandle,
    recording_ctx: Option<ContextHandle>,
    target: RenderTargetHandle,
    color_ops: &[ColorPassOps],
    commands: &[RenderCommand],
    cmd_list: &ID3D12GraphicsCommandList7,
    frame_table_prologue_already_recorded: bool,
    existing_row: Option<u32>,
) -> Result<(bool, Option<u32>)> {
    let logical_device = record
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let render_targets_read = record.render_targets.read_unpoisoned();
    let render_target = render_targets_read
        .entries
        .get(&target)
        .context("Invalid render target handle")?;

    if render_target.device_handle != device_handle {
        anyhow::bail!("Render target belongs to a different device");
    }

    let cmd_gfx: &ID3D12GraphicsCommandList = cmd_list;
    let width = render_target.width;
    let height = render_target.height;

    let attachments = color_ops
        .iter()
        .map(|ops| {
            let index =
                usize::try_from(ops.index).context("Color attachment index out of range")?;
            let offset = *render_target
                .rtv_offsets
                .get(index)
                .context("Color attachment index out of range")?;
            let texture_handle = *render_target
                .colors
                .get(index)
                .context("Color attachment index out of range")?;
            let (resource, last_layout, format) = {
                let textures = record.textures.read_unpoisoned();
                let ts = textures
                    .entries
                    .get(&texture_handle)
                    .context("Render target color texture missing")?;
                let owned = (ts.resource.clone(), ts.last_layout, ts.format);
                drop(textures);
                owned
            };
            let rtv = unsafe {
                let mut handle = logical_device.rtv_heap.GetCPUDescriptorHandleForHeapStart();
                handle.ptr += (offset * logical_device.rtv_descriptor_size) as usize;
                handle
            };
            Ok(ColorAttachmentRecord {
                texture_handle,
                resource,
                last_layout,
                rtv,
                ops: *ops,
                msaa: render_target
                    .msaa
                    .get(index)
                    .map(|source| (source.clone(), super::utils::format_to_dxgi(format))),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let rtv_handles: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = attachments.iter().map(|a| a.rtv).collect();
    let rtv_count = u32::try_from(rtv_handles.len()).context("too many color attachments")?;

    let clear_depth = crate::backend::clear_depth(commands);

    let mut initial_tex_barriers: Vec<_> = attachments
        .iter()
        .map(|a| {
            let (sync, access, layout) = if a.msaa.is_some() {
                (
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_BARRIER_LAYOUT_COMMON,
                )
            } else if a.ops.load.overwrites() {
                (
                    D3D12_BARRIER_SYNC_NONE,
                    D3D12_BARRIER_ACCESS_NO_ACCESS,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                )
            } else {
                (
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_ACCESS_COMMON,
                    a.last_layout,
                )
            };
            barriers::texture_barrier_full(
                a.msaa.as_ref().map_or(&a.resource, |(source, _)| source),
                sync,
                D3D12_BARRIER_SYNC_RENDER_TARGET,
                access,
                D3D12_BARRIER_ACCESS_RENDER_TARGET,
                layout,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            )
        })
        .collect();
    if let Some(ref depth_res) = render_target.depth_texture {
        let (sync_before, access_before, layout_before) =
            depth_barrier_before(clear_depth, render_target.depth_layout());
        initial_tex_barriers.push(barriers::texture_barrier_full(
            depth_res,
            sync_before,
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            access_before,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
            layout_before,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
        ));
    }
    unsafe {
        barriers::barrier_textures(cmd_list, &initial_tex_barriers);
        barriers::drop_texture_barriers(&mut initial_tex_barriers);
    }

    for attachment in &attachments {
        match attachment.ops.load {
            LoadOp::Clear(clear_color) => unsafe {
                cmd_gfx.ClearRenderTargetView(
                    attachment.rtv,
                    &[clear_color.r, clear_color.g, clear_color.b, clear_color.a],
                    None,
                );
            },
            LoadOp::Discard => unsafe {
                cmd_gfx.DiscardResource(
                    attachment
                        .msaa
                        .as_ref()
                        .map_or(&attachment.resource, |(source, _)| source),
                    None,
                );
            },
            LoadOp::Load => {}
        }
    }

    if let Some(dsv_off) = render_target.dsv_offset {
        let dsv_handle = unsafe {
            let mut handle = logical_device.dsv_heap.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (dsv_off * logical_device.dsv_descriptor_size) as usize;
            handle
        };
        unsafe {
            // `depth_clear: None` keeps the previous depth: no clear call.
            if let Some(clear_depth) = clear_depth {
                cmd_gfx.ClearDepthStencilView(
                    dsv_handle,
                    D3D12_CLEAR_FLAG_DEPTH,
                    clear_depth,
                    0,
                    None,
                );
            }
            cmd_gfx.OMSetRenderTargets(
                rtv_count,
                Some(rtv_handles.as_ptr()),
                false,
                Some(&raw const dsv_handle),
            );
        }
    } else {
        unsafe {
            cmd_gfx.OMSetRenderTargets(rtv_count, Some(rtv_handles.as_ptr()), false, None);
        }
    }

    let viewport = D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: exact_f32(width),
        Height: exact_f32(height),
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let scissor = RECT {
        left: 0,
        top: 0,
        right: width.cast_signed(),
        bottom: height.cast_signed(),
    };
    unsafe {
        cmd_gfx.RSSetViewports(&[viewport]);
        cmd_gfx.RSSetScissorRects(&[scissor]);
    }

    unsafe {
        cmd_gfx.SetDescriptorHeaps(&[
            Some(logical_device.cbv_srv_uav_heap.clone()),
            Some(logical_device.sampler_heap.clone()),
        ]);
    }

    let (staging_data, lowered, has_bindings) =
        super::frame_table::prepare_render_commands(record, commands)?;
    let mut prologue_row = None;
    if has_bindings {
        if frame_table_prologue_already_recorded {
            let row = existing_row.context("frame-table prologue row missing")?;
            super::frame_table::sync_table_row_to_device(
                record,
                device_handle,
                cmd_list,
                &staging_data,
                row,
            )?;
        } else if let Some(ctx) = recording_ctx {
            prologue_row = Some(super::frame_table::record_prologue(
                record.contexts,
                logical_device,
                ctx,
                &record.frame_table,
                &record.buffers.read_unpoisoned().entries,
                cmd_list,
                &staging_data,
            )?);
        } else {
            prologue_row = Some(super::frame_table::record_prologue_legacy(
                &record.frame_table,
                &logical_device.fence,
                &record.buffers.read_unpoisoned().entries,
                cmd_list,
                &staging_data,
            )?);
        }
    }

    render_commands::record(cmd_list, &lowered, device_handle, record)?;

    let sampled_layout = super::shader_resource_layout(true);
    resolve_msaa(cmd_list, &attachments, sampled_layout);
    let mut to_sampled: Vec<_> = attachments
        .iter()
        .filter(|a| a.msaa.is_none())
        .map(|a| {
            barriers::texture_barrier_full(
                &a.resource,
                D3D12_BARRIER_SYNC_RENDER_TARGET,
                D3D12_BARRIER_SYNC_ALL_SHADING,
                D3D12_BARRIER_ACCESS_RENDER_TARGET,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                sampled_layout,
            )
        })
        .collect();
    unsafe {
        barriers::barrier_textures(cmd_list, &to_sampled);
        barriers::drop_texture_barriers(&mut to_sampled);
    }
    let mut textures = record.textures.write_unpoisoned();
    for attachment in &attachments {
        if let Some(ts) = textures.entries.get_mut(&attachment.texture_handle) {
            ts.last_layout = sampled_layout;
        }
    }
    drop(textures);

    // The recorded pass leaves the depth buffer in `DEPTH_STENCIL_WRITE`;
    // the next pass's barrier must start from there (or from
    // `DEPTH_STENCIL_READ` if the graph path moves it after this returns).
    // Only record it once recording has succeeded, so a discarded command
    // list does not claim a transition that never executes.
    if render_target.depth_texture.is_some() {
        render_target.set_depth_layout(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE);
    }

    drop(render_targets_read);
    Ok((has_bindings, prologue_row))
}

/// Record an offscreen render pass into an existing command list without closing/executing.
pub(super) fn record_render_pass_to_list(
    state: &Dx12State,
    device_handle: DeviceHandle,
    target: RenderTargetHandle,
    color_ops: &[ColorPassOps],
    commands: &[RenderCommand],
    cmd_list: &ID3D12GraphicsCommandList7,
    frame_table_prologue_already_recorded: bool,
) -> Result<(bool, Option<u32>)> {
    let record = super::submit_session::record_state_for_legacy_render(state, device_handle)?;
    record_render_pass_to_list_with_record(
        &record,
        device_handle,
        None,
        target,
        color_ops,
        commands,
        cmd_list,
        frame_table_prologue_already_recorded,
        None,
    )
}

/// Render commands to a render target.
pub(super) fn render(
    state: &Dx12State,
    device_handle: DeviceHandle,
    target: RenderTargetHandle,
    color_ops: &[ColorPassOps],
    commands: &[RenderCommand],
) -> Result<()> {
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;

    unsafe { logical_device.command_allocator.Reset() }
        .context("Failed to reset command allocator")?;

    let cmd = {
        let render_targets_read = state.resources.render_targets.read_unpoisoned();
        let render_target = render_targets_read
            .entries
            .get(&target)
            .context("Invalid render target handle")?;

        if render_target.device_handle != device_handle {
            anyhow::bail!("Render target belongs to a different device");
        }

        let owned = render_target.command_list.clone();
        drop(render_targets_read);
        owned
    };
    let cmd_gfx: &ID3D12GraphicsCommandList = &cmd;

    unsafe { cmd_gfx.Reset(&logical_device.command_allocator, None) }
        .context("Failed to reset command list")?;

    let ft = super::frame_table::ensure_legacy_frame_table(state, device_handle)?;
    let mut row_guard = super::frame_table::RowReservation::new(&ft);
    let (_, prologue_row) = record_render_pass_to_list(
        state,
        device_handle,
        target,
        color_ops,
        commands,
        &cmd,
        false,
    )?;
    if let Some(row) = prologue_row {
        row_guard.set(row);
    }

    let cmd_gfx: &ID3D12GraphicsCommandList = &cmd;
    unsafe { cmd_gfx.Close() }.context("Failed to close command list")?;

    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;

    let cmd_list: ID3D12CommandList = cmd_gfx.cast().context("Failed to cast command list")?;
    let fence_value = execute_command_lists_and_signal_device(logical_device, &[Some(cmd_list)])?;
    row_guard.commit(fence_value);
    wait_for_fence(&logical_device.fence, fence_value)?;

    Ok(())
}

#[cfg(test)]
mod depth_barrier_before_tests {
    use super::depth_barrier_before;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_NO_ACCESS,
        D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_UNDEFINED,
        D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_SYNC_NONE,
    };

    #[test]
    fn clear_discards_from_any_layout() {
        for last_layout in [
            D3D12_BARRIER_LAYOUT_COMMON,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
        ] {
            assert!(
                depth_barrier_before(Some(1.0), last_layout)
                    == (
                        D3D12_BARRIER_SYNC_NONE,
                        D3D12_BARRIER_ACCESS_NO_ACCESS,
                        D3D12_BARRIER_LAYOUT_UNDEFINED,
                    )
            );
        }
    }

    #[test]
    fn no_clear_preserves_written_depth() {
        assert!(
            depth_barrier_before(None, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE)
                == (
                    D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                    D3D12_BARRIER_ACCESS(
                        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
                            | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0,
                    ),
                    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
                )
        );
        assert!(
            depth_barrier_before(None, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ)
                == (
                    D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                    D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
                    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
                )
        );
    }

    #[test]
    fn no_clear_before_first_write_discards_undefined_contents() {
        assert!(
            depth_barrier_before(None, D3D12_BARRIER_LAYOUT_COMMON)
                == (
                    D3D12_BARRIER_SYNC_NONE,
                    D3D12_BARRIER_ACCESS_NO_ACCESS,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                )
        );
    }
}
