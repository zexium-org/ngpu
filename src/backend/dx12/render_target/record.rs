use super::super::barriers;
use super::super::cast::exact_f32;
use super::super::{DeviceHandle, Dx12State, RenderTargetHandle, TextureHandle, render_commands};
use crate::backend::ContextHandle;
use crate::backend::RenderCommand;
use crate::sync::RwLockExt;
use crate::types::{ColorPassOps, LoadOp, StoreOp};
use anyhow::{Context, Result};
use windows::Win32::{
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
            D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_SYNC_RESOLVE,
            D3D12_CLEAR_FLAG_DEPTH, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_VIEWPORT,
            ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
        },
        Dxgi::Common::DXGI_FORMAT,
    },
};

struct ColorAttachmentRecord {
    texture_handle: TextureHandle,
    resource: ID3D12Resource,
    last_layout: D3D12_BARRIER_LAYOUT,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    ops: ColorPassOps,
    /// When set, `resource` is the resolve destination.
    msaa: Option<(ID3D12Resource, DXGI_FORMAT)>,
}

/// Leaves textures in `sampled_layout`; MSAA resources rest in `COMMON`,
/// or `UNDEFINED` after `StoreOp::Discard`.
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
        // StoreOp::Discard discards only the multisample side: transition
        // it to UNDEFINED (contents and cache writes dropped) instead of
        // resting in COMMON. The resolve destination is kept either way.
        let discard = attachment.ops.store == StoreOp::Discard;
        let mut after = [
            barriers::texture_barrier_full(
                source,
                D3D12_BARRIER_SYNC_RESOLVE,
                if discard {
                    D3D12_BARRIER_SYNC_NONE
                } else {
                    D3D12_BARRIER_SYNC_ALL
                },
                D3D12_BARRIER_ACCESS_RESOLVE_SOURCE,
                if discard {
                    D3D12_BARRIER_ACCESS_NO_ACCESS
                } else {
                    D3D12_BARRIER_ACCESS_COMMON
                },
                D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE,
                if discard {
                    D3D12_BARRIER_LAYOUT_UNDEFINED
                } else {
                    D3D12_BARRIER_LAYOUT_COMMON
                },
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

/// Depth barrier-before state. Contents discard when clearing or never written
/// (`COMMON`); a load pass transitions from the layout actually rested in
/// (`DEPTH_STENCIL_WRITE` standalone, `DEPTH_STENCIL_READ` after a graph pass).
pub(super) const fn depth_barrier_before(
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
        // Contents cannot be preserved from `COMMON` or an unexpected layout.
        _ => discard,
    }
}

/// Records the pass into `cmd_list` without closing/executing; leaves depth in
/// `DEPTH_STENCIL_WRITE`.
#[expect(clippy::too_many_lines)]
#[expect(clippy::too_many_arguments)]
pub(in crate::backend::dx12) fn record_render_pass_to_list_with_record(
    record: &super::super::submit_session::Dx12RecordState<'_>,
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
                let owned = (ts.resource.clone(), ts.last_layout.get(), ts.format);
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
                    .map(|source| (source.clone(), super::super::utils::format_to_dxgi(format))),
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
                let resting =
                    render_target.msaa_layout(usize::try_from(a.ops.index).unwrap_or(usize::MAX));
                if resting == D3D12_BARRIER_LAYOUT_UNDEFINED {
                    (
                        D3D12_BARRIER_SYNC_NONE,
                        D3D12_BARRIER_ACCESS_NO_ACCESS,
                        resting,
                    )
                } else {
                    (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON, resting)
                }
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
        super::super::frame_table::prepare_render_commands(record, commands)?;
    let mut prologue_row = None;
    if has_bindings {
        if frame_table_prologue_already_recorded {
            let row = existing_row.context("frame-table prologue row missing")?;
            super::super::frame_table::sync_table_row_to_device(
                record,
                device_handle,
                cmd_list,
                &staging_data,
                row,
            )?;
        } else if let Some(ctx) = recording_ctx {
            prologue_row = Some(super::super::frame_table::record_prologue(
                record.contexts,
                logical_device,
                ctx,
                &record.frame_table,
                &record.buffers.read_unpoisoned().entries,
                cmd_list,
                &staging_data,
            )?);
        } else {
            prologue_row = Some(super::super::frame_table::record_prologue_legacy(
                &record.frame_table,
                &logical_device.fence,
                &record.buffers.read_unpoisoned().entries,
                cmd_list,
                &staging_data,
            )?);
        }
    }

    render_commands::record(cmd_list, &lowered, device_handle, record)?;

    // StoreOp::Discard on a non-MSAA attachment: the resource is still
    // in RENDER_TARGET layout, which DiscardResource requires.
    for attachment in &attachments {
        if attachment.msaa.is_none() && attachment.ops.store == StoreOp::Discard {
            unsafe {
                cmd_gfx.DiscardResource(&attachment.resource, None);
            }
        }
    }
    let sampled_layout = super::super::shader_resource_layout(true);
    resolve_msaa(cmd_list, &attachments, sampled_layout);
    for attachment in &attachments {
        if attachment.msaa.is_some() {
            render_target.set_msaa_layout(
                usize::try_from(attachment.ops.index).unwrap_or(usize::MAX),
                if attachment.ops.store == StoreOp::Discard {
                    D3D12_BARRIER_LAYOUT_UNDEFINED
                } else {
                    D3D12_BARRIER_LAYOUT_COMMON
                },
            );
        }
    }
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
            ts.last_layout.set(sampled_layout);
        }
    }
    drop(textures);

    // Record the resting layout only after successful recording, so a discarded
    // list does not claim a transition that never executes.
    if render_target.depth_texture.is_some() {
        render_target.set_depth_layout(D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE);
    }

    drop(render_targets_read);
    Ok((has_bindings, prologue_row))
}

pub(in crate::backend::dx12) fn record_render_pass_to_list(
    state: &Dx12State,
    device_handle: DeviceHandle,
    target: RenderTargetHandle,
    color_ops: &[ColorPassOps],
    commands: &[RenderCommand],
    cmd_list: &ID3D12GraphicsCommandList7,
    frame_table_prologue_already_recorded: bool,
) -> Result<(bool, Option<u32>)> {
    let record =
        super::super::submit_session::record_state_for_legacy_render(state, device_handle)?;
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
