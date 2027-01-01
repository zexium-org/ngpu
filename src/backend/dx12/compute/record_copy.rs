use super::{
    CmdCtx, D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE,
    D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_SYNC_ALL,
    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY, DeviceHandle, Dx12SubmitScope,
    GpuCommand, ID3D12GraphicsCommandList4, Result, barriers, broad_buffer_after_access,
    broad_buffer_after_sync, buffer_copy_post_barrier, texture_barrier_state_for_layout,
    texture_post_copy_layout, tracy_zone, validate_copy_resource_compatible,
};
use crate::backend::{BufferHandle, RenderTargetHandle};
use crate::sync::RwLockExt as _;
use anyhow::Context as _;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_SUBRESOURCE_FOOTPRINT, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;
use windows::core::Interface as _;

/// Heap kind of a copy operand, deciding which barriers are legal.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Heap {
    Storage,
    Upload,
    Readback,
}

#[expect(clippy::too_many_lines)]
pub(in crate::backend::dx12) fn record_copy_command(
    scope: &Dx12SubmitScope<'_>,
    _device_handle: DeviceHandle,
    _ctx_handle: super::super::ContextHandle,
    ctx: &mut CmdCtx<'_>,
    cmd: &GpuCommand,
) -> Result<()> {
    let cl = ctx.command_list;
    let cl7 = ctx.command_list7;
    match cmd {
        GpuCommand::CopyBuffer {
            src,
            src_offset,
            dst,
            dst_offset,
            size,
        } => {
            let _tz = tracy_zone!("dx12.copy_buffer");
            // Heap kind decides legality: UPLOAD (`GENERIC_READ`) can only be
            // a copy source and cannot transition; READBACK stays `COPY_DEST`
            // and cannot be a source or transition either. Declaring
            // UAV/COPY_DEST on either is debug-layer 1332.
            let heap_of = |buf: &super::super::types::BufferState| {
                if buf.is_storage() {
                    Heap::Storage
                } else if buf.is_withdraw_staging() {
                    Heap::Readback
                } else {
                    Heap::Upload
                }
            };
            let (src_resource, dst_resource, src_heap, dst_heap) = {
                let buffers_read = scope.buffers().read_unpoisoned();
                let src_buf = buffers_read
                    .entries
                    .get(src)
                    .context("CopyBuffer: invalid src")?;
                let dst_buf = buffers_read
                    .entries
                    .get(dst)
                    .context("CopyBuffer: invalid dst")?;
                if src_offset.saturating_add(*size) > src_buf.size
                    || dst_offset.saturating_add(*size) > dst_buf.size
                {
                    anyhow::bail!("CopyBuffer: size exceeds buffer bounds");
                }
                let src_is_upload_twin = src_buf
                    .flags
                    .contains(crate::types::BufferFlags::CPU_WRITABLE);
                let (src_resource, src_heap) = if src_is_upload_twin {
                    (
                        src_buf
                            .upload_buffer
                            .clone()
                            .context("CopyBuffer: CPU_WRITABLE src missing upload buffer")?,
                        Heap::Upload,
                    )
                } else {
                    (src_buf.resource.clone(), heap_of(src_buf))
                };
                let dst_heap = heap_of(dst_buf);
                anyhow::ensure!(
                    src_heap != Heap::Readback,
                    "CopyBuffer: src is on the readback heap and cannot be a copy source"
                );
                anyhow::ensure!(
                    dst_heap != Heap::Upload,
                    "CopyBuffer: dst is on the upload heap and cannot be a copy destination"
                );
                if src == dst
                    && !src_is_upload_twin
                    && *src_offset < dst_offset.saturating_add(*size)
                    && *dst_offset < src_offset.saturating_add(*size)
                {
                    anyhow::bail!("CopyBuffer: overlapping copy within the same buffer");
                }
                let owned = (src_resource, dst_buf.resource.clone(), src_heap, dst_heap);
                drop(buffers_read);
                owned
            };
            let mut pre_barriers = Vec::new();
            if src == dst && src_heap == Heap::Storage {
                // Same storage resource both sides (the upload twin is a
                // distinct resource and takes the two-resource path).
                pre_barriers.push(barriers::buffer_barrier_full(
                    &dst_resource,
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS(
                        D3D12_BARRIER_ACCESS_COPY_SOURCE.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0,
                    ),
                ));
            } else {
                if src_heap == Heap::Storage {
                    pre_barriers.push(barriers::buffer_barrier_full(
                        &src_resource,
                        D3D12_BARRIER_SYNC_ALL,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    ));
                }
                if dst_heap == Heap::Storage {
                    pre_barriers.push(barriers::buffer_barrier_full(
                        &dst_resource,
                        D3D12_BARRIER_SYNC_ALL,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        D3D12_BARRIER_ACCESS_COPY_DEST,
                    ));
                }
            }
            unsafe {
                barriers::barrier_buffers(cl7, &pre_barriers);
                barriers::drop_buffer_barriers(&mut pre_barriers);
            }
            unsafe {
                cl.CopyBufferRegion(
                    &dst_resource,
                    *dst_offset,
                    &src_resource,
                    *src_offset,
                    *size,
                );
            };
            // Readback destinations stay in COPY_DEST for the CPU read after
            // the fence; a post barrier would declare access the heap cannot
            // take. Storage destinations return to broad use.
            if dst_heap == Heap::Storage {
                let mut b_post = [buffer_copy_post_barrier(
                    &dst_resource,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    true,
                    ctx.on_direct_queue,
                )];
                unsafe {
                    barriers::barrier_buffers(cl7, &b_post);
                    barriers::drop_buffer_barriers(&mut b_post);
                }
            }
        }
        GpuCommand::CopyToCpuReadableTwin {
            src,
            src_offset,
            size,
        } => {
            let _tz = tracy_zone!("dx12.copy_to_cpu_readable_twin");
            let (src_resource, dst_resource, src_off) = {
                let buffers_read = scope.buffers().read_unpoisoned();
                let src_buf = buffers_read
                    .entries
                    .get(src)
                    .context("CopyToCpuReadableTwin: invalid src")?;
                if src_offset.saturating_add(*size) > src_buf.size {
                    anyhow::bail!("CopyToCpuReadableTwin: size exceeds buffer bounds");
                }
                let dst = src_buf
                    .coherent_readback
                    .clone()
                    .context("CopyToCpuReadableTwin: buffer has no CPU_READABLE twin")?;
                let owned = (src_buf.resource.clone(), dst, *src_offset);
                drop(buffers_read);
                owned
            };
            let mut b_to_copy = [barriers::buffer_barrier_full(
                &src_resource,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
            )];
            unsafe {
                barriers::barrier_buffers(cl7, &b_to_copy);
                barriers::drop_buffer_barriers(&mut b_to_copy);
            }
            unsafe { cl.CopyBufferRegion(&dst_resource, src_off, &src_resource, src_off, *size) };
            // The readback twin is CPU-read after the fence; no GPU barrier.
            let mut b_post = [barriers::buffer_barrier_full(
                &src_resource,
                D3D12_BARRIER_SYNC_COPY,
                broad_buffer_after_sync(ctx.on_direct_queue),
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                broad_buffer_after_access(true, ctx.on_direct_queue),
            )];
            unsafe {
                barriers::barrier_buffers(cl7, &b_post);
                barriers::drop_buffer_barriers(&mut b_post);
            }
        }
        GpuCommand::CopyTextureToReadback { src, dst, layout } => {
            let _tz = tracy_zone!("dx12.copy_texture_to_readback");
            super::super::texture::record_copy_texture_to_readback(
                cl,
                cl7,
                &mut scope.textures().write_unpoisoned().entries,
                &scope.buffers().read_unpoisoned().entries,
                *src,
                *dst,
                *layout,
                ctx.on_direct_queue,
            )?;
        }
        GpuCommand::CopyRenderTargetDepth { src, dst } => {
            copy_render_target_depth(scope, ctx, (*src, *dst))?;
        }
        GpuCommand::CopyRenderTarget { src, dst } => {
            let _tz = tracy_zone!("dx12.copy_render_target");
            let src_texture = {
                let render_targets_read = scope.render_targets().read_unpoisoned();
                let rt = render_targets_read
                    .entries
                    .get(src)
                    .context("CopyRenderTarget: src render target not found")?;
                let owned = *rt
                    .colors
                    .first()
                    .context("CopyRenderTarget: render target has no color attachment")?;
                drop(render_targets_read);
                owned
            };
            anyhow::ensure!(
                src_texture != *dst,
                "CopyRenderTarget: dst is the src color attachment"
            );
            let (src_res, src_layout) = {
                let textures_read = scope.textures().read_unpoisoned();
                let ts = textures_read
                    .entries
                    .get(&src_texture)
                    .context("CopyRenderTarget: src color texture not found")?;
                let owned = (ts.resource.clone(), ts.last_layout.get());
                drop(textures_read);
                owned
            };
            let (src_sync_before, src_access_before, src_layout_before) =
                texture_barrier_state_for_layout(src_layout, ctx.on_direct_queue);
            let (dst_res, dst_layout, dst_is_storage) = {
                let textures_read = scope.textures().read_unpoisoned();
                let ts = textures_read
                    .entries
                    .get(dst)
                    .context("CopyRenderTarget: dst texture not found")?;
                let owned = (ts.resource.clone(), ts.last_layout.get(), ts.is_storage);
                drop(textures_read);
                owned
            };

            validate_copy_resource_compatible(&src_res, &dst_res, "CopyRenderTarget")?;
            let (dst_sync_before, dst_access_before, dst_layout_before) =
                texture_barrier_state_for_layout(dst_layout, ctx.on_direct_queue);

            let mut pre_barriers = vec![
                barriers::texture_barrier_full(
                    &src_res,
                    src_sync_before,
                    D3D12_BARRIER_SYNC_COPY,
                    src_access_before,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    src_layout_before,
                    D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                ),
                barriers::texture_barrier_full(
                    &dst_res,
                    dst_sync_before,
                    D3D12_BARRIER_SYNC_COPY,
                    dst_access_before,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    dst_layout_before,
                    D3D12_BARRIER_LAYOUT_COPY_DEST,
                ),
            ];
            unsafe { barriers::barrier_textures(cl7, &pre_barriers) };
            unsafe { barriers::drop_texture_barriers(&mut pre_barriers) };

            unsafe { cl.CopyResource(&dst_res, &src_res) };

            let dst_post_state = if dst_is_storage {
                (
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    texture_post_copy_layout(true, ctx.on_direct_queue),
                )
            } else {
                (
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    texture_post_copy_layout(false, ctx.on_direct_queue),
                )
            };
            let mut post_barriers = Vec::with_capacity(2);
            post_barriers.push(barriers::texture_barrier_full(
                &src_res,
                D3D12_BARRIER_SYNC_COPY,
                src_sync_before,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                src_access_before,
                D3D12_BARRIER_LAYOUT_COPY_SOURCE,
                src_layout_before,
            ));
            post_barriers.push(barriers::texture_barrier_full(
                &dst_res,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                dst_post_state.0,
                D3D12_BARRIER_LAYOUT_COPY_DEST,
                dst_post_state.1,
            ));
            unsafe { barriers::barrier_textures(cl7, &post_barriers) };
            unsafe { barriers::drop_texture_barriers(&mut post_barriers) };

            {
                let mut textures_write = scope.textures().write_unpoisoned();
                if let Some(ts) = textures_write.entries.get_mut(dst) {
                    ts.last_layout.set(dst_post_state.1);
                }
            }
        }
        GpuCommand::BuildAccelerationStructure(build) => {
            super::super::accel::record_build_list(
                scope,
                cl,
                cl7,
                build,
                &mut ctx.rt_geom_descs,
                &mut ctx.pending_deletions,
            )?;
        }
        GpuCommand::SetRayTracingPipeline(handle) => {
            ctx.current_compute_pipeline = None;
            ctx.current_rt = Some(*handle);
            let rt_read = scope.rt_pipelines().read_unpoisoned();
            if let Some(pipeline_state) = rt_read.entries.get(handle) {
                unsafe {
                    cl.SetComputeRootSignature(&pipeline_state.root_signature);
                }
            }
        }
        GpuCommand::TraceRays {
            width,
            height,
            depth,
            ..
        } => {
            let rt_read = scope.rt_pipelines().read_unpoisoned();
            if let Some(h) = ctx.current_rt
                && let Some(ps) = rt_read.entries.get(&h)
            {
                let cl4: ID3D12GraphicsCommandList4 = cl
                    .cast()
                    .context("DispatchRays requires ID3D12GraphicsCommandList4")?;
                super::super::rt_pipeline::dispatch_rays(&cl4, ps, *width, *height, *depth);
            }
        }
        _ => {}
    }
    Ok(())
}

fn copy_render_target_depth(
    scope: &Dx12SubmitScope<'_>,
    ctx: &CmdCtx<'_>,
    (src, dst): (RenderTargetHandle, BufferHandle),
) -> Result<()> {
    let _tz = tracy_zone!("dx12.copy_render_target_depth");
    // Depth-stencil layouts cannot transition on a compute queue;
    // `is_device_queue_command` routes this submit to the direct queue.
    anyhow::ensure!(
        ctx.on_direct_queue,
        "CopyRenderTargetDepth: must record on the direct queue"
    );
    let render_targets = scope.render_targets().read_unpoisoned();
    let target = render_targets
        .entries
        .get(&src)
        .context("CopyRenderTargetDepth: src render target not found")?;
    let depth = target
        .depth_texture
        .clone()
        .context("CopyRenderTargetDepth: render target has no depth")?;
    let (width, height, resting) = (target.width, target.height, target.depth_layout());
    drop(render_targets);
    let (buffer_resource, dst_is_storage) = depth_copy_dst(scope, dst, width, height)?;
    let (cl, cl7) = (ctx.command_list, ctx.command_list7);
    let (rest_sync, rest_access, rest_layout) = texture_barrier_state_for_layout(resting, true);

    let mut to_source = [barriers::texture_barrier_full(
        &depth,
        rest_sync,
        D3D12_BARRIER_SYNC_COPY,
        rest_access,
        D3D12_BARRIER_ACCESS_COPY_SOURCE,
        rest_layout,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE,
    )];
    // SAFETY: `depth` は COM クローンで、この関数の間生存する。
    unsafe {
        barriers::barrier_textures(cl7, &to_source);
        barriers::drop_texture_barriers(&mut to_source);
    }
    record_depth_dst_barrier(cl7, &buffer_resource, dst_is_storage, true);

    // SAFETY: 借用した COM ポインタは参照カウントを増やさず、呼び出しの間だけ使う。
    let src_location = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&depth) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    let dst_location = D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(&buffer_resource) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    Width: width,
                    Height: height,
                    Depth: 1,
                    RowPitch: crate::types::depth_row_bytes(width),
                },
            },
        },
    };
    // SAFETY: 深度は全体をコピーし、バッファの大きさは上で検査済み。
    unsafe {
        cl.CopyTextureRegion(
            &raw const dst_location,
            0,
            0,
            0,
            &raw const src_location,
            None,
        );
    }

    record_depth_dst_barrier(cl7, &buffer_resource, dst_is_storage, false);
    let mut back = [barriers::texture_barrier_full(
        &depth,
        D3D12_BARRIER_SYNC_COPY,
        rest_sync,
        D3D12_BARRIER_ACCESS_COPY_SOURCE,
        rest_access,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE,
        rest_layout,
    )];
    // SAFETY: 上の遷移と同じ資源を元の配置へ戻す。
    unsafe {
        barriers::barrier_textures(cl7, &back);
        barriers::drop_texture_barriers(&mut back);
    }
    Ok(())
}

/// Validates the depth-copy destination: upload-heap buffers cannot be copy
/// destinations; readback destinations take no barrier, storage ones do.
fn depth_copy_dst(
    scope: &Dx12SubmitScope<'_>,
    dst: BufferHandle,
    width: u32,
    height: u32,
) -> Result<(super::ID3D12Resource, bool)> {
    let buffers = scope.buffers().read_unpoisoned();
    let buf = buffers
        .entries
        .get(&dst)
        .context("CopyRenderTargetDepth: dst buffer not found")?;
    anyhow::ensure!(
        !buf.is_upload_heap(),
        "CopyRenderTargetDepth: dst is on the upload heap and cannot be a copy destination"
    );
    let needed = u64::from(crate::types::depth_row_bytes(width)) * u64::from(height);
    anyhow::ensure!(
        buf.size >= needed,
        "CopyRenderTargetDepth: dst buffer {} bytes, need {needed}",
        buf.size
    );
    let owned = (buf.resource.clone(), buf.is_storage());
    drop(buffers);
    Ok(owned)
}

/// Storage destinations transition to `COPY_DEST` and back; readback
/// destinations stay in `COPY_DEST` and take no barrier.
fn record_depth_dst_barrier(
    cl7: &super::ID3D12GraphicsCommandList7,
    resource: &super::ID3D12Resource,
    is_storage: bool,
    pre: bool,
) {
    if !is_storage {
        return;
    }
    let mut barrier = [if pre {
        barriers::buffer_barrier_full(
            resource,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_COPY_DEST,
        )
    } else {
        buffer_copy_post_barrier(resource, D3D12_BARRIER_ACCESS_COPY_DEST, true, true)
    }];
    unsafe {
        barriers::barrier_buffers(cl7, &barrier);
        barriers::drop_buffer_barriers(&mut barrier);
    }
}
