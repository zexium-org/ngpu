use super::{
    BarrierResource, CmdCtx, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY,
    D3D12_BUFFER_BARRIER, D3D12_RANGE, D3D12_TEXTURE_BARRIER, DeviceHandle, Dx12SubmitScope,
    GpuCommand, Result, barriers, buffer_copy_post_barrier, dedupe_resource_barriers, stage_marker,
    texture_barrier_state_for_layout, texture_barrier_state_for_usage, tracy_zone,
    union_before_state, usage_to_dx12_access_for_buffer, usage_to_dx12_sync,
};
use crate::sync::RwLockExt as _;
use anyhow::Context as _;

#[expect(clippy::too_many_lines)]
pub(in crate::backend::dx12) fn record_barrier_command(
    scope: &Dx12SubmitScope<'_>,
    device_handle: DeviceHandle,
    _ctx_handle: super::super::ContextHandle,
    ctx: &mut CmdCtx<'_>,
    cmd: &GpuCommand,
) -> Result<()> {
    let cl = ctx.command_list;
    let cl7 = ctx.command_list7;
    match cmd {
        GpuCommand::ResourceBarrier(requested) => {
            let _tz = tracy_zone!("dx12.resource_barrier");

            let merged = dedupe_resource_barriers(requested);
            let mut buf_barriers: Vec<D3D12_BUFFER_BARRIER> = Vec::new();
            let mut tex_barriers: Vec<D3D12_TEXTURE_BARRIER> = Vec::new();
            for barrier in &merged {
                match barrier.resource {
                    BarrierResource::Buffer(handle) => {
                        buf_barriers.extend(
                            scope
                                .buffers()
                                .read_unpoisoned()
                                .entries
                                .get(&handle)
                                .map(|bs| {
                                    barriers::buffer_barrier_full(
                                        &bs.resource,
                                        usage_to_dx12_sync(barrier.before, ctx.on_direct_queue),
                                        usage_to_dx12_sync(barrier.after, ctx.on_direct_queue),
                                        usage_to_dx12_access_for_buffer(
                                            barrier.before,
                                            bs.is_storage(),
                                            ctx.on_direct_queue,
                                        ),
                                        usage_to_dx12_access_for_buffer(
                                            barrier.after,
                                            bs.is_storage(),
                                            ctx.on_direct_queue,
                                        ),
                                    )
                                }),
                        );
                    }
                    BarrierResource::Texture(handle) => {
                        if let Some(ts) =
                            scope.textures().write_unpoisoned().entries.get_mut(&handle)
                        {
                            let (sync_after, access_after, layout_after) =
                                texture_barrier_state_for_usage(
                                    barrier.after,
                                    ts.is_storage,
                                    ctx.on_direct_queue,
                                );
                            let declared_before = texture_barrier_state_for_usage(
                                barrier.before,
                                ts.is_storage,
                                ctx.on_direct_queue,
                            );
                            let tracked_before = texture_barrier_state_for_layout(
                                ts.last_layout.get(),
                                ctx.on_direct_queue,
                            );
                            let (sync_before, access_before) = union_before_state(
                                (declared_before.0, declared_before.1),
                                (tracked_before.0, tracked_before.1),
                                tracked_before.2,
                            );
                            tex_barriers.push(barriers::texture_barrier_full(
                                &ts.resource,
                                sync_before,
                                sync_after,
                                access_before,
                                access_after,
                                tracked_before.2,
                                layout_after,
                            ));
                            ts.last_layout.set(layout_after);
                        }
                    }
                    // No public stream carries this yet; the render pass transitions depth.
                    BarrierResource::DepthAttachment(_) => {}
                }
            }

            stage_marker(|| {
                format!(
                    "barrier buffers={} textures={} direct_queue={}",
                    buf_barriers.len(),
                    tex_barriers.len(),
                    ctx.on_direct_queue
                )
            });
            unsafe { barriers::barrier_groups(cl7, &buf_barriers, &tex_barriers) };
            unsafe { barriers::drop_buffer_barriers(&mut buf_barriers) };
            unsafe { barriers::drop_texture_barriers(&mut tex_barriers) };
        }
        GpuCommand::ClearBuffer {
            buffer,
            offset,
            size,
        } => {
            let _tz = tracy_zone!("dx12.clear_buffer");
            let buffers_read = scope.buffers().read_unpoisoned();
            let buf_state = buffers_read
                .entries
                .get(buffer)
                .context("ClearBuffer: invalid buffer handle")?;
            let clear_size = if *size == 0 {
                buf_state.size.saturating_sub(*offset)
            } else {
                *size
            };
            anyhow::ensure!(
                !buf_state.is_withdraw_staging(),
                "ClearBuffer: buffer is on the readback heap"
            );
            if clear_size > 0 {
                if buf_state.is_storage() {
                    let logical_device = scope
                        .devices()
                        .get(&device_handle)
                        .context("ClearBuffer: invalid device")?;
                    let zero = logical_device.zero_buffer.clone();
                    let zero_width = unsafe { zero.GetDesc().Width }.max(1);
                    let buf_resource = buf_state.resource.clone();
                    let mut b_to_copy = [barriers::buffer_barrier_full(
                        &buf_resource,
                        D3D12_BARRIER_SYNC_ALL,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_ACCESS_COMMON,
                        D3D12_BARRIER_ACCESS_COPY_DEST,
                    )];
                    unsafe {
                        barriers::barrier_buffers(cl7, &b_to_copy);
                        barriers::drop_buffer_barriers(&mut b_to_copy);
                    }
                    let mut cleared = 0u64;
                    while cleared < clear_size {
                        let this_chunk = (clear_size - cleared).min(zero_width);
                        unsafe {
                            cl.CopyBufferRegion(
                                &buf_resource,
                                *offset + cleared,
                                &zero,
                                0,
                                this_chunk,
                            );
                        }
                        cleared += this_chunk;
                    }
                    // Post-barrier: cleared contents visible to broad subsequent use.
                    let mut b_post = [buffer_copy_post_barrier(
                        &buf_resource,
                        D3D12_BARRIER_ACCESS_COPY_DEST,
                        true,
                        ctx.on_direct_queue,
                    )];
                    unsafe {
                        barriers::barrier_buffers(cl7, &b_post);
                        barriers::drop_buffer_barriers(&mut b_post);
                    }
                } else {
                    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
                    let no_read = D3D12_RANGE { Begin: 0, End: 0 };
                    unsafe {
                        buf_state
                            .resource
                            .Map(0, Some(&raw const no_read), Some(&raw mut mapped))
                    }
                    .context("ClearBuffer: failed to map buffer")?;
                    unsafe {
                        std::ptr::write_bytes(
                            mapped.cast::<u8>().add(usize::try_from(*offset)?),
                            0,
                            usize::try_from(clear_size)?,
                        );
                    }
                    let written = D3D12_RANGE {
                        Begin: usize::try_from(*offset)?,
                        End: usize::try_from(*offset + clear_size)?,
                    };
                    unsafe { buf_state.resource.Unmap(0, Some(&raw const written)) };
                }
            }
            drop(buffers_read);
        }
        GpuCommand::WriteBuffer {
            buffer: buf_handle,
            offset,
            data,
        } => {
            let _tz = tracy_zone!("dx12.write_buffer");
            let (is_storage, resource) = {
                let buffers_read = scope.buffers().read_unpoisoned();
                let buf_state = buffers_read
                    .entries
                    .get(buf_handle)
                    .context("WriteBuffer: invalid buffer handle")?;
                anyhow::ensure!(
                    !buf_state.is_withdraw_staging(),
                    "WriteBuffer: buffer is on the readback heap"
                );
                let owned = (buf_state.is_storage(), buf_state.resource.clone());
                drop(buffers_read);
                owned
            };
            if is_storage {
                let belt_entry = ctx
                    .belt_slices
                    .get(ctx.belt_idx)
                    .context("WriteBuffer: belt slice missing (internal)")?;
                ctx.belt_idx += 1;
                let upload_src = belt_entry.0.clone();
                let upload_off = belt_entry.1;

                // The backend does not track a buffer's current access:
                // a fresh storage buffer rests in COMMON, and prior use
                // may have been SRV/copy/indirect. Asserting UAV as
                // AccessBefore is a state mismatch strict drivers reject
                // at Close (Madoka first frame, encoder upload batching);
                // COMMON is the honest wildcard, as in clear_buffer and
                // the synchronous upload path.
                let mut b_to_copy = [barriers::buffer_barrier_full(
                    &resource,
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_ACCESS_COMMON,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                )];
                unsafe {
                    barriers::barrier_buffers(cl7, &b_to_copy);
                    barriers::drop_buffer_barriers(&mut b_to_copy);
                    cl.CopyBufferRegion(
                        &resource,
                        *offset,
                        &upload_src,
                        upload_off,
                        data.len() as u64,
                    );
                }
                let mut b_post = [buffer_copy_post_barrier(
                    &resource,
                    D3D12_BARRIER_ACCESS_COPY_DEST,
                    true,
                    ctx.on_direct_queue,
                )];
                unsafe {
                    barriers::barrier_buffers(cl7, &b_post);
                    barriers::drop_buffer_barriers(&mut b_post);
                }
            } else {
                let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
                let no_read = D3D12_RANGE { Begin: 0, End: 0 };
                unsafe { resource.Map(0, Some(&raw const no_read), Some(&raw mut mapped)) }
                    .context("WriteBuffer: map failed")?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        mapped.cast::<u8>().add(usize::try_from(*offset)?),
                        data.len(),
                    );
                }
                let written_range = D3D12_RANGE {
                    Begin: usize::try_from(*offset)?,
                    End: usize::try_from(*offset)? + data.len(),
                };
                unsafe { resource.Unmap(0, Some(&raw const written_range)) };
            }
        }
        GpuCommand::WriteTexture { .. }
        | GpuCommand::WriteTextureRegion { .. }
        | GpuCommand::CopyBufferToTexture { .. } => {
            let _tz = tracy_zone!("dx12.write_texture");
            let upload = ctx
                .staged_texture_uploads
                .get(ctx.texture_upload_idx)
                .context("WriteTexture: staged upload missing (internal)")?;
            ctx.texture_upload_idx += 1;
            super::super::texture::record_staged_texture_upload(
                cl,
                cl7,
                &mut scope.textures().write_unpoisoned().entries,
                upload,
                ctx.on_direct_queue,
            )?;
        }
        _ => {}
    }
    Ok(())
}
