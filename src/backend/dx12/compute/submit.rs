use super::{
    CmdCtx, ContextHandle, D3D12_QUERY_TYPE_TIMESTAMP, Dx12GpuProfileResources, Dx12State,
    Dx12SubmitScope, GpuCommand, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7,
    ID3D12Resource, Result, StagingFinish, SubmitFinish, SubmitSync, TimelineValue,
    acquire_allocator_slot, acquire_device_direct_slot, barriers,
    collect_bindless_slots_from_gpu_commands, compute_submit_tail_barrier,
    dx12_collect_dispatch_labels, dx12_try_create_gpu_profile, execute_signal_and_finish,
    execute_signal_and_finish_device, record_gpu_command, release_device_direct_slot,
    scope_from_state, tracy_zone,
};
use crate::sync::MutexExt as _;
use crate::sync::RwLockExt as _;
use anyhow::Context as _;
use windows::core::Interface as _;

pub(in crate::backend::dx12) const fn is_device_queue_command(command: &GpuCommand) -> bool {
    matches!(
        command,
        GpuCommand::SetRayTracingPipeline(_)
            | GpuCommand::TraceRays { .. }
            | GpuCommand::BuildAccelerationStructure(_)
            // Depth-stencil layouts cannot transition on a compute queue.
            | GpuCommand::CopyRenderTargetDepth { .. }
    )
}

pub(in crate::backend::dx12) fn acquire_submit_slot(
    scope: &Dx12SubmitScope<'_>,
    route_device: bool,
) -> Result<(ID3D12GraphicsCommandList, usize, bool)> {
    let _tz = tracy_zone!("dx12.submit.acquire_allocator");
    let (list, slot_idx) = if route_device {
        acquire_device_direct_slot(scope)?
    } else {
        acquire_allocator_slot(scope)?
    };
    Ok((list, slot_idx, route_device))
}

pub(in crate::backend::dx12) const fn is_upload_command(command: &GpuCommand) -> bool {
    matches!(
        command,
        GpuCommand::WriteBuffer { .. }
            | GpuCommand::WriteTexture { .. }
            | GpuCommand::WriteTextureRegion { .. }
            | GpuCommand::CopyBufferToTexture { .. }
    )
}

/// Record initial DISCARD transitions for placed textures created
/// since the last submission. Creation used to submit + wait per
/// texture; now the discard rides this submission's prologue, before
/// any command that could touch the texture (declared reads derive
/// no barrier for fresh resources, so this is the only guarantee
/// for read-first use). Entries stay listed until a later prologue
/// observes a non-UNDEFINED layout, so a submission that never ran
/// re-claims next time. UAV targets take the queue-specific layout
/// variant, matching later derived barriers on this list.
pub(in super::super) fn claim_pending_texture_inits(
    scope: &Dx12SubmitScope<'_>,
    command_list7: &ID3D12GraphicsCommandList7,
    on_device_queue: bool,
) {
    claim_pending_texture_inits_for_device(
        scope.ld(),
        scope.textures(),
        command_list7,
        on_device_queue,
    );
}

/// Scope-independent form of [`claim_pending_texture_inits`] for
/// recording paths that have no submit scope (the synchronous staged
/// upload in `texture::upload_record`, which otherwise records its
/// copy barriers against a still-UNDEFINED layout).
pub(in super::super) fn claim_pending_texture_inits_for_device(
    logical_device: &super::super::types::LogicalDevice,
    textures: &super::super::types::SharedTextureTable,
    command_list7: &ID3D12GraphicsCommandList7,
    on_device_queue: bool,
) {
    let mut pending = logical_device.pending_texture_inits.lock_unpoisoned();
    if pending.is_empty() {
        return;
    }
    let textures = textures.read_unpoisoned();
    let mut batch = Vec::new();
    pending.retain(|(handle, target)| {
        let Some(state) = textures.entries.get(handle) else {
            return false;
        };
        if state.last_layout.get() != super::D3D12_BARRIER_LAYOUT_UNDEFINED {
            return false;
        }
        let layout_after = if *target == super::D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS {
            super::super::storage_uav_layout(on_device_queue)
        } else {
            *target
        };
        batch.push(barriers::texture_barrier_discard(
            &state.resource,
            layout_after,
        ));
        state.last_layout.set(layout_after);
        true
    });
    drop(textures);
    drop(pending);
    if !batch.is_empty() {
        unsafe {
            barriers::barrier_textures(command_list7, &batch);
            barriers::drop_texture_barriers(&mut batch);
        }
    }
}

pub(in crate::backend::dx12) fn reclaim_staging(scope: &Dx12SubmitScope<'_>) {
    // Entries retire on this context's fence (both submit routes signal
    // it); another context's larger completed value says nothing about
    // this context's copies.
    let completed = unsafe { scope.ctx_fence.GetCompletedValue() };
    let mut sc = scope.sc.lock_unpoisoned();
    sc.staging_belt.reclaim(&scope.ctx_fence);
    sc.texture_staging_pool.reclaim(completed);
}

#[derive(Default)]
pub(in crate::backend::dx12) struct UploadPrepass {
    pub(in crate::backend::dx12) belt_slices: Vec<(ID3D12Resource, u64)>,
    pub(in crate::backend::dx12) texture_uploads: Vec<super::super::texture::StagedTextureUpload>,
}

impl UploadPrepass {
    fn stage(
        &mut self,
        scope: &Dx12SubmitScope<'_>,
        pool: &mut super::super::staging::TextureStagingPool,
        command: &GpuCommand,
    ) -> Result<()> {
        match command {
            GpuCommand::WriteBuffer {
                buffer: buf_handle,
                data,
                ..
            } => {
                let (is_storage, buf_dev) = {
                    let buffers_read = scope.buffers().read_unpoisoned();
                    let buf = buffers_read
                        .entries
                        .get(buf_handle)
                        .context("WriteBuffer pre-pass: invalid handle")?;
                    let owned = (buf.is_storage(), buf.device_handle);
                    drop(buffers_read);
                    owned
                };
                if is_storage {
                    let ld = scope
                        .devices()
                        .get(&buf_dev)
                        .context("WriteBuffer pre-pass: device missing")?;
                    let slice = scope.sc.lock_unpoisoned().staging_belt.write(ld, data)?;
                    self.belt_slices.push(slice);
                }
            }
            GpuCommand::WriteTexture {
                texture,
                data,
                width,
                height,
            } => {
                self.texture_uploads
                    .push(super::super::texture::stage_texture_upload_full(
                        scope.devices(),
                        &scope.textures().read_unpoisoned().entries,
                        pool,
                        *texture,
                        data.as_ref(),
                        *width,
                        *height,
                    )?);
            }
            GpuCommand::WriteTextureRegion {
                texture,
                region,
                data,
            } => {
                self.texture_uploads
                    .push(super::super::texture::stage_texture_upload_region(
                        scope.devices(),
                        &scope.textures().read_unpoisoned().entries,
                        pool,
                        super::super::texture::TextureUploadRegion {
                            texture_handle: *texture,
                            mip_level: region.mip_level,
                            x: region.x,
                            y: region.y,
                            width: region.width,
                            height: region.height,
                            data: data.as_ref(),
                        },
                    )?);
            }
            GpuCommand::CopyBufferToTexture {
                src,
                src_offset,
                src_row_pitch,
                dst,
                region,
            } => {
                self.texture_uploads.push(
                    super::super::texture::stage_copy_buffer_to_texture_upload(
                        scope.devices(),
                        &scope.textures().read_unpoisoned().entries,
                        &scope.buffers().read_unpoisoned().entries,
                        pool,
                        super::super::texture::BufferToTextureCopy {
                            src: *src,
                            src_offset: *src_offset,
                            src_row_pitch: *src_row_pitch,
                            dst: *dst,
                            region: *region,
                        },
                    )?,
                );
            }
            _ => {}
        }
        Ok(())
    }
}

pub(in crate::backend::dx12) fn stage_uploads<'a>(
    scope: &Dx12SubmitScope<'_>,
    commands: impl Iterator<Item = &'a GpuCommand>,
) -> Result<UploadPrepass> {
    let mut pool = std::mem::replace(
        &mut scope.sc.lock_unpoisoned().texture_staging_pool,
        // Empty placeholder while the real pool is checked out.
        super::super::staging::TextureStagingPool::new(0),
    );
    let _tz = tracy_zone!("dx12.submit.upload_prepass");
    let mut prepass = UploadPrepass::default();
    for command in commands {
        prepass.stage(scope, &mut pool, command)?;
    }
    scope.sc.lock_unpoisoned().texture_staging_pool = pool;
    Ok(prepass)
}

pub(in crate::backend::dx12) fn begin_gpu_profile(
    scope: &Dx12SubmitScope<'_>,
    command_list: &ID3D12GraphicsCommandList,
    (dispatch_count, dispatch_labels): (usize, Vec<Option<std::sync::Arc<str>>>),
) -> Option<Dx12GpuProfileResources> {
    let _tz = tracy_zone!("dx12.submit.gpu_profile_setup");
    let logical_device = scope.ld();
    let prof = dx12_try_create_gpu_profile(&logical_device.device, dispatch_count, dispatch_labels)
        .unwrap_or_else(|e| {
            tracing::warn!("NGPU_GPU_PROFILE: DX12 timestamp heap creation failed: {e}");
            None
        });
    unsafe {
        command_list.SetDescriptorHeaps(&[
            Some(logical_device.cbv_srv_uav_heap.clone()),
            Some(logical_device.sampler_heap.clone()),
        ]);
    }
    if let Some(p) = &prof {
        unsafe { command_list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0) };
    }
    prof
}

pub(in crate::backend::dx12) fn end_gpu_profile(
    command_list: &ID3D12GraphicsCommandList,
    profile: Option<&Dx12GpuProfileResources>,
) {
    let Some(prof) = profile else {
        return;
    };
    unsafe {
        command_list.EndQuery(&prof.heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
        command_list.ResolveQueryData(
            &prof.heap,
            D3D12_QUERY_TYPE_TIMESTAMP,
            0,
            prof.query_count,
            &prof.readback,
            0,
        );
    }
}

pub(in crate::backend::dx12) fn finish_submission(
    scope: &Dx12SubmitScope<'_>,
    command_list: &ID3D12GraphicsCommandList,
    gpu_profile: Option<Dx12GpuProfileResources>,
    device_owner_missing_msg: Option<&'static str>,
    finish: SubmitFinish,
    staging: StagingFinish,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    if super::super::rt_trace_enabled() {
        eprintln!(
            "[ngpu dx12 rt] submit route={} pending_deletions={}",
            if device_owner_missing_msg.is_some() {
                "direct"
            } else {
                "compute"
            },
            finish.pending_deletions.len()
        );
    }
    let Some(msg) = device_owner_missing_msg else {
        return execute_signal_and_finish(scope, command_list, gpu_profile, finish, staging, sync);
    };
    let stamp_ctx = scope.device_owner.context(msg)?;
    execute_signal_and_finish_device(
        scope,
        command_list,
        gpu_profile,
        finish,
        staging,
        stamp_ctx,
        sync,
    )
}

pub(in crate::backend::dx12) fn submit_with_scope(
    scope: &Dx12SubmitScope<'_>,
    ctx: ContextHandle,
    mut commands: Vec<GpuCommand>,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    crate::frame_table::lower_gpu_commands(&mut commands);
    let _tz = tracy_zone!("dx12.submit");
    let route_device = commands.iter().any(is_device_queue_command);
    let (command_list, slot_idx, on_device_queue) = acquire_submit_slot(scope, route_device)?;
    let result = submit_with_slot(
        scope,
        ctx,
        &commands,
        sync,
        &command_list,
        slot_idx,
        on_device_queue,
    );
    if result.is_err() {
        // Recording failed before submission, or the finish path already
        // released the slot; clearing again is a no-op in the latter case.
        if on_device_queue {
            release_device_direct_slot(scope, slot_idx, None);
        } else if let Some(slot) = scope
            .sc
            .lock_unpoisoned()
            .compute_allocator_pool
            .get_mut(slot_idx)
        {
            slot.in_recording = false;
        }
    }
    result
}

fn submit_with_slot(
    scope: &Dx12SubmitScope<'_>,
    ctx: ContextHandle,
    commands: &[GpuCommand],
    sync: Option<&SubmitSync>,
    command_list: &ID3D12GraphicsCommandList,
    slot_idx: usize,
    on_device_queue: bool,
) -> Result<TimelineValue> {
    let device_handle = scope.device_handle;
    let has_upload = commands.iter().any(is_upload_command);
    if has_upload {
        let _tz_reclaim = tracy_zone!("dx12.submit.staging_reclaim");
        reclaim_staging(scope);
    }

    let command_list7: ID3D12GraphicsCommandList7 = command_list
        .cast()
        .context("ID3D12GraphicsCommandList7 required")?;

    let uploads = if has_upload {
        stage_uploads(scope, commands.iter())?
    } else {
        UploadPrepass::default()
    };

    let mut dx_gpu_profile =
        begin_gpu_profile(scope, command_list, dx12_collect_dispatch_labels(commands));

    claim_pending_texture_inits(scope, &command_list7, on_device_queue);

    let mut row_guard = super::super::frame_table::RowReservation::new(scope.frame_table());
    let (belt_idx_final, pending_deletions, frame_table_rows, _rt_geom_keep) = {
        let _tz_cmds = tracy_zone!("dx12.submit.record_commands");
        let mut cmd_ctx = CmdCtx::new(
            command_list,
            &command_list7,
            on_device_queue,
            &uploads,
            &mut dx_gpu_profile,
        );
        for cmd in commands {
            record_gpu_command(scope, device_handle, ctx, &mut cmd_ctx, cmd)?;
            for row in cmd_ctx.frame_table_rows.drain(..) {
                row_guard.add(row);
            }
        }
        debug_assert_eq!(
            cmd_ctx.texture_upload_idx,
            uploads.texture_uploads.len(),
            "WriteTexture command count mismatch vs staging pre-pass"
        );
        (
            cmd_ctx.belt_idx,
            cmd_ctx.pending_deletions,
            row_guard.take_rows(),
            cmd_ctx.rt_geom_descs,
        )
    };

    let tail = compute_submit_tail_barrier(on_device_queue);
    unsafe { barriers::barrier_globals(&command_list7, &[tail]) };

    end_gpu_profile(command_list, dx_gpu_profile.as_ref());

    let used_slots = collect_bindless_slots_from_gpu_commands(scope, commands);
    let tv = finish_submission(
        scope,
        command_list,
        dx_gpu_profile.take(),
        on_device_queue.then_some("device owner handle missing for DXR DispatchRays"),
        SubmitFinish {
            ctx,
            device_handle,
            slot_idx,
            used_slots,
            frame_table_rows,
            pending_deletions,
        },
        StagingFinish {
            texture_uploads: uploads.texture_uploads,
            belt_slices_len: uploads.belt_slices.len(),
            belt_idx: belt_idx_final,
        },
        sync,
    )?;
    Ok(tv)
}

pub(in crate::backend::dx12) fn submit(
    state: &Dx12State,
    ctx: ContextHandle,
    commands: Vec<GpuCommand>,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let scope = scope_from_state(state, ctx)?;
    submit_with_scope(&scope, ctx, commands, sync)
}
