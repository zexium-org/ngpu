use super::{
    CmdCtx, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD, D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RANGE,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_UNKNOWN,
    DXGI_SAMPLE_DESC, DeviceHandle, Dx12SubmitScope, GpuCommand, ID3D12Resource, Result, barriers,
    buffer_stride_for_bindless_index, saturating_u32, shared, stage_marker, tracy_zone, types,
};
use crate::sync::RwLockExt as _;
use anyhow::Context as _;

#[expect(clippy::too_many_lines)]
pub(in crate::backend::dx12) fn record_pipeline_command(
    scope: &Dx12SubmitScope<'_>,
    device_handle: DeviceHandle,
    ctx_handle: super::super::ContextHandle,
    ctx: &mut CmdCtx<'_>,
    cmd: &GpuCommand,
) -> Result<()> {
    let cl = ctx.command_list;
    let cl7 = ctx.command_list7;
    match cmd {
        GpuCommand::FrameTableStaging { data } => {
            let row = super::super::frame_table::record_prologue(
                scope.contexts(),
                ctx_handle,
                scope.frame_table(),
                super::super::frame_table::RowDeps {
                    device_handle,
                    ld: scope.ld(),
                    buffers: scope.buffers(),
                },
                cl7,
                data,
            )?;
            ctx.frame_table_rows.push(row.index);
            ctx.frame_table_slot = Some(row.table_slot);
        }
        GpuCommand::SetPipeline(handle) => {
            let _tz = tracy_zone!("dx12.set_pipeline");

            ctx.current_compute_pipeline = Some(*handle);
            ctx.current_rt = None;

            {
                let compute_pipelines_read = scope.compute_pipelines().read_unpoisoned();
                if let Some(pipeline_state) = compute_pipelines_read.entries.get(handle) {
                    unsafe {
                        cl.SetComputeRootSignature(&pipeline_state.root_signature);
                        cl.SetPipelineState(&pipeline_state.pipeline_state);
                    }
                }
            }
        }
        GpuCommand::BindResourcesRaw {
            indices: raw_indices,
            user: raw_user,
            frame_table_base,
        } => {
            let pipelines_read = scope.compute_pipelines().read_unpoisoned();
            let rt_read = scope.rt_pipelines().read_unpoisoned();
            if let Some(pipeline) = ctx
                .current_compute_pipeline
                .and_then(|h| pipelines_read.entries.get(&h))
            {
                crate::backend::with_layout_validation(scope.record.validation, || {
                    crate::backend::validate_raw_binding_strides(
                        raw_indices,
                        &pipeline.push_constant_categories,
                        &pipeline.binding_element_strides,
                        |idx, cat| {
                            buffer_stride_for_bindless_index(
                                &scope.buffers().read_unpoisoned().entries,
                                device_handle,
                                idx,
                                cat,
                            )
                        },
                        &pipeline.shader_debug_name,
                    )?;
                    crate::backend::validate_bindless_slot_kinds(
                        raw_indices,
                        &pipeline.push_constant_slot_kinds,
                        |idx| {
                            super::super::buffer::bindless_slot_kind_for_index(
                                &scope.buffers().read_unpoisoned().entries,
                                device_handle,
                                idx,
                            )
                        },
                        &pipeline.shader_debug_name,
                    )
                })?;
            } else if let Some(pipeline) = ctx.current_rt.and_then(|h| rt_read.entries.get(&h)) {
                crate::backend::with_layout_validation(scope.record.validation, || {
                    crate::backend::validate_raw_binding_strides(
                        raw_indices,
                        &pipeline.push_constant_categories,
                        &pipeline.binding_element_strides,
                        |idx, cat| {
                            buffer_stride_for_bindless_index(
                                &scope.buffers().read_unpoisoned().entries,
                                device_handle,
                                idx,
                                cat,
                            )
                        },
                        &pipeline.shader_debug_name,
                    )?;
                    crate::backend::validate_bindless_slot_kinds(
                        raw_indices,
                        &pipeline.push_constant_slot_kinds,
                        |idx| {
                            super::super::buffer::bindless_slot_kind_for_index(
                                &scope.buffers().read_unpoisoned().entries,
                                device_handle,
                                idx,
                            )
                        },
                        &pipeline.shader_debug_name,
                    )
                })?;
            }
            let mut layout = types::PushLayout::default();
            shared::fill_frame_table_dispatch(&mut layout, *frame_table_base, raw_user);
            shared::set_frame_table_slots(&mut layout, ctx.frame_table_slot.unwrap_or(0));
            unsafe {
                cl.SetComputeRoot32BitConstants(
                    0,
                    saturating_u32(types::TOTAL_PUSH_BYTES / 4),
                    (&raw const layout).cast::<std::ffi::c_void>(),
                    0,
                );
            }
        }
        GpuCommand::Dispatch {
            label,
            workgroups_x,
            workgroups_y,
            workgroups_z,
        } => {
            let _tz = tracy_zone!("dx12.dispatch");
            stage_marker(|| {
                format!(
                    "dispatch label={label:?} workgroups=({workgroups_x}, {workgroups_y}, \
                     {workgroups_z}) direct_queue={}",
                    ctx.on_direct_queue
                )
            });
            if let Some(prof) = ctx.gpu_profile {
                let base = 2u32 + ctx.dispatch_idx * 2;
                unsafe { cl.EndQuery(&prof.heap, D3D12_QUERY_TYPE_TIMESTAMP, base) };
            }
            unsafe { cl.Dispatch(*workgroups_x, *workgroups_y, *workgroups_z) };
            if let Some(prof) = ctx.gpu_profile {
                let base = 2u32 + ctx.dispatch_idx * 2;
                unsafe { cl.EndQuery(&prof.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + 1) };
            }
            ctx.dispatch_idx += 1;
        }
        GpuCommand::DispatchIndirect {
            buffer,
            offset,
            label,
        } => {
            let _tz = tracy_zone!("dx12.dispatch_indirect");
            stage_marker(|| format!("dispatch_indirect label={label:?} offset={offset}"));
            let logical_device = scope
                .devices()
                .get(&device_handle)
                .context("DispatchIndirect: invalid device")?;
            let buffers_read = scope.buffers().read_unpoisoned();
            let buf_state = buffers_read
                .entries
                .get(buffer)
                .context("DispatchIndirect: invalid buffer handle")?;
            let signature = logical_device
                .compute_dispatch_indirect_signature
                .as_ref()
                .context("DispatchIndirect: compute indirect signature not available")?;
            anyhow::ensure!(
                !buf_state.is_withdraw_staging(),
                "DispatchIndirect: argument buffer is on the readback heap"
            );
            // Upload-heap arguments rest in GENERIC_READ (which includes
            // INDIRECT_ARGUMENT) and cannot transition; declaring UAV on
            // them is debug-layer 1332. Only storage buffers barrier.
            let is_storage = buf_state.is_storage();
            if is_storage {
                let mut to_indirect = [barriers::buffer_barrier_full(
                    &buf_state.resource,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                )];
                unsafe { barriers::barrier_buffers(cl7, &to_indirect) };
                unsafe { barriers::drop_buffer_barriers(&mut to_indirect) };
            }

            if let Some(prof) = ctx.gpu_profile {
                let base = 2u32 + ctx.dispatch_idx * 2;
                unsafe { cl.EndQuery(&prof.heap, D3D12_QUERY_TYPE_TIMESTAMP, base) };
            }
            unsafe {
                cl.ExecuteIndirect(signature, 1, &buf_state.resource, *offset, None, 0);
            }
            if let Some(prof) = ctx.gpu_profile {
                let base = 2u32 + ctx.dispatch_idx * 2;
                unsafe { cl.EndQuery(&prof.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + 1) };
            }
            ctx.dispatch_idx += 1;

            if is_storage {
                let mut to_uav = [barriers::buffer_barrier_full(
                    &buf_state.resource,
                    D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                )];
                unsafe { barriers::barrier_buffers(cl7, &to_uav) };
                unsafe { barriers::drop_buffer_barriers(&mut to_uav) };
            }
            drop(buffers_read);
        }
        GpuCommand::DispatchBatch {
            label,
            arg_data,
            count,
        } => {
            let _tz = tracy_zone!("dx12.dispatch_batch");
            stage_marker(|| format!("dispatch_batch label={label:?} count={count}"));
            let logical_device = scope
                .devices()
                .get(&device_handle)
                .context("DispatchBatch: invalid device")?;

            let arg_data = {
                let mut patched = arg_data.to_vec();
                crate::backend::shared::patch_dispatch_batch_frame_table_slots(
                    &mut patched,
                    *count as usize,
                    ctx.frame_table_slot.unwrap_or(0),
                );
                patched
            };
            let arg_data = &arg_data;
            if let Some(prof) = ctx.gpu_profile {
                let base = 2u32 + ctx.dispatch_idx * 2;
                unsafe { cl.EndQuery(&prof.heap, D3D12_QUERY_TYPE_TIMESTAMP, base) };
            }

            let batch_sig = logical_device.compute_batch_dispatch_signature.clone();
            if let Some(batch_sig) = batch_sig {
                let buf_size = arg_data.len() as u64;
                let arg_buf_desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Alignment: 0,
                    Width: buf_size,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_UNKNOWN,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_NONE,
                };
                let upload_heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_UPLOAD,
                    ..Default::default()
                };
                let mut arg_resource: Option<ID3D12Resource> = None;
                unsafe {
                    logical_device.device.CreateCommittedResource(
                        &raw const upload_heap,
                        D3D12_HEAP_FLAG_NONE,
                        &raw const arg_buf_desc,
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                        None,
                        &raw mut arg_resource,
                    )
                }
                .context("DispatchBatch: failed to create arg buffer")?;
                let arg_resource = arg_resource.context("DispatchBatch: arg_resource is None")?;

                let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
                let no_read = D3D12_RANGE { Begin: 0, End: 0 };
                unsafe {
                    arg_resource
                        .Map(0, Some(&raw const no_read), Some(&raw mut mapped))
                        .context("DispatchBatch: failed to map arg buffer")?;
                    std::ptr::copy_nonoverlapping(
                        arg_data.as_ptr(),
                        mapped.cast::<u8>(),
                        arg_data.len(),
                    );
                    let written = D3D12_RANGE {
                        Begin: 0,
                        End: arg_data.len(),
                    };
                    arg_resource.Unmap(0, Some(&raw const written));
                }
                unsafe {
                    cl.ExecuteIndirect(&batch_sig, *count, &arg_resource, 0, None, 0);
                }

                ctx.pending_deletions.push(
                    super::super::types::PendingDeletion::StandaloneResource(arg_resource),
                );
            } else {
                use crate::backend::shared::{DISPATCH_BATCH_STRIDE, PushLayout};
                let stride = DISPATCH_BATCH_STRIDE;
                let push_size = std::mem::size_of::<PushLayout>();
                for i in 0..*count as usize {
                    let base = i * stride;
                    let layout_bytes = arg_data
                        .get(base..base + push_size)
                        .context("dispatch batch argument buffer truncated at push constants")?;
                    let wg_off = base + push_size;
                    let Some(&[x0, x1, x2, x3, y0, y1, y2, y3, z0, z1, z2, z3]) =
                        arg_data.get(wg_off..).and_then(<[u8]>::first_chunk::<12>)
                    else {
                        anyhow::bail!(
                            "dispatch batch argument buffer truncated at workgroup counts"
                        );
                    };
                    let wg_x = u32::from_ne_bytes([x0, x1, x2, x3]);
                    let wg_y = u32::from_ne_bytes([y0, y1, y2, y3]);
                    let wg_z = u32::from_ne_bytes([z0, z1, z2, z3]);
                    unsafe {
                        cl.SetComputeRoot32BitConstants(
                            0,
                            saturating_u32(push_size / 4),
                            layout_bytes.as_ptr().cast(),
                            0,
                        );
                        cl.Dispatch(wg_x, wg_y, wg_z);
                    }
                }
            }
            if let Some(prof) = ctx.gpu_profile {
                let base = 2u32 + ctx.dispatch_idx * 2;
                unsafe { cl.EndQuery(&prof.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + 1) };
            }
            ctx.dispatch_idx += 1;
        }
        _ => {}
    }
    Ok(())
}
