use super::super::super::RayTracingPipelineHandle;
use super::super::{
    Arc, BufferHandle, CheckedSpan, ComputePipelineHandle, Context, PushLayout, Result, RwLockExt,
    buffer_stride_for_bindless_index, read_u32_ne, sat_u32, shared, sys, tracy_zone,
};
use super::GpuCommandRecorder;
use crate::backend::AccelBuildCommand;

impl GpuCommandRecorder<'_, '_, '_> {
    pub(super) fn frame_table_staging(&mut self, data: &Arc<[u32]>) -> Result<()> {
        let row = super::super::super::frame_table::record_prologue(
            self.scope.view.contexts,
            self.scope.ctx,
            super::super::super::frame_table::PrologueRecording {
                frame_table: &self.scope.frame_table,
                buffers: self.scope.view.buffers,
                ld: self.logical_device,
                cmd: self.cmd,
                on_graphics_queue: self.on_graphics_queue,
            },
            data,
        )?;
        self.compute_frame_table_row = Some(row);
        self.row_guard.add(row);
        Ok(())
    }

    pub(super) fn set_pipeline(&mut self, (handle,): (&ComputePipelineHandle,)) {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let compute_pipelines = &view.compute_pipelines;
        let _tz = tracy_zone!("vk.set_pipeline");
        if let Some(pipeline_state) = compute_pipelines.read_unpoisoned().entries.get(handle) {
            unsafe {
                logical_device.device.cmd_bind_pipeline(
                    cmd,
                    sys::VkPipelineBindPoint::PIPELINE_BIND_POINT_COMPUTE,
                    pipeline_state.pipeline,
                );
            }
            self.current_pipeline = Some(*handle);
            self.current_rt = None;
        }
    }

    pub(super) fn bind_resources_raw(
        &self,
        (raw_indices, raw_user, frame_table_base): (&Vec<u32>, &Vec<u32>, &u32),
    ) -> Result<()> {
        let scope = self.scope;
        let view = &self.scope.view;
        let device_handle = self.scope.device_handle;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let buffers = &view.buffers;
        let compute_pipelines = &view.compute_pipelines;
        let pipelines_read = compute_pipelines.read_unpoisoned();
        if let Some(pipeline) = self
            .current_pipeline
            .and_then(|h| pipelines_read.entries.get(&h))
        {
            crate::backend::with_layout_validation(self.raw_binding_validation, || {
                crate::backend::validate_raw_binding_strides(
                    raw_indices,
                    &pipeline.push_constant_categories,
                    &pipeline.binding_element_strides,
                    |idx, cat| {
                        buffer_stride_for_bindless_index(
                            &buffers.read_unpoisoned().entries,
                            device_handle,
                            idx,
                            cat,
                        )
                    },
                    &pipeline.shader_debug_name,
                )
            })?;
            let mut layout = PushLayout::default();
            shared::fill_frame_table_dispatch(&mut layout, *frame_table_base, raw_user);
            shared::set_frame_table_slots(
                &mut layout,
                scope.frame_table.selector_slot,
                scope.frame_table.table_slot,
            );
            unsafe {
                logical_device.device.cmd_push_constants(
                    cmd,
                    pipeline.layout,
                    sys::ShaderStage::ALL,
                    0,
                    layout.as_bytes(),
                );
            }
        } else if let Some(h) = self.current_rt {
            let rt_read = view.rt_pipelines.read_unpoisoned();
            if let Some(pipeline) = rt_read.entries.get(&h) {
                crate::backend::with_layout_validation(self.raw_binding_validation, || {
                    crate::backend::validate_raw_binding_strides(
                        raw_indices,
                        &pipeline.push_constant_categories,
                        &pipeline.binding_element_strides,
                        |idx, cat| {
                            buffer_stride_for_bindless_index(
                                &buffers.read_unpoisoned().entries,
                                device_handle,
                                idx,
                                cat,
                            )
                        },
                        &pipeline.shader_debug_name,
                    )
                })?;
                let mut layout = PushLayout::default();
                shared::fill_frame_table_dispatch(&mut layout, *frame_table_base, raw_user);
                shared::set_frame_table_slots(
                    &mut layout,
                    scope.frame_table.selector_slot,
                    scope.frame_table.table_slot,
                );
                unsafe {
                    logical_device.device.cmd_push_constants(
                        cmd,
                        pipeline.layout,
                        sys::ShaderStage::ALL,
                        0,
                        layout.as_bytes(),
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn dispatch(
        &mut self,
        (workgroups_x, workgroups_y, workgroups_z): (&u32, &u32, &u32),
    ) {
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let vk_gpu_profile = self.vk_gpu_profile;
        let _tz = tracy_zone!("vk.dispatch");
        unsafe {
            if let Some(prof) = vk_gpu_profile {
                let base = 2u32 + sat_u32(self.vk_dispatch_idx) * 2;
                logical_device.device.cmd_write_timestamp2(
                    cmd,
                    sys::PipelineStageFlags2::TOP_OF_PIPE,
                    prof.pool,
                    base,
                );
            }
            logical_device
                .device
                .cmd_dispatch(cmd, *workgroups_x, *workgroups_y, *workgroups_z);
            if let Some(prof) = vk_gpu_profile {
                let base = 2u32 + sat_u32(self.vk_dispatch_idx) * 2;
                logical_device.device.cmd_write_timestamp2(
                    cmd,
                    sys::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    prof.pool,
                    base + 1,
                );
            }
            self.vk_dispatch_idx += 1;
        }
    }

    pub(super) fn dispatch_batch(&mut self, (arg_data, count): (&Arc<[u8]>, &u32)) -> Result<()> {
        let scope = self.scope;
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let vk_gpu_profile = self.vk_gpu_profile;
        let compute_pipelines = &view.compute_pipelines;
        let _tz = tracy_zone!("vk.dispatch_batch");
        let push_size = std::mem::size_of::<crate::backend::shared::PushLayout>();
        let stride = crate::backend::shared::DISPATCH_BATCH_STRIDE;
        let pipelines_read = compute_pipelines.read_unpoisoned();
        let pipeline_layout = self
            .current_pipeline
            .and_then(|h| pipelines_read.entries.get(&h))
            .map(|p| p.layout);
        let mut patched_args = arg_data.to_vec();
        crate::backend::shared::patch_dispatch_batch_frame_table_slots(
            &mut patched_args,
            *count as usize,
            scope.frame_table.selector_slot,
            scope.frame_table.table_slot,
        );
        for i in 0..*count as usize {
            let base = i * stride;
            let layout_bytes = patched_args.span(base..base + push_size)?;
            let wg_off = base + push_size;
            let wg_x = read_u32_ne(arg_data, wg_off)?;
            let wg_y = read_u32_ne(arg_data, wg_off + 4)?;
            let wg_z = read_u32_ne(arg_data, wg_off + 8)?;
            unsafe {
                if let Some(layout) = pipeline_layout {
                    logical_device.device.cmd_push_constants(
                        cmd,
                        layout,
                        sys::ShaderStage::ALL,
                        0,
                        layout_bytes,
                    );
                }
                if let Some(prof) = vk_gpu_profile {
                    let q = 2u32 + sat_u32(self.vk_dispatch_idx) * 2;
                    logical_device.device.cmd_write_timestamp2(
                        cmd,
                        sys::PipelineStageFlags2::TOP_OF_PIPE,
                        prof.pool,
                        q,
                    );
                }
                logical_device.device.cmd_dispatch(cmd, wg_x, wg_y, wg_z);
                if let Some(prof) = vk_gpu_profile {
                    let q = 2u32 + sat_u32(self.vk_dispatch_idx) * 2;
                    logical_device.device.cmd_write_timestamp2(
                        cmd,
                        sys::PipelineStageFlags2::BOTTOM_OF_PIPE,
                        prof.pool,
                        q + 1,
                    );
                }
            }
            self.vk_dispatch_idx += 1;
        }
        Ok(())
    }

    pub(super) fn dispatch_indirect(
        &mut self,
        (buffer, offset): (&BufferHandle, &u64),
    ) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let vk_gpu_profile = self.vk_gpu_profile;
        let buffers = &view.buffers;
        let _tz = tracy_zone!("vk.dispatch_indirect");
        anyhow::ensure!(
            self.current_pipeline.is_some(),
            "DispatchIndirect before SetPipeline"
        );
        let buffers_read = buffers.read_unpoisoned();
        let buf_state = buffers_read
            .entries
            .get(buffer)
            .context("DispatchIndirect: invalid buffer handle")?;
        // Only Scattered (storage) buffers carry INDIRECT_BUFFER
        // usage, and only from 12 bytes up; the range check below
        // covers the size half.
        anyhow::ensure!(
            buf_state
                .state
                .contains(super::super::super::types::BufferStateFlags::STORAGE),
            "DispatchIndirect: buffer is a Broadcast (uniform) buffer without \
             indirect usage; a Scattered (storage) buffer is required"
        );
        anyhow::ensure!(
            offset.is_multiple_of(4),
            "DispatchIndirect: offset {offset} is not 4-byte aligned"
        );
        let required = offset
            .checked_add(12)
            .context("DispatchIndirect: offset overflow")?;
        anyhow::ensure!(
            required <= buf_state.size,
            "DispatchIndirect: 12-byte argument at offset {offset} exceeds \
             buffer size {}",
            buf_state.size
        );
        let vk_buf = buf_state.buffer;
        drop(buffers_read);
        unsafe {
            if let Some(prof) = vk_gpu_profile {
                let base = 2u32 + sat_u32(self.vk_dispatch_idx) * 2;
                logical_device.device.cmd_write_timestamp2(
                    cmd,
                    sys::PipelineStageFlags2::TOP_OF_PIPE,
                    prof.pool,
                    base,
                );
            }
            logical_device
                .device
                .cmd_dispatch_indirect(cmd, vk_buf, *offset);

            if let Some(prof) = vk_gpu_profile {
                let base = 2u32 + sat_u32(self.vk_dispatch_idx) * 2;
                logical_device.device.cmd_write_timestamp2(
                    cmd,
                    sys::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    prof.pool,
                    base + 1,
                );
            }
        }
        self.vk_dispatch_idx += 1;
        Ok(())
    }

    pub(super) fn build_acceleration_structure(&mut self, build: &AccelBuildCommand) -> Result<()> {
        let view = &self.scope.view;
        let device_handle = self.scope.device_handle;
        let cmd = self.cmd;
        super::super::super::accel::record_build(
            view,
            cmd,
            device_handle,
            build,
            &mut self.accel_uploads,
            self.on_graphics_queue,
        )?;
        Ok(())
    }

    pub(super) fn set_ray_tracing_pipeline(&mut self, (handle,): (&RayTracingPipelineHandle,)) {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        self.current_pipeline = None;
        self.current_rt = Some(*handle);
        let rt_read = view.rt_pipelines.read_unpoisoned();
        if let Some(ps) = rt_read.entries.get(handle) {
            super::super::super::rt_pipeline::bind_pipeline(logical_device, cmd, ps);
        }
    }

    pub(super) fn trace_rays(&self, (width, height, depth): (&u32, &u32, &u32)) -> Result<()> {
        let view = &self.scope.view;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let rt_read = view.rt_pipelines.read_unpoisoned();
        if let Some(h) = self.current_rt
            && let Some(ps) = rt_read.entries.get(&h)
        {
            super::super::super::rt_pipeline::cmd_trace_rays(
                logical_device,
                cmd,
                ps,
                *width,
                *height,
                *depth,
            )?;
        } else {
            eprintln!("DIAG TraceRays skipped: current_rt={:?}", self.current_rt);
        }
        drop(rt_read);
        Ok(())
    }
}
