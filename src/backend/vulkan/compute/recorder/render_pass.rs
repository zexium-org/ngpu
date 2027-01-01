use super::super::super::RenderTargetHandle;
use super::super::{
    MutexExt, RenderCommand, Result, RwLockExt, record_legacy_release_barrier, sys, tracy_zone,
};
use super::{GpuCommandRecorder, RecordedCommands};
use crate::types::ColorPassOps;

impl<'a> GpuCommandRecorder<'a, '_, '_> {
    pub(super) fn submit_dependency(&self, dependency: &sys::VkDependencyInfo) {
        unsafe {
            self.logical_device
                .device
                .cmd_pipeline_barrier2(self.cmd, dependency);
        }
    }

    pub(super) fn barrier_before_render_pass(&self) {
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        unsafe {
            let barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
                srcStageMask: sys::PipelineStageFlags2::ALL_COMMANDS.bits(),
                srcAccessMask: (sys::AccessFlags2::SHADER_WRITE
                    | sys::AccessFlags2::TRANSFER_WRITE)
                    .bits(),
                dstStageMask: (sys::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                    | sys::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | sys::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                    | sys::PipelineStageFlags2::VERTEX_SHADER
                    | sys::PipelineStageFlags2::FRAGMENT_SHADER
                    | sys::PipelineStageFlags2::VERTEX_INPUT
                    | sys::PipelineStageFlags2::DRAW_INDIRECT)
                    .bits(),
                dstAccessMask: (sys::AccessFlags2::COLOR_ATTACHMENT_WRITE
                    | sys::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | sys::AccessFlags2::SHADER_READ
                    | sys::AccessFlags2::MEMORY_READ
                    | sys::AccessFlags2::VERTEX_ATTRIBUTE_READ
                    | sys::AccessFlags2::INDEX_READ
                    | sys::AccessFlags2::INDIRECT_COMMAND_READ)
                    .bits()
            });
            let dep = sys::vk_struct!(sys::VkDependencyInfo {
                memoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
                pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
            });
            logical_device.device.cmd_pipeline_barrier2(cmd, &dep);
        }
    }

    /// Lower the pass and, if it binds resources, record a prologue into a
    /// row reserved for this render segment alone. Returns the lowered
    /// commands and whether the selector now points at the render row.
    pub(super) fn prepare_render_frame_table(
        &mut self,
        render_cmds: &[RenderCommand],
    ) -> Result<(Vec<RenderCommand>, bool)> {
        let scope = self.scope;
        let view = &self.scope.view;
        let ctx = self.scope.ctx;
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        let buffers = &view.buffers;
        let (staging_data, lowered, has_render_bindings) =
            super::super::super::frame_table::prepare_render_commands(
                view.validation,
                buffers,
                view.pipelines,
                render_cmds,
            )?;
        if has_render_bindings {
            let row = super::super::super::frame_table::record_prologue(
                view.contexts,
                ctx,
                super::super::super::frame_table::PrologueRecording {
                    frame_table: &scope.frame_table,
                    buffers: view.buffers,
                    ld: logical_device,
                    cmd,
                    on_graphics_queue: self.on_graphics_queue,
                },
                &staging_data,
            )?;
            self.row_guard.add(row);
        }
        Ok((lowered, has_render_bindings))
    }

    fn prologue_recording(&self) -> super::super::super::frame_table::PrologueRecording<'_> {
        super::super::super::frame_table::PrologueRecording {
            frame_table: &self.scope.frame_table,
            buffers: self.scope.view.buffers,
            ld: self.logical_device,
            cmd: self.cmd,
            on_graphics_queue: self.on_graphics_queue,
        }
    }

    pub(super) fn barrier_after_render_pass(&self) {
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        unsafe {
            // Src includes shader writes (storage access from render shaders); dst includes
            // indirect/vertex/index fetch for a following pass or dispatch.
            let barrier = sys::vk_struct!(sys::VkMemoryBarrier2 {
                srcStageMask: (sys::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                    | sys::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                    | sys::PipelineStageFlags2::VERTEX_SHADER
                    | sys::PipelineStageFlags2::FRAGMENT_SHADER)
                    .bits(),
                srcAccessMask: (sys::AccessFlags2::COLOR_ATTACHMENT_WRITE
                    | sys::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | sys::AccessFlags2::SHADER_WRITE)
                    .bits(),
                dstStageMask: (sys::PipelineStageFlags2::COMPUTE_SHADER
                    | sys::PipelineStageFlags2::TRANSFER
                    | sys::PipelineStageFlags2::DRAW_INDIRECT
                    | sys::PipelineStageFlags2::VERTEX_INPUT)
                    .bits(),
                dstAccessMask: (sys::AccessFlags2::SHADER_READ
                    | sys::AccessFlags2::SHADER_WRITE
                    | sys::AccessFlags2::TRANSFER_READ
                    | sys::AccessFlags2::TRANSFER_WRITE
                    | sys::AccessFlags2::INDIRECT_COMMAND_READ
                    | sys::AccessFlags2::VERTEX_ATTRIBUTE_READ
                    | sys::AccessFlags2::INDEX_READ)
                    .bits()
            });
            let dep = sys::vk_struct!(sys::VkDependencyInfo {
                memoryBarrierCount: sys::slice_len(std::slice::from_ref(&barrier)),
                pMemoryBarriers: sys::slice_ptr(std::slice::from_ref(&barrier))
            });
            logical_device.device.cmd_pipeline_barrier2(cmd, &dep);
        }
    }

    pub(in super::super) fn record_render_pass(
        &mut self,
        (target, color_ops, render_cmds): (&RenderTargetHandle, &[ColorPassOps], &[RenderCommand]),
    ) -> Result<()> {
        let _tz = tracy_zone!("vk.render_pass");
        self.barrier_before_render_pass();
        let (lowered, selector_switched) = self.prepare_render_frame_table(render_cmds)?;
        let scope = self.scope;
        let view = &self.scope.view;
        let device_handle = self.scope.device_handle;
        let cmd = self.cmd;
        super::super::super::render_target::record_render_pass_to_buffer(
            view.devices,
            view.render_targets,
            view.textures,
            device_handle,
            *target,
            color_ops,
            &lowered,
            cmd,
            &mut self.layout_journal,
            |cb, cmds, ld, cur_pipe, depth_format| {
                let pipelines_read = view.pipelines.read_unpoisoned();
                let buffers_read = view.buffers.read_unpoisoned();
                super::super::super::render_commands::record(
                    cb,
                    cmds,
                    ld,
                    &pipelines_read.entries,
                    &buffers_read.entries,
                    cur_pipe,
                    (
                        scope.frame_table.selector_slot,
                        scope.frame_table.table_slot,
                    ),
                    depth_format,
                )
            },
        )?;
        self.barrier_after_render_pass();
        if selector_switched && let Some(row) = self.compute_frame_table_row {
            super::super::super::frame_table::record_selector_restore(
                self.prologue_recording(),
                row,
            )?;
        }
        Ok(())
    }

    /// On `vkEndCommandBuffer` failure the command buffer returns to its pool.
    pub(in super::super) fn finish(mut self) -> Result<RecordedCommands<'a>> {
        let logical_device = self.logical_device;
        let cmd = self.cmd;
        // Moved out so it can travel with the pending work; on an
        // end-command-buffer failure it drops here and rolls back.
        let layout_journal = std::mem::take(&mut self.layout_journal);
        debug_assert_eq!(
            self.texture_upload_idx,
            self.texture_upload_scratch.len(),
            "WriteTexture commands mismatch texture scratch pre-pass"
        );
        record_legacy_release_barrier(&logical_device.device, cmd, self.on_graphics_queue);
        if let Some(prof) = self.vk_gpu_profile {
            debug_assert_eq!(
                self.vk_dispatch_idx,
                prof.dispatch_labels.len(),
                "one timestamp pair per label"
            );
            unsafe {
                logical_device.device.cmd_write_timestamp2(
                    cmd,
                    sys::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    prof.pool,
                    1,
                );
            }
        }
        if let Err(e) = unsafe { logical_device.device.end_command_buffer(cmd) } {
            if self.on_graphics_queue {
                logical_device.recycle_device_cmd_buffer(cmd);
            } else {
                self.scope.sc.lock_unpoisoned().free_cmd_buffers.push(cmd);
            }
            return Err(anyhow::anyhow!("Failed to end command buffer: {e:?}"));
        }
        Ok(RecordedCommands {
            cmd,
            on_graphics_queue: self.on_graphics_queue,
            belt_idx: self.belt_idx,
            row_guard: self.row_guard,
            accel_uploads: self.accel_uploads,
            layout_journal,
        })
    }
}
