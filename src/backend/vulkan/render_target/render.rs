use super::super::types::{
    LayoutJournal, LogicalDevice, SharedRenderTargetTable, SharedTextureTable,
};
use super::super::{DeviceHandle, PipelineHandle, RenderTargetHandle};
use super::record::record_render_pass_to_buffer;
use crate::backend::RenderCommand;
use crate::backend::vulkan::sys;
use crate::sync::RwLockExt;
use crate::types::ColorPassOps;
use anyhow::{Context, Result};
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub(in crate::backend::vulkan) struct RenderToResources<'a> {
    pub(in super::super) instance: &'a sys::Instance,
    pub(in super::super) devices:
        &'a HashMap<DeviceHandle, super::super::types::SharedLogicalDevice>,
    pub(in super::super) textures: &'a SharedTextureTable,
    pub(in super::super) frame_table: &'a super::super::types::SharedContextFrameTable,
    pub(in super::super) buffers: &'a super::super::types::SharedBufferTable,
    pub(in super::super) pipelines: &'a super::super::types::SharedPipelineTable,
    pub(in super::super) validation: crate::validation_env::Validation,
}

pub(in crate::backend::vulkan) fn render_to<F>(
    resources: RenderToResources<'_>,
    render_targets: &SharedRenderTargetTable,
    device_handle: DeviceHandle,
    target: RenderTargetHandle,
    color_ops: &[ColorPassOps],
    commands: &[RenderCommand],
    record_commands_fn: F,
) -> Result<()>
where
    F: FnOnce(
        sys::CommandBuffer,
        &[RenderCommand],
        &LogicalDevice,
        &mut Option<PipelineHandle>,
        Option<crate::types::DepthFormat>,
        u32,
    ) -> Result<()>,
{
    let logical_device = resources
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let (staging_data, lowered, has_bindings) = super::super::frame_table::prepare_render_commands(
        resources.validation,
        resources.buffers,
        resources.pipelines,
        commands,
    )?;

    let cmd = render_targets
        .read_unpoisoned()
        .entries
        .get(&target)
        .context("Invalid render target handle")?
        .command_buffer;

    let begin_info = sys::vk_struct!(sys::VkCommandBufferBeginInfo {
        flags: sys::CommandBufferUsage::ONE_TIME_SUBMIT.bits()
    });
    unsafe { logical_device.device.begin_command_buffer(cmd, &begin_info) }
        .context("Failed to begin command buffer")?;

    let mut row_guard = super::super::frame_table::RowReservation::new(resources.frame_table);
    let frame_table_slot = if has_bindings {
        let row = super::super::frame_table::record_prologue_legacy(
            super::super::frame_table::PrologueRecording {
                frame_table: resources.frame_table,
                instance: resources.instance,
                device_handle,
                buffers: resources.buffers,
                ld: logical_device,
                cmd,
                on_graphics_queue: true,
            },
            &staging_data,
        )?;
        row_guard.add(row.index);
        row.table_slot
    } else {
        0
    };

    // Armed until the submit succeeds: a recording/end failure drops it
    // (rollback), a submit failure invalidates the tracked layouts.
    let mut journal = LayoutJournal::new();
    record_render_pass_to_buffer(
        resources.devices,
        render_targets,
        resources.textures,
        device_handle,
        target,
        color_ops,
        &lowered,
        cmd,
        &mut journal,
        |cb, cmds, ld, cur_pipe, depth_format| {
            record_commands_fn(cb, cmds, ld, cur_pipe, depth_format, frame_table_slot)
        },
    )?;

    let logical_device = resources
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    unsafe { logical_device.device.end_command_buffer(cmd) }
        .context("Failed to end command buffer")?;

    let submit_info = sys::vk_struct!(sys::VkSubmitInfo {
        commandBufferCount: sys::slice_len(std::slice::from_ref(&cmd)),
        pCommandBuffers: sys::slice_ptr(std::slice::from_ref(&cmd)).cast()
    });
    journal.arm_invalidate();
    if let Err(error) = logical_device
        .synchronized_queue_submit(std::slice::from_ref(&submit_info), sys::Fence::NULL)
        .context("Failed to submit command buffer")
    {
        journal.settle_failed();
        return Err(error);
    }
    journal.disarm();

    logical_device
        .synchronized_queue_wait_idle()
        .context("Failed to wait for queue")?;
    row_guard.commit(0);

    Ok(())
}
