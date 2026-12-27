use super::super::utils::{execute_command_lists_and_signal_device, wait_for_fence};
use super::super::{DeviceHandle, Dx12State, RenderTargetHandle};
use crate::backend::RenderCommand;
use crate::sync::RwLockExt;
use crate::types::ColorPassOps;
use anyhow::{Context, Result};
use windows::{
    Win32::Graphics::Direct3D12::{ID3D12CommandList, ID3D12GraphicsCommandList},
    core::Interface,
};

pub(in crate::backend::dx12) fn render(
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

    let ft = super::super::frame_table::ensure_legacy_frame_table(state, device_handle)?;
    let mut row_guard = super::super::frame_table::RowReservation::new(&ft);
    let (_, prologue_row) = super::record::record_render_pass_to_list(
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
