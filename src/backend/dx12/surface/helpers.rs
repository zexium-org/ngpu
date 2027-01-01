use super::{DeviceHandle, Dx12State, ID3D12Fence, LogicalDevice, Result};

pub(super) fn wait_for_fence(fence: &ID3D12Fence, value: u64) -> Result<()> {
    super::super::utils::wait_for_fence(fence, value)
}

/// Drains the submission worker, every per-context compute queue, and
/// the device queue. The device queue alone does not observe context
/// work that writes the scratch textures or presents into backbuffers,
/// so resize/destroy must not release swapchain resources on it alone.
pub(super) fn wait_for_gpu(
    state: &Dx12State,
    device_handle: DeviceHandle,
    device: &LogicalDevice,
) -> Result<()> {
    device.submission_worker.flush()?;
    device.submission_worker.check_error()?;
    super::super::context::wait_for_all_contexts_on_device(state, device_handle)?;
    // Allocate the value: signalling `timeline_next` without consuming it
    // lets the next submission reuse a value the fence already reached, so
    // waits on that submission return before its work completes.
    let fence_value = super::super::utils::signal_device_fence_allocated(device)?;
    super::super::utils::wait_for_fence_on_device(&device.fence, fence_value, Some(device))
}

/// Whether every queue on the device retired its last submit (or the
/// device was removed), so swapchain resources may be released.
pub(super) fn gpu_retired(
    state: &Dx12State,
    device_handle: DeviceHandle,
    device: &LogicalDevice,
) -> bool {
    let device_completed = unsafe { device.fence.GetCompletedValue() };
    let device_retired = device_completed == u64::MAX
        || device_completed
            >= device
                .device_last_submitted_seq
                .load(std::sync::atomic::Ordering::Relaxed);
    device_retired && super::super::context::contexts_retired_on_device(state, device_handle)
}

/// Resolves a requested present mode against what DXGI flip-model
/// present actually does here; unsupported modes fail instead of
/// silently presenting as Fifo.
pub(super) fn resolve_present_mode(
    mode: crate::types::PresentMode,
    allow_tearing: bool,
) -> Result<crate::types::PresentMode> {
    use crate::types::PresentMode;
    match mode {
        PresentMode::Fifo | PresentMode::Auto => Ok(PresentMode::Fifo),
        PresentMode::Immediate if allow_tearing => Ok(PresentMode::Immediate),
        PresentMode::Immediate => {
            anyhow::bail!("DX12 Immediate present requires tearing support")
        }
        PresentMode::Mailbox => {
            anyhow::bail!("DX12 surfaces do not support Mailbox present")
        }
    }
}

pub(super) fn wait_frame_latency(waitable: windows::Win32::Foundation::HANDLE) -> Result<()> {
    let wait_result =
        unsafe { windows::Win32::System::Threading::WaitForSingleObject(waitable, u32::MAX) };
    anyhow::ensure!(
        wait_result == windows::Win32::Foundation::WAIT_OBJECT_0,
        "WaitForSingleObject on frame-latency waitable failed: result={:#x}",
        wait_result.0
    );
    Ok(())
}
