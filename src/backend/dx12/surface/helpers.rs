use super::{
    CloseHandle, Context, CreateEventA, ID3D12Fence, INFINITE, LogicalDevice, Result,
    WaitForSingleObject,
};

pub(super) fn wait_for_fence(fence: &ID3D12Fence, value: u64) -> Result<()> {
    let event =
        unsafe { CreateEventA(None, false, false, None) }.context("Failed to create event")?;
    unsafe { fence.SetEventOnCompletion(value, event) }
        .context("Failed to set event on completion")?;
    unsafe { WaitForSingleObject(event, INFINITE) };
    unsafe { CloseHandle(event) }.ok();
    Ok(())
}

pub(super) fn wait_for_gpu(device: &LogicalDevice) -> Result<()> {
    // Allocate the value: signalling `timeline_next` without consuming it
    // lets the next submission reuse a value the fence already reached, so
    // waits on that submission return before its work completes.
    let fence_value = device
        .timeline_next
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    unsafe { device.command_queue.Signal(&device.fence, fence_value) }
        .context("Failed to signal fence")?;
    super::super::utils::wait_for_fence_on_device(&device.fence, fence_value, Some(device))
}
