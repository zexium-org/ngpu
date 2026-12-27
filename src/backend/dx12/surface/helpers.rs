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
    let fence_value = device
        .timeline_next
        .load(std::sync::atomic::Ordering::Relaxed);
    unsafe { device.command_queue.Signal(&device.fence, fence_value) }
        .context("Failed to signal fence")?;
    wait_for_fence(&device.fence, fence_value)
}
