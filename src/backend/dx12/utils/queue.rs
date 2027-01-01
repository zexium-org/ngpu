use super::super::types::LogicalDevice;
use crate::sync::MutexExt;
use anyhow::{Context, Result};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use windows::Win32::{
    Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT},
    Graphics::Direct3D12::{ID3D12CommandList, ID3D12CommandQueue, ID3D12Fence},
    System::Threading::{CreateEventA, INFINITE, WaitForSingleObject},
};

/// Reserves the timeline value inside [`LogicalDevice::submit_order_lock`]
/// so `(value, execute, signal)` is atomic against other queue submits.
pub(in crate::backend::dx12) fn execute_command_lists_and_signal_device(
    logical_device: &LogicalDevice,
    command_lists: &[Option<ID3D12CommandList>],
) -> Result<u64> {
    execute_and_signal_device(logical_device, &[], command_lists, None, false)
}

/// Waits, execute, and signal under one [`LogicalDevice::submit_order_lock`]
/// hold; the `Wait` orders the present copy after the context submission.
/// Worker jobs allocated before this submit are submitted first, so this
/// fence value cannot signal ahead of a smaller queued context value.
pub(in crate::backend::dx12) fn execute_with_waits_and_signal_device(
    logical_device: &LogicalDevice,
    waits: &[(ID3D12Fence, u64)],
    command_lists: &[Option<ID3D12CommandList>],
    ctx_fence: Option<&ID3D12Fence>,
) -> Result<u64> {
    execute_and_signal_device(logical_device, waits, command_lists, ctx_fence, true)
}

fn execute_and_signal_device(
    logical_device: &LogicalDevice,
    waits: &[(ID3D12Fence, u64)],
    command_lists: &[Option<ID3D12CommandList>],
    ctx_fence: Option<&ID3D12Fence>,
    flush_worker: bool,
) -> Result<u64> {
    let submit_order_lock = Arc::clone(&logical_device.submit_order_lock);
    let _order_guard = submit_order_lock.lock_unpoisoned();
    if flush_worker {
        let horizon = logical_device
            .timeline_next
            .load(Ordering::Acquire)
            .saturating_sub(1);
        logical_device.submission_worker.wait_submitted(horizon)?;
    }
    let queue_lock = Arc::clone(&logical_device.queue_lock);
    let _guard = queue_lock.lock_unpoisoned();
    let api_log_on = super::super::api_log::enabled();
    let queue_id = if api_log_on {
        super::super::api_log::com_identity(&logical_device.command_queue)
    } else {
        0
    };
    for (producer_fence, value) in waits {
        if api_log_on {
            super::super::api_log::log_queue_wait(
                queue_id,
                super::super::api_log::com_identity(producer_fence),
                *value,
            );
        }
        unsafe { logical_device.command_queue.Wait(producer_fence, *value) }
            .context("device queue Wait before present copy")?;
    }
    let fence_value = logical_device.timeline_next.fetch_add(1, Ordering::Relaxed);
    if api_log_on {
        super::super::api_log::log_execute_command_lists(queue_id, command_lists.len());
    }
    super::super::compute::stage_marker(|| {
        format!(
            "execute device queue lists={} fence={fence_value}",
            command_lists.len()
        )
    });
    unsafe {
        logical_device
            .command_queue
            .ExecuteCommandLists(command_lists);
    }
    super::super::compute::dump_info_queue(&logical_device.device, "execute (device queue)");
    let signaled = unsafe {
        logical_device
            .command_queue
            .Signal(&logical_device.fence, fence_value)
    };
    // Advance even on signal failure: the value is allocated, and a gap
    // would hang a later worker flush waiting on the horizon.
    logical_device
        .submission_worker
        .advance_synchronous_epoch(fence_value);
    signaled.context("Failed to signal device fence")?;
    // Signal the submitting context's fence with the same value, still
    // under the order lock: signalling it after releasing the lock lets a
    // parallel submit signal a larger value first, so waits on this value
    // could return before this queue's work completes.
    if let Some(ctx_fence) = ctx_fence
        && super::super::api_log::com_identity(ctx_fence)
            != super::super::api_log::com_identity(&logical_device.fence)
    {
        unsafe { logical_device.command_queue.Signal(ctx_fence, fence_value) }
            .context("Failed to signal context fence after device submit")?;
    }
    logical_device
        .device_last_submitted_seq
        .store(fence_value, Ordering::Relaxed);
    if api_log_on {
        super::super::api_log::log_queue_signal(
            queue_id,
            super::super::api_log::com_identity(&logical_device.fence),
            fence_value,
        );
    }
    Ok(fence_value)
}

/// Allocate a timeline value and signal the device fence with it, in
/// allocation order against other submits.
pub(in crate::backend::dx12) fn signal_device_fence_allocated(
    logical_device: &LogicalDevice,
) -> Result<u64> {
    let submit_order_lock = Arc::clone(&logical_device.submit_order_lock);
    let _order_guard = submit_order_lock.lock_unpoisoned();
    let queue_lock = Arc::clone(&logical_device.queue_lock);
    let _guard = queue_lock.lock_unpoisoned();
    let fence_value = logical_device.timeline_next.fetch_add(1, Ordering::Relaxed);
    let signaled = unsafe {
        logical_device
            .command_queue
            .Signal(&logical_device.fence, fence_value)
    };
    logical_device
        .submission_worker
        .advance_synchronous_epoch(fence_value);
    signaled.context("Failed to signal device fence")?;
    Ok(fence_value)
}

/// Caller must pre-allocate `tv` via `allocate_timeline_value`.
pub(in crate::backend::dx12) fn execute_preallocated_context_submit(
    logical_device: &LogicalDevice,
    queue: &ID3D12CommandQueue,
    queue_lock: &Arc<Mutex<()>>,
    ctx_fence: &ID3D12Fence,
    command_lists: &[Option<ID3D12CommandList>],
    queue_waits: &[(ID3D12Fence, u64)],
    tv: u64,
) -> Result<()> {
    let _guard = queue_lock.lock_unpoisoned();
    if !queue_waits.is_empty() {
        let _tz = crate::tracy_zone!("ngpu.submit_worker.dx12.queue_wait");
        for (fence, value) in queue_waits {
            unsafe {
                queue
                    .Wait(fence, *value)
                    .context("cross-submit GPU queue Wait")?;
            };
        }
    }
    {
        let _tz = crate::tracy_zone!("ngpu.submit_worker.dx12.execute_and_signal");
        super::super::compute::stage_marker(|| {
            format!(
                "execute context queue lists={} fence={tv}",
                command_lists.len()
            )
        });
        unsafe {
            queue.ExecuteCommandLists(command_lists);
        }
        super::super::compute::dump_info_queue(&logical_device.device, "execute (context queue)");
        unsafe {
            queue
                .Signal(ctx_fence, tv)
                .context("Failed to signal context fence")?;
        };
    }
    Ok(())
}

pub(in crate::backend::dx12) fn wait_for_fence(fence: &ID3D12Fence, value: u64) -> Result<()> {
    wait_for_fence_on_device(fence, value, None)
}

pub(in crate::backend::dx12) fn wait_for_fence_on_device(
    fence: &ID3D12Fence,
    value: u64,
    ld: Option<&super::super::types::LogicalDevice>,
) -> Result<()> {
    let completed = unsafe { fence.GetCompletedValue() };
    if completed == u64::MAX {
        if let Some(ld) = ld {
            super::super::compute::dump_info_queue(&ld.device, "fence wait (device removed)");
            super::super::diagnostic::first_touch_device_removed(
                &ld.device,
                &ld.device_removed,
                "dx12::utils::wait_for_fence_on_device",
                value,
                completed,
            );
        }
        anyhow::bail!("GPU device removed while waiting for fence value {value}");
    }
    if completed < value {
        let event =
            unsafe { CreateEventA(None, false, false, None) }.context("Failed to create event")?;

        if let Err(e) = unsafe { fence.SetEventOnCompletion(value, event) } {
            unsafe { CloseHandle(event) }.ok();
            return Err(e).context("Failed to set event on completion");
        }

        let wait_result = unsafe { WaitForSingleObject(event, INFINITE) };
        unsafe { CloseHandle(event) }.ok();
        if wait_result != WAIT_OBJECT_0 {
            anyhow::bail!(
                "WaitForSingleObject failed while waiting for fence value {value}: \
                 result={:#x}",
                wait_result.0
            );
        }
    }
    let completed_after = unsafe { fence.GetCompletedValue() };
    if completed_after == u64::MAX {
        if let Some(ld) = ld {
            super::super::compute::dump_info_queue(&ld.device, "fence wait (device removed)");
            super::super::diagnostic::first_touch_device_removed(
                &ld.device,
                &ld.device_removed,
                "dx12::utils::wait_for_fence_on_device",
                value,
                completed_after,
            );
        }
        anyhow::bail!("GPU device removed after waiting for fence value {value}");
    }
    if completed_after < value {
        anyhow::bail!(
            "fence wait returned before completion: value={value} completed={completed_after}"
        );
    }
    // GPU-execution (GBV) messages only exist once the work has run, so the
    // post-execute drain can miss them; this is the first point they are
    // guaranteed visible before a readback result is judged.
    if let Some(ld) = ld {
        super::super::compute::dump_info_queue(&ld.device, &format!("fence wait {value}"));
    }
    Ok(())
}

pub(in crate::backend::dx12) fn wait_for_fence_timeout(
    fence: &ID3D12Fence,
    value: u64,
    timeout_ms: u32,
) -> Result<bool> {
    let completed = unsafe { fence.GetCompletedValue() };
    if completed == u64::MAX {
        anyhow::bail!("GPU device removed while waiting for fence value {value}");
    }
    if completed >= value {
        return Ok(true);
    }
    let event =
        unsafe { CreateEventA(None, false, false, None) }.context("Failed to create event")?;

    if let Err(e) = unsafe { fence.SetEventOnCompletion(value, event) } {
        unsafe { CloseHandle(event) }.ok();
        return Err(e).context("Failed to set event on completion");
    }

    let result = unsafe { WaitForSingleObject(event, timeout_ms) };
    unsafe { CloseHandle(event) }.ok();

    if result == WAIT_TIMEOUT {
        return Ok(false);
    }
    if result != WAIT_OBJECT_0 {
        anyhow::bail!(
            "WaitForSingleObject failed while waiting for fence value {value}: result={:#x}",
            result.0
        );
    }
    let completed_after = unsafe { fence.GetCompletedValue() };
    if completed_after == u64::MAX {
        anyhow::bail!("GPU device removed after waiting for fence value {value}");
    }
    if completed_after < value {
        anyhow::bail!(
            "fence wait returned before completion: value={value} completed={completed_after}"
        );
    }
    Ok(true)
}
