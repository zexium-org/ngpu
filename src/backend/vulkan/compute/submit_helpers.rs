use super::{
    CheckedAt, Context, LogicalDevice, MutexExt, Result, RwLockExt, SemaphoreSignal,
    TimelineWaitTarget, VulkanSubmitScope, sys,
};

pub(in super::super) fn acquire_cmd_buffer(
    ld: &LogicalDevice,
    sc: &mut super::super::types::SubmissionContext,
) -> Result<sys::CommandBuffer> {
    if let Some(cb) = sc.free_cmd_buffers.pop() {
        return Ok(cb);
    }
    let alloc_info = sys::vk_struct!(sys::VkCommandBufferAllocateInfo {
        commandPool: sc.command_pool.raw(),
        level: sys::VkCommandBufferLevel::COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount: 1
    });
    let cbs = unsafe { ld.device.allocate_command_buffers(&alloc_info) }
        .context("Failed to allocate command buffer")?;
    Ok(*cbs.at(0)?)
}

pub(in super::super) fn context_queue_target(
    scope: &VulkanSubmitScope<'_>,
) -> (sys::Queue, std::sync::Arc<std::sync::Mutex<()>>) {
    let sc = scope.sc.lock_unpoisoned();
    (sc.queue, std::sync::Arc::clone(&sc.queue_lock))
}

pub(in super::super) fn device_graphics_queue_target(
    ld: &LogicalDevice,
) -> (sys::Queue, std::sync::Arc<std::sync::Mutex<()>>) {
    (ld.queue, std::sync::Arc::clone(&ld.queue_lock))
}

pub(in super::super) fn record_last_submitted(
    scope: &VulkanSubmitScope<'_>,
    route_device: bool,
    signal_value: u64,
) {
    scope.sc.lock_unpoisoned().last_submitted_seq = signal_value;
    if route_device
        && let Some(owner) = scope.device_owner
        && let Some(owner_arc) = scope.view.contexts.read_unpoisoned().get(&owner)
    {
        owner_arc.lock_unpoisoned().last_submitted_seq = signal_value;
    }
}

pub(in super::super) fn build_submit_signals(
    scope: &VulkanSubmitScope<'_>,
    route_device: bool,
    signal_value: u64,
) -> Result<Vec<SemaphoreSignal>> {
    let submit_sem = scope.sc.lock_unpoisoned().timeline_semaphore;
    let mut signals = vec![SemaphoreSignal {
        semaphore: submit_sem,
        value: signal_value,
    }];
    if route_device {
        let owner = scope
            .device_owner
            .context("device owner missing for device-queue render submit")?;
        let owner_sem = scope
            .view
            .contexts
            .read_unpoisoned()
            .get(&owner)
            .context("invalid device owner context")?
            .lock_unpoisoned()
            .timeline_semaphore;
        signals.push(SemaphoreSignal {
            semaphore: owner_sem,
            value: signal_value,
        });
    }
    Ok(signals)
}

pub(in super::super) fn register_submit_timeline(
    ld: &LogicalDevice,
    value: u64,
    route_device: bool,
    ctx: super::super::ContextHandle,
) {
    let target = if route_device {
        TimelineWaitTarget::DeviceOwner
    } else {
        TimelineWaitTarget::Context(ctx)
    };
    super::super::context::register_timeline_wait_target(ld, value, target);
}
