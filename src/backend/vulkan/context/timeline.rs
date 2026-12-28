use super::super::DeviceHandle;
use super::super::types::{TimelineWaitTarget, VulkanState};
use crate::backend::vulkan::sys;
use crate::sync::{MutexExt, RwLockExt};
use std::sync::atomic::Ordering;

pub(in crate::backend::vulkan) fn register_timeline_wait_target(
    ld: &super::super::types::LogicalDevice,
    value: u64,
    target: TimelineWaitTarget,
) {
    if value == 0 {
        return;
    }
    ld.timeline_wait_targets
        .lock_unpoisoned()
        .insert(value, target);
}

/// Caller must hold the device `queue_lock`, so owner signals cannot be
/// enqueued out of order.
pub(in crate::backend::vulkan) fn reserve_device_owner_timeline_locked(
    ld: &super::super::types::LogicalDevice,
) -> u64 {
    let value = ld.timeline_next.fetch_add(1, Ordering::Relaxed);
    register_timeline_wait_target(ld, value, TimelineWaitTarget::DeviceOwner);
    value
}

fn target_completed_value(
    state: &VulkanState,
    device: DeviceHandle,
    target: TimelineWaitTarget,
) -> u64 {
    let Some(ld) = state.devices.logical.get(&device) else {
        return 0;
    };
    match target {
        TimelineWaitTarget::Context(ctx) => {
            state
                .contexts
                .map
                .read_unpoisoned()
                .get(&ctx)
                .map_or(0, |sc_arc| {
                    let sem = sc_arc.lock_unpoisoned().timeline_semaphore;
                    unsafe { ld.device.get_semaphore_counter_value(sem).unwrap_or(0) }
                })
        }
        TimelineWaitTarget::DeviceOwner => owner_timeline_semaphore(state, device)
            .map_or(0, |sem| unsafe {
                ld.device.get_semaphore_counter_value(sem).unwrap_or(0)
            }),
    }
}

fn resolve_timeline_wait_semaphore(
    state: &VulkanState,
    device: DeviceHandle,
    target: TimelineWaitTarget,
) -> Option<sys::Semaphore> {
    match target {
        TimelineWaitTarget::Context(ctx) => state
            .contexts
            .map
            .read_unpoisoned()
            .get(&ctx)
            .map(|sc_arc| sc_arc.lock_unpoisoned().timeline_semaphore),
        TimelineWaitTarget::DeviceOwner => owner_timeline_semaphore(state, device),
    }
}

/// Highest retired global timeline value, floored by post-destroy retirement.
pub(in crate::backend::vulkan) fn advance_timeline_retired(
    state: &VulkanState,
    device: DeviceHandle,
) -> u64 {
    let Some(ld) = state.devices.logical.get(&device) else {
        return 0;
    };
    let floor = ld.retired_floor.load(Ordering::Relaxed);
    let mut retired = ld.timeline_retired.load(Ordering::Relaxed).max(floor);

    loop {
        let next = retired.saturating_add(1);
        let target = {
            let targets = ld.timeline_wait_targets.lock_unpoisoned();
            targets.get(&next).copied()
        };
        let Some(target) = target else {
            break;
        };
        if target_completed_value(state, device, target) < next {
            break;
        }
        retired = next;
    }

    if retired > ld.timeline_retired.load(Ordering::Relaxed) {
        ld.timeline_retired.store(retired, Ordering::Relaxed);
        ld.timeline_wait_targets
            .lock_unpoisoned()
            .retain(|value, _| *value > retired);
    }
    retired.max(floor)
}

pub(in crate::backend::vulkan) fn device_retired(state: &VulkanState, device: DeviceHandle) -> u64 {
    advance_timeline_retired(state, device)
}

pub(in crate::backend::vulkan) fn owner_timeline_semaphore(
    state: &VulkanState,
    device: DeviceHandle,
) -> Option<sys::Semaphore> {
    let owner = state.devices.owners.get(&device)?;
    Some(
        state
            .contexts
            .map
            .read_unpoisoned()
            .get(owner)?
            .lock_unpoisoned()
            .timeline_semaphore,
    )
}

pub(in crate::backend::vulkan) fn wait_until_owner_seq_at_least(
    state: &VulkanState,
    device: DeviceHandle,
    seq: u64,
) {
    if seq == 0 {
        return;
    }
    let Some(sem) = owner_timeline_semaphore(state, device) else {
        return;
    };
    let Some(ld) = state.devices.logical.get(&device) else {
        return;
    };
    let wait = sys::vk_struct!(sys::VkSemaphoreWaitInfo {
        semaphoreCount: sys::slice_len(std::slice::from_ref(&sem)),
        pSemaphores: sys::slice_ptr(std::slice::from_ref(&sem)).cast(),
        pValues: sys::slice_ptr(std::slice::from_ref(&seq))
    });
    let _ = unsafe { ld.device.wait_semaphores(&wait, u64::MAX) };
}

/// Waits on the semaphore signalled for `seq`; waiting on an arbitrary context
/// past `seq` is unsound with per-context queues.
pub(in crate::backend::vulkan) fn wait_until_device_seq_at_least(
    state: &VulkanState,
    device: DeviceHandle,
    seq: u64,
) {
    const MAX_SPIN: u32 = 10_000;
    const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
    if seq == 0 {
        return;
    }

    let Some(ld) = state.devices.logical.get(&device) else {
        return;
    };

    if advance_timeline_retired(state, device) >= seq {
        return;
    }

    let target = lookup_timeline_wait_target(ld, seq);
    if let Some(target) = target
        && let Some(sem) = resolve_timeline_wait_semaphore(state, device, target)
    {
        let wait = sys::vk_struct!(sys::VkSemaphoreWaitInfo {
            semaphoreCount: sys::slice_len(std::slice::from_ref(&sem)),
            pSemaphores: sys::slice_ptr(std::slice::from_ref(&sem)).cast(),
            pValues: sys::slice_ptr(std::slice::from_ref(&seq))
        });
        let _ = unsafe { ld.device.wait_semaphores(&wait, u64::MAX) };
        let _ = advance_timeline_retired(state, device);
        return;
    }

    let deadline = std::time::Instant::now() + TIMEOUT;
    let mut spins = 0u32;
    while advance_timeline_retired(state, device) < seq {
        if std::time::Instant::now() >= deadline {
            tracing::warn!(
                "wait_until_device_seq_at_least timed out waiting for seq {seq} on device {device}"
            );
            return;
        }
        if let Some(target) = lookup_timeline_wait_target(ld, seq)
            && let Some(sem) = resolve_timeline_wait_semaphore(state, device, target)
        {
            let wait = sys::vk_struct!(sys::VkSemaphoreWaitInfo {
                semaphoreCount: sys::slice_len(std::slice::from_ref(&sem)),
                pSemaphores: sys::slice_ptr(std::slice::from_ref(&sem)).cast(),
                pValues: sys::slice_ptr(std::slice::from_ref(&seq))
            });
            let _ = unsafe { ld.device.wait_semaphores(&wait, u64::MAX) };
            let _ = advance_timeline_retired(state, device);
            return;
        }
        if spins < MAX_SPIN {
            spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
    }
}

fn lookup_timeline_wait_target(
    ld: &super::super::types::LogicalDevice,
    seq: u64,
) -> Option<TimelineWaitTarget> {
    ld.timeline_wait_targets
        .lock_unpoisoned()
        .get(&seq)
        .copied()
}
