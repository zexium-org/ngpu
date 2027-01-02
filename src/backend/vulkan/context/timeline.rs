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

/// Caller must hold the device `submit_order_lock` through enqueue, so
/// owner signals cannot be enqueued out of order.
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

/// Abort conditions for a timeline wait whose target has not
/// appeared yet: a burned value will never signal, and a lost
/// device will never retire it. Pure so the decision is testable
/// without a device.
fn check_timeline_wait_abort(burned: bool, lost: bool, seq: u64) -> anyhow::Result<()> {
    if burned {
        anyhow::bail!("submission for timeline value {seq} failed before signalling");
    }
    if lost {
        anyhow::bail!("device lost while waiting for timeline value {seq}");
    }
    Ok(())
}

/// Poll `resolve` until it yields a wait target, re-checking the
/// abort conditions every iteration. No total timeout: the spin /
/// sleep cadence is a poll interval, not a cap, and only an abort
/// condition (burned, lost, latched worker error) ends the wait
/// without a target.
fn poll_until_target<T>(
    mut resolve: impl FnMut() -> Option<T>,
    mut check_abort: impl FnMut() -> anyhow::Result<()>,
) -> anyhow::Result<T> {
    // Spin for at most one poll interval before sleeping: the
    // target is normally registered by a concurrent submit, so a
    // short spin avoids a sleep's latency, and bounding the spin
    // by the sleep interval itself keeps the added latency after
    // the spin phase at one interval. No iteration count is
    // involved, so the bound does not drift with CPU speed.
    const POLL_INTERVAL: std::time::Duration = std::time::Duration::from_micros(100);
    let spin_deadline = std::time::Instant::now() + POLL_INTERVAL;
    loop {
        if let Some(target) = resolve() {
            return Ok(target);
        }
        check_abort()?;
        if std::time::Instant::now() < spin_deadline {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(POLL_INTERVAL);
        }
    }
}

/// What the fallback poll resolved to: already retired, or a
/// semaphore to wait on.
enum TimelineWaitResolution {
    Retired,
    Wait(sys::Semaphore),
}

/// Wait for the device-owner timeline to reach `seq`, with no total
/// timeout. A missing device/semaphore for a non-zero `seq` is an
/// error, never a silent return: callers reuse resources on the
/// strength of this wait.
pub(in crate::backend::vulkan) fn wait_until_owner_seq_at_least(
    state: &VulkanState,
    device: DeviceHandle,
    seq: u64,
) -> anyhow::Result<()> {
    if seq == 0 {
        return Ok(());
    }
    let ld =
        state.devices.logical.get(&device).ok_or_else(|| {
            anyhow::anyhow!("device {device} is gone waiting for owner seq {seq}")
        })?;
    let sem = owner_timeline_semaphore(state, device).ok_or_else(|| {
        anyhow::anyhow!("owner timeline semaphore missing waiting for seq {seq} on device {device}")
    })?;
    ld.wait_timeline_sliced(sem, seq)
}

/// Waits on the semaphore signalled for `seq`; waiting on an arbitrary context
/// past `seq` is unsound with per-context queues. No total timeout:
/// while the wait target is not yet registered, every poll
/// re-checks retirement, target appearance, the burned set, the
/// device-lost latch, and the submission worker's latched error,
/// and only those abort the wait.
pub(in crate::backend::vulkan) fn wait_until_device_seq_at_least(
    state: &VulkanState,
    device: DeviceHandle,
    seq: u64,
) -> anyhow::Result<()> {
    if seq == 0 {
        return Ok(());
    }
    let ld = state
        .devices
        .logical
        .get(&device)
        .ok_or_else(|| anyhow::anyhow!("device {device} is gone waiting for seq {seq}"))?;

    let resolution = poll_until_target(
        || {
            if advance_timeline_retired(state, device) >= seq {
                return Some(TimelineWaitResolution::Retired);
            }
            let target = lookup_timeline_wait_target(ld, seq)?;
            resolve_timeline_wait_semaphore(state, device, target).map(TimelineWaitResolution::Wait)
        },
        || {
            check_timeline_wait_abort(ld.is_burned_timeline_value(seq), ld.is_device_lost(), seq)?;
            ld.submission_worker.check_error()
        },
    )?;
    if let TimelineWaitResolution::Wait(sem) = resolution {
        ld.wait_timeline_sliced(sem, seq)?;
        let _ = advance_timeline_retired(state, device);
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::{check_timeline_wait_abort, poll_until_target};

    #[test]
    fn burned_or_lost_aborts_immediately() {
        assert!(check_timeline_wait_abort(false, false, 9).is_ok());
        let burned = check_timeline_wait_abort(true, false, 9).expect_err("burned aborts");
        assert!(burned.to_string().contains('9'));
        let lost = check_timeline_wait_abort(false, true, 9).expect_err("lost aborts");
        assert!(lost.to_string().contains("lost"));
    }

    #[test]
    fn poll_reaches_target_registered_late() {
        let mut polls = 0u32;
        let target = poll_until_target(
            || {
                polls += 1;
                (polls >= 4).then_some(polls)
            },
            || Ok(()),
        )
        .expect("late-registered target is reached");
        assert_eq!(target, 4);
    }

    #[test]
    fn poll_aborts_on_burned_instead_of_spinning() {
        let mut polls = 0u32;
        let error = poll_until_target(
            || {
                polls += 1;
                None::<u64>
            },
            || check_timeline_wait_abort(true, false, 9),
        )
        .expect_err("burned aborts the poll");
        assert!(error.to_string().contains('9'));
        assert_eq!(polls, 1, "abort is checked on the first poll");
    }

    #[test]
    fn poll_aborts_on_latched_worker_error() {
        let error = poll_until_target(
            || None::<u64>,
            || Err(anyhow::anyhow!("latched worker error")),
        )
        .expect_err("latched error aborts the poll");
        assert!(error.to_string().contains("latched"));
    }
}
