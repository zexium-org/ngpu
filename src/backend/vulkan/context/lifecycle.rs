use super::super::types::{SubmissionContext, TimelineWaitTarget, VulkanState};
use super::super::{ContextHandle, DeviceHandle};
use crate::backend::ContextDestroyHandle;
use crate::backend::vulkan::sys;
use crate::checked::CheckedAt;
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context as _, Result};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

/// Undoes a partially created context on failure: joins the fence poller,
/// destroys the command pool and timeline semaphore, returns the compute
/// queue index to the free list, and unregisters the queue lock. Disarmed
/// once the context is published in the context map.
struct ContextSetupGuard {
    ld: super::super::types::SharedLogicalDevice,
    /// `Some` only for an exclusively owned queue index to return;
    /// shared-queue contexts own no index.
    queue_index: Option<usize>,
    timeline_semaphore: Option<sys::Semaphore>,
    command_pool: Option<sys::CommandPool>,
    fence_shutdown: Option<Arc<std::sync::atomic::AtomicBool>>,
    fence_thread: Option<std::thread::JoinHandle<()>>,
    armed: bool,
}

impl ContextSetupGuard {
    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ContextSetupGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        // The poller reads the semaphore, so join it before destroying it.
        // Nothing was published or submitted to, so no idle wait is needed.
        if let Some(shutdown) = &self.fence_shutdown {
            crate::backend::signal_fence::join_fence_poller(shutdown, self.fence_thread.take());
        }
        unsafe {
            if let Some(pool) = self.command_pool {
                self.ld.device.destroy_command_pool(pool);
            }
            if let Some(semaphore) = self.timeline_semaphore {
                self.ld.device.destroy_semaphore(semaphore);
            }
        }
        if let Some(queue_index) = self.queue_index {
            self.ld
                .free_compute_queue_indices
                .lock_unpoisoned()
                .push_back(queue_index);
        }
    }
}

/// On command-pool failure the timeline semaphore is destroyed before
/// returning, matching the setup guard's teardown.
fn create_timeline_and_pool(
    ld: &super::super::types::LogicalDevice,
    compute_family: u32,
) -> Result<(sys::Semaphore, sys::CommandPool)> {
    let mut timeline_sem_type = sys::vk_struct!(sys::VkSemaphoreTypeCreateInfo {
        semaphoreType: sys::VkSemaphoreType::SEMAPHORE_TYPE_TIMELINE,
        initialValue: 0
    });
    let timeline_sem_ci =
        sys::chain!(sys::vk_struct!(sys::VkSemaphoreCreateInfo {  }); &mut timeline_sem_type);
    let timeline_semaphore = unsafe { ld.device.create_semaphore(&timeline_sem_ci) }
        .context("Failed to create per-context Vulkan timeline semaphore")?;

    let pool_info = sys::vk_struct!(sys::VkCommandPoolCreateInfo {
        queueFamilyIndex: compute_family,
        flags: sys::CommandPoolCreate::RESET_COMMAND_BUFFER.bits()
    });
    match unsafe { ld.device.create_command_pool(&pool_info) } {
        Ok(command_pool) => Ok((timeline_semaphore, command_pool)),
        Err(error) => {
            unsafe { ld.device.destroy_semaphore(timeline_semaphore) };
            Err(anyhow::Error::from(error).context("Failed to create per-context command pool"))
        }
    }
}

pub(in crate::backend::vulkan) fn create(
    state: &mut VulkanState,
    device: DeviceHandle,
) -> Result<ContextHandle> {
    let ld = state
        .devices
        .logical
        .get(&device)
        .context("Invalid device handle")?
        .clone();

    // Prefer an exclusively owned compute queue; beyond the queue
    // count, contexts share a queue round-robin (with that queue's
    // submit lock) instead of failing creation. Each context keeps
    // its own timeline semaphore and command pool either way.
    let owned_queue_index = ld.free_compute_queue_indices.lock_unpoisoned().pop_front();
    let queue_index = match owned_queue_index {
        Some(index) => index,
        None => {
            anyhow::ensure!(
                !ld.compute_queues.is_empty(),
                "Vulkan device has no compute queues"
            );
            ld.next_shared_compute_queue.fetch_add(1, Ordering::Relaxed) % ld.compute_queues.len()
        }
    };
    // Armed until the context is published; any `?` below returns an
    // owned queue index and tears down whatever was created.
    let mut guard = ContextSetupGuard {
        ld: ld.clone(),
        queue_index: owned_queue_index,
        timeline_semaphore: None,
        command_pool: None,
        fence_shutdown: None,
        fence_thread: None,
        armed: true,
    };
    let queue = *ld.compute_queues.at(queue_index)?;
    let compute_family = ld.compute_queue_family;
    let queue_lock = ld
        .compute_queue_locks
        .get(queue_index)
        .map(Arc::clone)
        .context("compute queue lock missing for queue index")?;

    let (timeline_semaphore, command_pool) = create_timeline_and_pool(&ld, compute_family)?;
    guard.timeline_semaphore = Some(timeline_semaphore);
    guard.command_pool = Some(command_pool);

    let signal_queue = std::sync::Arc::new(crate::signal::SignalQueue::new());
    let fence_shutdown = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let timeline_semaphore_for_poll = timeline_semaphore;
    let device_for_poll = ld.device.clone();
    let signal_queue_poll = std::sync::Arc::clone(&signal_queue);
    let shutdown_poll = std::sync::Arc::clone(&fence_shutdown);
    guard.fence_shutdown = Some(Arc::clone(&fence_shutdown));
    guard.fence_thread = Some(crate::backend::signal_fence::spawn_fence_poller(
        crate::backend::signal_fence::FencePollerState {
            shutdown: shutdown_poll,
            signal_queue: signal_queue_poll,
            last_emitted_epoch: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            gpu_completed: std::sync::Arc::new(move || unsafe {
                device_for_poll
                    .get_semaphore_counter_value(timeline_semaphore_for_poll)
                    .unwrap_or(0)
            }),
        },
    ));

    let id = state.contexts.next_id;
    state.contexts.next_id = state.contexts.next_id.saturating_add(1);

    let instance = state.instance.clone();
    let frame_table = super::super::frame_table::init_context(state, &instance, device, &ld);

    state.contexts.map.write_unpoisoned().insert(
        id,
        Arc::new(Mutex::new(SubmissionContext {
            device,
            is_device_owner: false,
            queue,
            queue_family: compute_family,
            queue_index: owned_queue_index,
            queue_lock,
            timeline_semaphore,
            last_submitted_seq: 0,
            last_queue_submit: None,
            signal_queue,
            fence_shutdown,
            fence_thread: guard.fence_thread.take(),
            command_pool,
            free_cmd_buffers: Vec::new(),
            timeline_cmd_buffers: std::collections::HashMap::new(),
            graphics_timeline_cmd_buffers: std::collections::HashMap::new(),
            staging_belt: super::super::staging::StagingBelt::new(
                ld.limits.optimal_buffer_copy_offset_alignment,
                ld.retained_budget,
            ),
            texture_staging_pool: super::super::staging::TextureStagingPool::new(
                ld.retained_budget,
            ),
            deletion_queue: super::super::types::DeletionQueue::new(),
            frame_table,
            pending_gpu_profiles: Vec::new(),
        })),
    );
    guard.disarm();
    Ok(id)
}

pub(in crate::backend::vulkan) struct VulkanContextDestroyWork {
    ctx: ContextHandle,
    sc: SubmissionContext,
    ld: super::super::types::SharedLogicalDevice,
    buffers: super::super::types::SharedBufferTable,
}

impl ContextDestroyHandle for VulkanContextDestroyWork {
    fn wait(&self) -> Result<()> {
        // Surface worker failures instead of swallowing them, but still
        // wait for the timeline so teardown does not race in-flight work.
        let mut first_error = self.ld.submission_worker.flush().err();
        if self.sc.last_submitted_seq > 0 {
            if let Err(e) = self
                .ld
                .submission_worker
                .wait_submitted(self.sc.last_submitted_seq)
                && first_error.is_none()
            {
                first_error = Some(e);
            }
            if let Err(e) = self.ld.submission_worker.check_error()
                && first_error.is_none()
            {
                first_error = Some(e);
            }
            if let Err(e) = self
                .ld
                .wait_timeline_sliced(self.sc.timeline_semaphore, self.sc.last_submitted_seq)
                .context("Vulkan context destroy wait")
                && first_error.is_none()
            {
                first_error = Some(e);
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    fn finish(self: Box<Self>) -> Result<()> {
        finish_destroy(self);
        Ok(())
    }
}

pub(in crate::backend::vulkan) fn detach_for_destroy(
    state: &VulkanState,
    ctx: ContextHandle,
) -> Option<VulkanContextDestroyWork> {
    let sc_arc = state.contexts.map.write_unpoisoned().remove(&ctx)?;
    let sc_mutex = std::sync::Arc::try_unwrap(sc_arc)
        .map_err(|_| {
            tracing::error!("context {ctx} Arc still has extra owners at destroy; leaking");
        })
        .ok()?;
    let sc = sc_mutex
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = sc.device;
    let ld = state.devices.logical.get(&device)?.clone();
    Some(VulkanContextDestroyWork {
        ctx,
        sc,
        ld,
        buffers: std::sync::Arc::clone(&state.resources.buffers),
    })
}

fn finish_destroy(work: Box<VulkanContextDestroyWork>) {
    let VulkanContextDestroyWork {
        ctx,
        sc,
        ld,
        buffers,
    } = *work;
    teardown_submission_context(ctx, sc, &ld, &buffers);
}

pub(in crate::backend::vulkan) fn teardown_submission_context(
    ctx: ContextHandle,
    mut sc: SubmissionContext,
    ld: &super::super::types::SharedLogicalDevice,
    buffers: &super::super::types::SharedBufferTable,
) {
    let device = sc.device;

    let completed = unsafe {
        ld.device
            .get_semaphore_counter_value(sc.timeline_semaphore)
            .unwrap_or(0)
    };
    ld.retired_floor.fetch_max(completed, Ordering::Relaxed);
    if sc.is_device_owner {
        ld.timeline_wait_targets
            .lock_unpoisoned()
            .retain(|_, target| !matches!(target, TimelineWaitTarget::DeviceOwner));
        ld.timeline_retired.fetch_max(completed, Ordering::Relaxed);
    } else {
        ld.timeline_wait_targets
            .lock_unpoisoned()
            .retain(|_, target| !matches!(target, TimelineWaitTarget::Context(c) if *c == ctx));
    }
    ld.timeline_retired.fetch_max(completed, Ordering::Relaxed);

    let fence_thread = sc.fence_thread.take();
    crate::backend::signal_fence::join_fence_poller(&sc.fence_shutdown, fence_thread);

    let ctx_batch = sc.deletion_queue.flush_all_drain();
    if !ctx_batch.is_empty() {
        let mut registry = ld.descriptors.lock_unpoisoned();
        for r in ctx_batch {
            super::super::types::destroy_pending_deletion(ld, &mut registry, r);
        }
    }

    let profile_completed = if sc.last_submitted_seq > 0 {
        sc.last_submitted_seq
    } else {
        completed
    };
    super::super::pending_submit::vulkan_drain_pending_gpu_profiles_up_to(
        ld,
        &mut sc,
        profile_completed,
    );

    unsafe {
        sc.staging_belt.destroy_all(ld);
        sc.texture_staging_pool.destroy_all(ld);
        let command_pool = sc.command_pool;
        for (_, cbs) in sc.timeline_cmd_buffers.drain() {
            for cb in cbs {
                ld.device.free_command_buffers(command_pool, &[cb]);
            }
        }
        for (_, cbs) in sc.graphics_timeline_cmd_buffers.drain() {
            for cb in cbs {
                ld.free_device_cmd_buffers_now(&[cb]);
            }
        }
        for cb in sc.free_cmd_buffers.drain(..) {
            ld.device.free_command_buffers(command_pool, &[cb]);
        }
        ld.device.destroy_command_pool(sc.command_pool);
        ld.device.destroy_semaphore(sc.timeline_semaphore);
        if !sc.is_device_owner {
            if let Some(idx) = sc.queue_index {
                ld.free_compute_queue_indices
                    .lock_unpoisoned()
                    .push_back(idx);
            }
        }
        if !sc.is_device_owner {
            super::super::frame_table::destroy_context_resources(buffers, ld, &sc.frame_table);
        }
    }
    let _ = device;
}

/// Device destroy: owner and non-owner contexts alike. Extra `Arc`
/// owners leak the context (poller included), as before.
pub(in crate::backend::vulkan) fn destroy_context(
    state: &VulkanState,
    ld: &super::super::types::SharedLogicalDevice,
    ctx: ContextHandle,
) {
    let Some(sc_arc) = state.contexts.map.write_unpoisoned().remove(&ctx) else {
        return;
    };
    let Ok(sc_mutex) = std::sync::Arc::try_unwrap(sc_arc) else {
        tracing::error!("context {ctx} still has extra Arc owners at device destroy; leaking");
        return;
    };
    let sc = sc_mutex
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    teardown_submission_context(ctx, sc, ld, &state.resources.buffers);
}
