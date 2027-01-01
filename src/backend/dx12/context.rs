use super::types::{Dx12State, Dx12SubmissionContext, PendingDeletion};
use super::{ContextHandle, DeviceHandle};
use crate::backend::ContextDestroyHandle;
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context as _, Result};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_DESC, D3D12_COMMAND_QUEUE_FLAG_NONE,
    D3D12_COMMAND_QUEUE_PRIORITY_NORMAL, D3D12_FENCE_FLAG_NONE, ID3D12CommandAllocator,
    ID3D12CommandQueue, ID3D12Fence,
};

pub(super) fn create(state: &mut Dx12State, device: DeviceHandle) -> Result<ContextHandle> {
    let ld = state
        .devices
        .logical
        .get(&device)
        .context("Invalid device handle")?
        .clone();
    let is_warp = ld.adapter_id == super::WARP_ADAPTER_ID;

    let fence: ID3D12Fence = unsafe { ld.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
        .context("Failed to create per-context DX12 fence")?;

    let queue_desc = D3D12_COMMAND_QUEUE_DESC {
        Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
        Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
        Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
        NodeMask: 0,
    };
    let command_queue: ID3D12CommandQueue =
        unsafe { ld.device.CreateCommandQueue(&raw const queue_desc) }
            .context("Failed to create per-context DX12 compute command queue")?;
    let queue_lock = std::sync::Arc::new(std::sync::Mutex::new(()));

    let compute_initial_allocator: ID3D12CommandAllocator = unsafe {
        ld.device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
    }
    .context("Failed to create per-context compute command allocator")?;
    let compute_allocator_pool = vec![super::types::ComputeAllocatorSlot {
        allocator: compute_initial_allocator,
        fence_value: 0,
        command_list: None,
        pre_reset: false,
        in_recording: false,
    }];

    let signal_queue = std::sync::Arc::new(crate::signal::SignalQueue::new());
    let fence_shutdown = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let fence_for_poll = fence.clone();
    let signal_queue_poll = std::sync::Arc::clone(&signal_queue);
    let shutdown_poll = std::sync::Arc::clone(&fence_shutdown);
    let fence_thread = Some(crate::backend::signal_fence::spawn_fence_poller(
        crate::backend::signal_fence::FencePollerState {
            shutdown: shutdown_poll,
            signal_queue: signal_queue_poll,
            last_emitted_epoch: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
            gpu_completed: std::sync::Arc::new(move || unsafe {
                fence_for_poll.GetCompletedValue()
            }),
        },
    ));

    let id = state.contexts.next_id;
    state.contexts.next_id = state.contexts.next_id.saturating_add(1);

    let frame_table = super::frame_table::init_context(state, device, &ld)?;
    let last_submitted_seq = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));

    state.contexts.fences.write_unpoisoned().insert(
        id,
        (
            device,
            fence.clone(),
            std::sync::Arc::clone(&last_submitted_seq),
        ),
    );
    state.contexts.map.write_unpoisoned().insert(
        id,
        std::sync::Arc::new(std::sync::Mutex::new(Dx12SubmissionContext {
            device,
            fence,
            command_queue,
            queue_lock,
            last_submitted_seq,
            last_submit_on_device_queue: false,
            signal_queue,
            fence_shutdown,
            fence_thread,
            compute_allocator_pool,
            allocator_recycle_hint: 0,
            staging_belt: super::staging::StagingBelt::new(
                super::staging::DEFAULT_STAGING_CHUNK_SIZE,
            ),
            texture_staging_pool: super::staging::TextureStagingPool::new(),
            deletion_queue: super::types::DeletionQueue::new(),
            frame_table,
            reclamation_context: None,
            pending_gpu_profiles: Vec::new(),
        })),
    );
    if super::api_log::enabled() {
        super::api_log::log_context_create(device, id, is_warp);
    }
    Ok(id)
}

/// Contexts on `device` via the lock-free `context_fences` map: scanning the global
/// context map and locking every `sc_arc` would serialize destroys against unrelated
/// contexts' GPU waits.
fn contexts_on_device(state: &Dx12State, device: DeviceHandle) -> Vec<ContextHandle> {
    let result: Vec<ContextHandle> = state
        .contexts
        .fences
        .read_unpoisoned()
        .iter()
        .filter(|(_, (dev, _, _))| *dev == device)
        .map(|(h, _)| *h)
        .collect();
    result
}

pub(super) fn sole_context_on_device(
    state: &Dx12State,
    device: DeviceHandle,
) -> Option<ContextHandle> {
    // Destroy-path fast path: no collection, stop at the second match.
    let mut sole = None;
    for (handle, (dev, _, _)) in state.contexts.fences.read_unpoisoned().iter() {
        if *dev == device {
            if sole.is_some() {
                return None;
            }
            sole = Some(*handle);
        }
    }
    sole
}

pub(super) fn destroy_attribution_context(
    state: &Dx12State,
    device: DeviceHandle,
) -> Option<ContextHandle> {
    sole_context_on_device(state, device)
}

/// Reads `last_submitted_seq` lock-free (no `sc` mutex).
pub(super) fn reclamation_barrier_for_context(state: &Dx12State, ctx: ContextHandle) -> u64 {
    state
        .contexts
        .fences
        .read_unpoisoned()
        .get(&ctx)
        .map_or(0, |(_, _, seq)| {
            seq.load(std::sync::atomic::Ordering::Relaxed)
        })
}

/// Covers uses that never update `slot_last_seen` (e.g. `CopyBuffer`): every live
/// context on the device must retire its last submit first.
pub(super) fn reclamation_requirements_all_contexts(
    state: &Dx12State,
    device: DeviceHandle,
) -> Vec<(ContextHandle, u64)> {
    reclamation_requirements_from_fences(&state.contexts.fences.read_unpoisoned(), device)
}

/// Snapshot of every live context on `device`: slot reclamation fallback for
/// uses that record no slot usage.
pub(super) fn reclamation_requirements_from_fences(
    fences: &std::collections::HashMap<ContextHandle, super::types::ContextFenceEntry>,
    device: DeviceHandle,
) -> Vec<(ContextHandle, u64)> {
    // Single-context fast path: one requirement, no scan bookkeeping.
    if fences.len() == 1 {
        return fences
            .iter()
            .filter(|(_, (dev, _, _))| *dev == device)
            .map(|(h, (_, _, seq))| (*h, seq.load(std::sync::atomic::Ordering::Relaxed)))
            .collect();
    }
    fences
        .iter()
        .filter(|(_, (dev, _, _))| *dev == device)
        .map(|(h, (_, _, seq))| (*h, seq.load(std::sync::atomic::Ordering::Relaxed)))
        .collect()
}

pub(super) fn reclamation_requirements(
    state: &Dx12State,
    device: DeviceHandle,
    ctx_h: Option<ContextHandle>,
) -> Vec<(ContextHandle, u64)> {
    ctx_h.map_or_else(
        || reclamation_requirements_all_contexts(state, device),
        |ctx| vec![(ctx, reclamation_barrier_for_context(state, ctx))],
    )
}

/// Queues `deletion` on the device deletion queue, gated on every live
/// context on the device retiring its last submit (sole-context attribution
/// narrows it to that context). Submit and destroy are serialized by the
/// backend lock and submits publish `last_submitted_seq` synchronously, so
/// the snapshot covers every submit that could reference the resource.
/// If the device is already gone its teardown has waited for the GPU, so
/// dropping `deletion` here is safe.
pub(super) fn queue_deferred_deletion(
    state: &Dx12State,
    device: DeviceHandle,
    deletion: PendingDeletion,
) {
    let Some(ld) = state.devices.logical.get(&device) else {
        return;
    };
    let ctx_h = destroy_attribution_context(state, device);
    let requirements = reclamation_requirements(state, device, ctx_h);
    ld.deletion_queue
        .lock_unpoisoned()
        .queue(requirements, deletion);
}

#[expect(
    dead_code,
    reason = "reserved for thread-pinned reclamation scope (Metal parity)"
)]
pub(super) fn context_handle_for_thread(
    state: &Dx12State,
    device: DeviceHandle,
) -> Option<ContextHandle> {
    let thread = std::thread::current().id();
    let contexts = state.contexts.map.read_unpoisoned();
    contexts_on_device(state, device).into_iter().find_map(|h| {
        let sc_arc = contexts.get(&h)?;
        let sc = sc_arc.lock_unpoisoned();
        if let Some((t, _)) = sc.reclamation_context
            && t == thread
        {
            return Some(h);
        }
        drop(sc);
        None
    })
}

/// Drains every context's own queue/fence: the device queue alone does not observe
/// per-context GPU work.
pub(super) fn wait_for_all_contexts_on_device(
    state: &Dx12State,
    device: DeviceHandle,
) -> Result<()> {
    let mut first_error: Option<anyhow::Error> = None;
    for ctx in contexts_on_device(state, device) {
        let Some((fence, seq)) =
            state
                .contexts
                .fences
                .read_unpoisoned()
                .get(&ctx)
                .map(|(_, fence, seq)| {
                    (
                        fence.clone(),
                        seq.load(std::sync::atomic::Ordering::Relaxed),
                    )
                })
        else {
            continue;
        };
        if seq > 0
            && let Err(e) = super::utils::wait_for_fence(&fence, seq)
            && first_error.is_none()
        {
            first_error = Some(e);
        }
    }
    first_error.map_or(Ok(()), Err)
}

/// True when every context fence on `device` has retired its last submit
/// (or the device was removed, which terminates in-flight work). Teardown
/// paths that cannot return an error leak instead of releasing resources
/// while this is false.
pub(super) fn contexts_retired_on_device(state: &Dx12State, device: DeviceHandle) -> bool {
    let fences = state.contexts.fences.read_unpoisoned();
    fences
        .values()
        .filter(|(dev, _, _)| *dev == device)
        .all(|(_, fence, seq)| {
            let completed = unsafe { fence.GetCompletedValue() };
            completed == u64::MAX || completed >= seq.load(std::sync::atomic::Ordering::Relaxed)
        })
}

pub(super) struct Dx12ContextDestroyWork {
    ctx: ContextHandle,
    sc: super::types::SharedSubmissionContext,
    device: DeviceHandle,
    ld: super::types::SharedLogicalDevice,
    buffers: super::types::SharedBufferTable,
    context_fences: std::sync::Arc<
        std::sync::RwLock<
            std::collections::HashMap<ContextHandle, super::types::ContextFenceEntry>,
        >,
    >,
    /// Set when the fence never retired the last submit: `finish` must
    /// leak the context state rather than release in-flight resources.
    release_unsafe: std::sync::atomic::AtomicBool,
}

impl ContextDestroyHandle for Dx12ContextDestroyWork {
    fn wait(&self) -> Result<()> {
        let (last_submitted, fence) = {
            let sc = self.sc.lock_unpoisoned();
            (
                sc.last_submitted_seq
                    .load(std::sync::atomic::Ordering::Relaxed),
                sc.fence.clone(),
            )
        };
        super::teardown_diag(format_args!(
            "context wait start ctx={} device={} last_submitted={last_submitted}",
            self.ctx, self.device
        ));
        // Flush and fence wait both run even if one fails: a latched
        // worker error does not imply the GPU work is still in flight,
        // and only the fence decides whether release is safe.
        let mut first_error: Option<anyhow::Error> = self.ld.submission_worker.flush().err();
        if let Err(e) = self.ld.submission_worker.check_error()
            && first_error.is_none()
        {
            first_error = Some(e);
        }
        super::teardown_diag(format_args!(
            "context worker flushed ctx={} device={}",
            self.ctx, self.device
        ));
        if last_submitted > 0
            && let Err(e) = super::utils::wait_for_fence(&fence, last_submitted)
            && first_error.is_none()
        {
            first_error = Some(e);
        }
        let completed = unsafe { fence.GetCompletedValue() };
        if completed != u64::MAX && completed < last_submitted {
            self.release_unsafe
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(e) = first_error {
            return Err(e);
        }
        super::teardown_diag(format_args!(
            "context wait done ctx={} device={}",
            self.ctx, self.device
        ));
        Ok(())
    }

    fn finish(self: Box<Self>) -> Result<()> {
        finish_destroy(*self);
        Ok(())
    }
}

pub(super) fn detach_for_destroy(
    state: &Dx12State,
    ctx: ContextHandle,
) -> Option<Dx12ContextDestroyWork> {
    let sc = state.contexts.map.write_unpoisoned().remove(&ctx)?;

    let device = sc.lock_unpoisoned().device;
    let ld = state.devices.logical.get(&device)?.clone();

    Some(Dx12ContextDestroyWork {
        ctx,
        sc,
        device,
        ld,
        buffers: std::sync::Arc::clone(&state.resources.buffers),
        context_fences: std::sync::Arc::clone(&state.contexts.fences),
        release_unsafe: std::sync::atomic::AtomicBool::new(false),
    })
}

fn finish_destroy(work: Dx12ContextDestroyWork) {
    super::teardown_diag(format_args!(
        "context finish start ctx={} device={}",
        work.ctx, work.device
    ));
    let _lifetime = super::DEVICE_LIFETIME_LOCK.lock_unpoisoned();
    let Dx12ContextDestroyWork {
        ctx,
        sc,
        device,
        ld,
        buffers,
        context_fences,
        release_unsafe,
    } = work;

    if release_unsafe.load(std::sync::atomic::Ordering::Relaxed) {
        tracing::error!("context {ctx} fence never retired its last submit; leaking context state");
        {
            let mut sc_guard = sc.lock_unpoisoned();
            let shutdown = std::sync::Arc::clone(&sc_guard.fence_shutdown);
            let thread = sc_guard.fence_thread.take();
            drop(sc_guard);
            crate::backend::signal_fence::join_fence_poller(&shutdown, thread);
        }
        context_fences.write_unpoisoned().remove(&ctx);
        std::mem::forget(sc);
        return;
    }

    let sc_mutex = match std::sync::Arc::try_unwrap(sc) {
        Ok(mutex) => mutex,
        Err(arc) => {
            tracing::error!(
                "context {ctx} Arc still has extra owners at destroy finish (count={}); leaking context state",
                std::sync::Arc::strong_count(&arc)
            );
            {
                let mut sc_guard = arc.lock_unpoisoned();
                let shutdown = std::sync::Arc::clone(&sc_guard.fence_shutdown);
                let thread = sc_guard.fence_thread.take();
                drop(sc_guard);
                crate::backend::signal_fence::join_fence_poller(&shutdown, thread);
            }
            context_fences.write_unpoisoned().remove(&ctx);
            std::mem::forget(arc);
            return;
        }
    };
    let mut sc = sc_mutex
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let completed_after_wait = unsafe { sc.fence.GetCompletedValue() };
    if completed_after_wait == u64::MAX && super::api_log::enabled() {
        let hresult: i32 = match unsafe { ld.device.GetDeviceRemovedReason() } {
            Ok(()) => 0,
            Err(e) => e.code().0,
        };
        super::api_log::log_device_removed(device, hresult);
    }

    let completed = unsafe { sc.fence.GetCompletedValue() };
    ld.retired_floor
        .fetch_max(completed, std::sync::atomic::Ordering::Relaxed);

    crate::backend::signal_fence::join_fence_poller(&sc.fence_shutdown, sc.fence_thread.take());

    unsafe { sc.staging_belt.destroy_all() };
    unsafe { sc.texture_staging_pool.destroy_all() };

    let batch = sc.deletion_queue.drain_everything();
    super::teardown_diag(format_args!(
        "context finish staging destroyed ctx={ctx} device={device} deletions={}",
        batch.len()
    ));
    if !batch.is_empty() {
        let mut registry = ld.descriptors.lock_unpoisoned();
        for resource in batch {
            super::types::destroy_pending_deletion(&ld, &mut registry, resource, Vec::new());
        }
    }

    super::context::drain_pending_gpu_profiles_up_to(&ld, &mut sc, completed);

    let fallback = reclamation_requirements_from_fences(&context_fences.read_unpoisoned(), device);
    super::frame_table::destroy_context_resources(&buffers, &ld, &sc.frame_table, &fallback);

    context_fences.write_unpoisoned().remove(&ctx);

    if super::api_log::enabled() {
        super::api_log::log_context_destroy(device, ctx);
    }
    super::teardown_diag(format_args!(
        "context finish done ctx={ctx} device={device}"
    ));
}

pub(super) fn drain_context_deletion_queue_up_to(
    ld: &super::types::LogicalDevice,
    sc: &mut super::types::Dx12SubmissionContext,
    completed: u64,
) {
    let batch = sc.deletion_queue.drain_up_to_completed(completed);
    if super::rt_trace_enabled() && !batch.is_empty() {
        eprintln!(
            "[ngpu dx12 rt] deletion drain completed={completed} releasing {}",
            batch.len()
        );
    }
    if batch.is_empty() {
        return;
    }
    let mut registry = ld.descriptors.lock_unpoisoned();
    for resource in batch {
        super::types::destroy_pending_deletion(ld, &mut registry, resource, Vec::new());
    }
}

pub(super) fn drain_pending_gpu_profiles_up_to(
    ld: &super::types::LogicalDevice,
    sc: &mut super::types::Dx12SubmissionContext,
    completed: u64,
) {
    if sc.pending_gpu_profiles.is_empty() {
        return;
    }
    let _tz = crate::tracy_zone!("ngpu.gpu_profile_readback");
    let (ready, pending): (Vec<_>, Vec<_>) = sc
        .pending_gpu_profiles
        .drain(..)
        .partition(|(tv, _)| *tv <= completed);
    sc.pending_gpu_profiles = pending;
    for (tv, prof) in ready {
        if let Err(e) = super::compute::dx12_readback_gpu_profile(&ld.command_queue, tv, &prof) {
            tracing::warn!("NGPU_GPU_PROFILE: DX12 readback failed: {e}");
        }
    }
}

pub(super) fn context_device(state: &Dx12State, ctx: ContextHandle) -> Result<DeviceHandle> {
    Ok(state
        .contexts
        .map
        .read_unpoisoned()
        .get(&ctx)
        .context("invalid context handle")?
        .lock_unpoisoned()
        .device)
}
