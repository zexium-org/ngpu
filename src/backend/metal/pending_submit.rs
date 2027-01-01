//! Async GPU submission work for the per-device submission worker.

use super::super::SurfaceHandle;
use super::mtl;
use super::objc_id::id;
use super::types::{SharedLogicalDevice, SharedMetalSubmissionContext, TimelineWaiter};
use crate::backend::submission_worker::{PendingSubmit, allocate_timeline_value};
use crate::sync::MutexExt;
use crate::timeline::TimelineValue;
use anyhow::Result;
use block2::RcBlock;
use mtl::{MTLBuffer as _, MTLCommandBuffer as _, MTLCommandQueue as _, MTLResource as _};
use objc2::msg_send;
use objc2::rc::autoreleasepool;
use objc2::runtime::ProtocolObject;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

pub(super) struct MetalHostSidecar {
    /// Producer waiter, value, and producer device: the device's
    /// lost latch is what aborts an unbounded wait on work that
    /// will never signal.
    pub host_observed: Vec<(TimelineWaiter, TimelineValue, SharedLogicalDevice)>,
    pub deferred_writes: Vec<MetalDeferredHostWrite>,
}

/// Bounds use the enqueue-time [`Self::logical_size`], not `MTLBuffer::length()`,
/// with checked arithmetic so a wrapping `offset + len` cannot feed `ptr.add`
/// an invalid offset from safe Rust.
pub(super) struct MetalDeferredHostWrite {
    pub buffer: mtl::Buffer,
    pub offset: u64,
    pub logical_size: u64,
    pub data: Arc<[u8]>,
}

fn apply_host_sidecar_before_gpu(sidecar: &MetalHostSidecar) -> Result<()> {
    if sidecar.host_observed.is_empty() && sidecar.deferred_writes.is_empty() {
        return Ok(());
    }
    let _tz = crate::tracy_zone!("ngpu.submit_worker.mtl.apply_host_sidecar_before_gpu");
    for (waiter, value, producer_ld) in &sidecar.host_observed {
        // No total cap: slices only re-check the producer latch.
        super::types::wait_until_sliced(waiter, *value, producer_ld).map_err(|error| {
            error.context(format!("host-observed wait for timeline value {value}"))
        })?;
    }
    for w in &sidecar.deferred_writes {
        let end = w.offset.checked_add(w.data.len() as u64).ok_or_else(|| {
            anyhow::anyhow!(
                "deferred host write: offset+len overflow (offset={}, len={})",
                w.offset,
                w.data.len()
            )
        })?;
        if end > w.logical_size {
            anyhow::bail!(
                "deferred host write: write exceeds logical buffer size (offset={}, len={}, logical_size={})",
                w.offset,
                w.data.len(),
                w.logical_size
            );
        }
        let offset_usize = usize::try_from(w.offset).map_err(|_| {
            anyhow::anyhow!(
                "deferred host write: offset {} does not fit usize",
                w.offset
            )
        })?;
        if w.buffer.storageMode() == mtl::MTLStorageMode::Private {
            anyhow::bail!("deferred host write: buffer is Private and has no CPU mapping");
        }
        let ptr = w.buffer.contents();
        unsafe {
            std::ptr::copy_nonoverlapping(
                w.data.as_ptr(),
                ptr.cast::<u8>().add(offset_usize).as_ptr(),
                w.data.len(),
            );
        }
    }
    Ok(())
}

pub(super) fn preallocate_device_timeline(ld: &SharedLogicalDevice) -> TimelineValue {
    let v = allocate_timeline_value(&ld.timeline_next);
    ld.timeline_scheduled_max.fetch_max(v, Ordering::Relaxed);
    v
}

/// Latch a non-`Completed` command-buffer status as this device's error.
/// Call before signaling the timeline waiter so woken waiters observe the
/// failure; the waiter is still signaled, so waits retire instead of
/// hanging behind work that will never complete.
fn latch_cb_status(
    ld: &SharedLogicalDevice,
    log_kind: &str,
    signal_value: TimelineValue,
    cb: &mtl::CommandBufferRef,
) {
    let status = cb.status();
    if status != mtl::MTLCommandBufferStatus::Completed {
        let description = super::compute::read_command_buffer_error_description(cb);
        tracing::error!(
            "GPU command buffer ({log_kind}, timeline={signal_value}) finished with status={status:?}: {description}"
        );
        ld.latch_cb_error(format!(
            "Metal command buffer ({log_kind}, timeline={signal_value}) finished with status={status:?}: {description}"
        ));
    }
}

/// Retire an allocated timeline value whose real command buffer will never
/// commit (host-sidecar failure, enqueue failure), so waits, deletion, and
/// slot reclamation do not stall behind a burned value.
///
/// Retirement goes through an empty command buffer on the same FIFO queue,
/// never a direct waiter signal: earlier committed work must retire first.
/// The caller must guarantee no earlier-allocated job is still queued in
/// the submission worker (worker `execute` satisfies this by FIFO order;
/// other callers use [`retire_after_worker_drain`]).
fn retire_timeline_value(
    ld: &SharedLogicalDevice,
    timeline_event: &mtl::SharedEvent,
    waiter: TimelineWaiter,
    signal_value: TimelineValue,
    on_complete: Option<Box<dyn FnOnce() + Send>>,
) {
    autoreleasepool(|_| {
        let Some(command_buffer) = ld
            .command_queue
            .commandBuffer()
            .map(mtl::CommandBuffer::from)
        else {
            // No queue left to order against; signaling directly is the
            // only way to keep waiters from hanging forever.
            ld.latch_cb_error(
                "Metal commandBuffer returned nil while retiring a timeline value".to_owned(),
            );
            waiter.signal(signal_value);
            if let Some(on_complete) = on_complete {
                on_complete();
            }
            return;
        };
        let on_complete = std::sync::Mutex::new(on_complete);
        let ld_handler = Arc::clone(ld);
        let handler = RcBlock::new(move |cb: NonNull<mtl::CommandBufferRef>| {
            let cb = unsafe { cb.as_ref() };
            latch_cb_status(&ld_handler, "retire", signal_value, cb);
            waiter.signal(signal_value);
            if let Ok(mut slot) = on_complete.lock()
                && let Some(on_complete) = slot.take()
            {
                on_complete();
            }
        });
        let _queue_guard = ld.queue_lock.lock_unpoisoned();
        unsafe {
            command_buffer.addCompletedHandler(RcBlock::as_ptr(&handler));
        }
        command_buffer
            .encodeSignalEvent_value(ProtocolObject::from_ref(&**timeline_event), signal_value);
        command_buffer.commit();
    });
}

/// [`retire_timeline_value`] for caller threads: drain the worker first so
/// the retirement command buffer cannot jump ahead of a queued submission
/// that was allocated earlier.
pub(super) fn retire_after_worker_drain(
    ld: &SharedLogicalDevice,
    timeline_event: &mtl::SharedEvent,
    waiter: TimelineWaiter,
    signal_value: TimelineValue,
    on_complete: Option<Box<dyn FnOnce() + Send>>,
) {
    // The caller already holds the error it will return; a flush error is
    // that same latched failure or a closed channel, either way the queue
    // is drained as far as it can be.
    let _ = ld.submission_worker.flush();
    retire_timeline_value(ld, timeline_event, waiter, signal_value, on_complete);
}

/// Commit synchronous caller-thread work (buffer-write blit, `render_to`)
/// in submission order and wait for it.
///
/// Holding `commit_order_lock` across the worker flush and the commit
/// means no queued submission is overtaken and none allocated later can
/// commit ahead; the FIFO queue then orders this buffer after all earlier
/// work. Completion advances `retired_floor` to the scheduled horizon
/// captured under the lock, so deletion barriers include this work even
/// though it carries no timeline value of its own.
pub(super) fn commit_synchronous(
    ld: &SharedLogicalDevice,
    command_buffer: &mtl::CommandBuffer,
    log_kind: &'static str,
) -> Result<()> {
    ld.ensure_alive()?;
    let horizon = {
        let _commit_order = ld.commit_order_lock.lock_unpoisoned();
        ld.submission_worker.flush()?;
        let horizon = ld.timeline_scheduled_max.load(Ordering::Relaxed);
        let _queue_guard = ld.queue_lock.lock_unpoisoned();
        command_buffer.commit();
        horizon
    };
    command_buffer.waitUntilCompleted();
    ld.retired_floor.fetch_max(horizon, Ordering::Relaxed);
    let status = command_buffer.status();
    if status != mtl::MTLCommandBufferStatus::Completed {
        let description = super::compute::read_command_buffer_error_description(command_buffer);
        ld.latch_cb_error(format!(
            "Metal command buffer ({log_kind}) finished with status={status:?}: {description}"
        ));
    }
    if let Some(error) = ld.take_cb_error() {
        return Err(error);
    }
    Ok(())
}

fn track_in_flight_cb(
    sc_arc: &SharedMetalSubmissionContext,
    signal_value: TimelineValue,
    command_buffer: &mtl::CommandBuffer,
) -> Arc<crate::context::GpuTimingAccumulator> {
    let mut sc = sc_arc.lock_unpoisoned();
    sc.in_flight_command_buffers
        .push_back((signal_value, command_buffer.wait_handle()));
    super::drain_completed_cbs(&mut sc);
    Arc::clone(&sc.gpu_timing)
}

fn untrack_in_flight_cb(sc_arc: &SharedMetalSubmissionContext, signal_value: TimelineValue) {
    let mut sc = sc_arc.lock_unpoisoned();
    if sc
        .in_flight_command_buffers
        .back()
        .is_some_and(|(tv, _)| *tv == signal_value)
    {
        sc.in_flight_command_buffers.pop_back();
    }
}

struct MetalCommitPendingSubmit {
    logical_device: SharedLogicalDevice,
    command_buffer: mtl::CommandBuffer,
    signal_value: TimelineValue,
    timeline_event: mtl::SharedEvent,
    waiter: TimelineWaiter,
    gpu_timing: Option<Arc<crate::context::GpuTimingAccumulator>>,
    host_sidecar: MetalHostSidecar,
    log_kind: &'static str,
    api_log_commit: bool,
    compute_commit_instant: Option<Instant>,
}

impl PendingSubmit for MetalCommitPendingSubmit {
    fn execute(self: Box<Self>) -> Result<()> {
        autoreleasepool(|_| {
            let _tz = crate::tracy_zone!("ngpu.submit_worker.mtl.commit", self.log_kind);
            if let Err(error) = apply_host_sidecar_before_gpu(&self.host_sidecar) {
                // The real buffer never commits; retire its timeline value
                // in queue order instead of burning it.
                retire_timeline_value(
                    &self.logical_device,
                    &self.timeline_event,
                    self.waiter.clone(),
                    self.signal_value,
                    None,
                );
                return Err(error);
            }
            let command_buffer_ref: &mtl::CommandBufferRef = &self.command_buffer;
            let _queue_guard = self.logical_device.queue_lock.lock_unpoisoned();
            if self.api_log_commit && super::api_log::enabled() {
                super::api_log::log_commit(self.signal_value);
            }
            let signal_value = self.signal_value;
            let waiter = self.waiter.clone();
            let gpu_timing = self.gpu_timing;
            let log_kind = self.log_kind;
            let commit_instant = self.compute_commit_instant;
            let ld_handler = Arc::clone(&self.logical_device);
            let handler = RcBlock::new(move |cb: NonNull<mtl::CommandBufferRef>| {
                let cb = unsafe { cb.as_ref() };
                latch_cb_status(&ld_handler, log_kind, signal_value, cb);
                let need_gpu_times = gpu_timing.is_some()
                    || commit_instant.is_some()
                    || crate::gpu_profiler::gpu_profile_enabled();
                if need_gpu_times {
                    let (gpu_start, gpu_end): (f64, f64) =
                        unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) };
                    if let Some(ref timing) = gpu_timing {
                        timing.record_interval_secs(gpu_start, gpu_end);
                    }
                    let gpu_ms = (gpu_end - gpu_start) * 1000.0;
                    if let Some(start) = commit_instant {
                        let cpu_lifetime = start.elapsed();
                        tracing::debug!(
                            "[mtl.cb_done] kind={log_kind} signal_value={signal_value} commit_to_complete={cpu_lifetime:?} gpu_exec={gpu_ms:.3}ms"
                        );
                    }
                    if crate::gpu_profiler::gpu_profile_enabled() {
                        crate::gpu_profiler::log_cb_timing("metal", signal_value, gpu_ms);
                    }
                }
                waiter.signal(signal_value);
            });
            unsafe {
                command_buffer_ref.addCompletedHandler(RcBlock::as_ptr(&handler));
            }
            command_buffer_ref.encodeSignalEvent_value(
                ProtocolObject::from_ref(&*self.timeline_event),
                signal_value,
            );
            tracing::debug!(
                "[mtl.cb_commit] kind={} signal_value={signal_value} queue=command_queue",
                self.log_kind
            );
            {
                let _commit = crate::tracy_zone!("ngpu.submit_worker.mtl.execute_and_signal");
                command_buffer_ref.commit();
            }

            Ok(())
        })
    }
}

#[expect(clippy::too_many_arguments)]
pub(super) fn enqueue_metal_commit(
    ld: &SharedLogicalDevice,
    command_buffer: mtl::CommandBuffer,
    signal_value: TimelineValue,
    timeline_event: mtl::SharedEvent,
    waiter: TimelineWaiter,
    host_sidecar: MetalHostSidecar,
    sc_arc: Option<&SharedMetalSubmissionContext>,
    log_kind: &'static str,
    api_log_commit: bool,
    compute_commit_instant: Option<Instant>,
) -> Result<()> {
    // Every error path retires `signal_value`: it was already allocated and
    // recorded in the scheduled horizon, so returning without signaling it
    // would burn the value and stall waits/deletion behind it. Retiring
    // after a worker drain keeps queue order even if the inline path fell
    // back to enqueueing and the real buffer did commit.
    let retire_event = timeline_event.clone();
    let retire_waiter = waiter.clone();
    if let Err(e) = ld.submission_worker.check_error() {
        retire_after_worker_drain(ld, &retire_event, retire_waiter, signal_value, None);
        return Err(e);
    }
    let gpu_timing = sc_arc.map(|sc| track_in_flight_cb(sc, signal_value, &command_buffer));
    let inline = host_sidecar.host_observed.is_empty()
        && host_sidecar.deferred_writes.is_empty()
        && ld.submission_worker.is_idle();
    let work = Box::new(MetalCommitPendingSubmit {
        logical_device: std::sync::Arc::clone(ld),
        command_buffer,
        signal_value,
        timeline_event,
        waiter,
        gpu_timing,
        host_sidecar,
        log_kind,
        api_log_commit,
        compute_commit_instant,
    });
    let submitted = if inline {
        ld.submission_worker.execute_immediately(signal_value, work)
    } else {
        ld.submission_worker.enqueue(signal_value, work)
    };
    match submitted {
        Ok(()) => Ok(()),
        Err(e) => {
            if let Some(sc_arc) = sc_arc {
                untrack_in_flight_cb(sc_arc, signal_value);
            }
            retire_after_worker_drain(ld, &retire_event, retire_waiter, signal_value, None);
            Err(e)
        }
    }
}

struct MetalPresentPendingSubmit {
    logical_device: SharedLogicalDevice,
    command_buffer: mtl::CommandBuffer,
    signal_value: TimelineValue,
    timeline_event: mtl::SharedEvent,
    waiter: TimelineWaiter,
    gpu_timing: Arc<crate::context::GpuTimingAccumulator>,
    surface: SurfaceHandle,
    drawable_ptr: usize,
    return_image: Option<u32>,
    signal_queue_present: std::sync::Arc<crate::signal::SignalQueue>,
    return_pending: std::sync::Arc<std::sync::Mutex<Vec<(SurfaceHandle, u32)>>>,
}

impl PendingSubmit for MetalPresentPendingSubmit {
    fn execute(self: Box<Self>) -> Result<()> {
        autoreleasepool(|_| {
            let _tz = crate::tracy_zone!("ngpu.submit_worker.mtl.present");

            let command_buffer: &mtl::CommandBufferRef = &self.command_buffer;
            let _queue_guard = self.logical_device.queue_lock.lock_unpoisoned();
            let signal_value = self.signal_value;
            let drawable_ptr = self.drawable_ptr as id;
            let drawable_ref: &mtl::DrawableRef =
                unsafe { &*(drawable_ptr as *const mtl::DrawableRef) };

            command_buffer.encodeSignalEvent_value(
                ProtocolObject::from_ref(&*self.timeline_event),
                signal_value,
            );
            let return_image = self.return_image;
            let surface = self.surface;
            let signal_queue_present = std::sync::Arc::clone(&self.signal_queue_present);
            let return_pending = std::sync::Arc::clone(&self.return_pending);
            let waiter = self.waiter.clone();
            let gpu_timing = self.gpu_timing;
            let ld_handler = Arc::clone(&self.logical_device);
            let handler = RcBlock::new(move |cb: NonNull<mtl::CommandBufferRef>| {
                let cb = unsafe { cb.as_ref() };
                latch_cb_status(&ld_handler, "present", signal_value, cb);
                let (gpu_start, gpu_end): (f64, f64) =
                    unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) };
                gpu_timing.record_interval_secs(gpu_start, gpu_end);
                waiter.signal(signal_value);
                if let Some(idx) = return_image {
                    signal_queue_present
                        .push(crate::signal::Signal::SwapchainReturned { image_index: idx });
                    if let Ok(mut pending) = return_pending.lock() {
                        pending.push((surface, idx));
                    }
                }
            });
            unsafe {
                command_buffer.addCompletedHandler(RcBlock::as_ptr(&handler));
            }
            command_buffer.presentDrawable(drawable_ref);
            if super::api_log::enabled() {
                super::api_log::log_present_drawable(signal_value);
            }
            {
                let _commit = crate::tracy_zone!("ngpu.submit_worker.mtl.execute_and_signal");
                command_buffer.commit();
            }

            unsafe {
                let (): () = msg_send![drawable_ptr, release];
            }

            Ok(())
        })
    }
}

#[expect(clippy::too_many_arguments)]
pub(super) fn enqueue_metal_present(
    ld: &SharedLogicalDevice,
    command_buffer: mtl::CommandBuffer,
    signal_value: TimelineValue,
    timeline_event: mtl::SharedEvent,
    waiter: TimelineWaiter,
    sc_arc: &SharedMetalSubmissionContext,
    surface: SurfaceHandle,
    drawable_ptr: usize,
    return_image: Option<u32>,
    signal_queue_present: std::sync::Arc<crate::signal::SignalQueue>,
    return_pending: std::sync::Arc<std::sync::Mutex<Vec<(SurfaceHandle, u32)>>>,
) -> Result<()> {
    ld.timeline_scheduled_max
        .fetch_max(signal_value, Ordering::Relaxed);
    // On failure the present never runs: retire the timeline value in
    // queue order, still deliver the swapchain return, and release the
    // retained drawable instead of leaking all three.
    let retire_event = timeline_event.clone();
    let retire_waiter = waiter.clone();
    let return_signal_queue = Arc::clone(&signal_queue_present);
    let return_pending_cleanup = Arc::clone(&return_pending);
    let cleanup = |ld: &SharedLogicalDevice| {
        // Release the drawable only once the retirement buffer completes:
        // earlier queued work may still write its texture, and releasing
        // the retain early would return it to the drawable pool mid-write.
        let on_complete: Box<dyn FnOnce() + Send> = Box::new(move || {
            if let Some(idx) = return_image {
                return_signal_queue
                    .push(crate::signal::Signal::SwapchainReturned { image_index: idx });
                if let Ok(mut pending) = return_pending_cleanup.lock() {
                    pending.push((surface, idx));
                }
            }
            unsafe {
                let (): () = msg_send![drawable_ptr as id, release];
            }
        });
        retire_after_worker_drain(
            ld,
            &retire_event,
            retire_waiter.clone(),
            signal_value,
            Some(on_complete),
        );
    };
    if let Err(e) = ld.submission_worker.check_error() {
        cleanup(ld);
        return Err(e);
    }
    let gpu_timing = track_in_flight_cb(sc_arc, signal_value, &command_buffer);
    match ld.submission_worker.enqueue(
        signal_value,
        Box::new(MetalPresentPendingSubmit {
            logical_device: std::sync::Arc::clone(ld),
            command_buffer,
            signal_value,
            timeline_event,
            waiter,
            gpu_timing,
            surface,
            drawable_ptr,
            return_image,
            signal_queue_present,
            return_pending,
        }),
    ) {
        Ok(()) => Ok(()),
        Err(e) => {
            untrack_in_flight_cb(sc_arc, signal_value);
            cleanup(ld);
            Err(e)
        }
    }
}
