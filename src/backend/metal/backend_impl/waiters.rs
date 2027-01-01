//! Submit-session and blocking-wait helper types.

use super::super::mtl::MTLSharedEvent as _;
use super::super::{
    ContextHandle, MetalBackend, MutexExt, Result, context, drain_context_deletion_queue_up_to,
    mtl, submit_session, types,
};

impl crate::backend::GpuBackendSubmitSession for MetalBackend {
    fn clone_context_submit_session(
        &self,
        ctx: ContextHandle,
        _backend: std::sync::Arc<std::sync::Mutex<Box<dyn crate::backend::GpuBackendMut>>>,
    ) -> anyhow::Result<std::sync::Arc<dyn crate::backend::ContextSubmitSession>> {
        // Session over shared tables; global handle not retained.
        let session = submit_session::MetalSubmitSession::clone_from_shared(&self.shared, ctx)?;
        Ok(session as std::sync::Arc<dyn crate::backend::ContextSubmitSession>)
    }
}

/// Wait for `value` signaled by `cb`. Polling the event beats
/// `waitUntilCompleted` by ~50 µs on M1, so a predicted wait blocks on the
/// completion-handler condvar until near the prediction, then polls with
/// `wfe`; overrunning the prediction falls back to `waitUntilCompleted`.
pub(super) struct MetalCommandBufferBlockingWait {
    pub(super) cb: mtl::CommandBufferWait,
    pub(super) event: mtl::SharedEvent,
    pub(super) waiter: types::TimelineWaiter,
    pub(super) value: crate::timeline::TimelineValue,
    pub(super) estimate_ns: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub(super) ld: types::SharedLogicalDevice,
}

impl MetalCommandBufferBlockingWait {
    const MIN_PREDICTED: std::time::Duration = std::time::Duration::from_micros(200);
    const POLL_LEAD: std::time::Duration = std::time::Duration::from_micros(200);
    /// Polling cap, so long submissions sleep instead of burning CPU in `wfe`.
    const MAX_POLL_WINDOW: std::time::Duration = std::time::Duration::from_micros(500);

    fn poll_predicted(&self, start: std::time::Instant, predicted: std::time::Duration) -> bool {
        use mtl::MTLCommandBufferStatus;
        if predicted < Self::MIN_PREDICTED {
            return false;
        }
        let lead = (predicted / 10).clamp(Self::POLL_LEAD, Self::MAX_POLL_WINDOW);
        let grace = (predicted / 4).clamp(Self::POLL_LEAD, Self::MAX_POLL_WINDOW);
        let poll_from = predicted.saturating_sub(lead);
        let poll_until = predicted + grace;
        if !poll_from.is_zero() && self.waiter.wait_until(self.value, poll_from) {
            return true;
        }
        let mut polls = 0u32;
        while self.event.signaledValue() < self.value {
            polls = polls.wrapping_add(1);
            if polls.is_multiple_of(256)
                && (start.elapsed() >= poll_until
                    || self.cb.status() == MTLCommandBufferStatus::Error)
            {
                return false;
            }
            wait_for_event();
        }
        true
    }
}

#[inline]
fn wait_for_event() {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("wfe", options(nomem, nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::hint::spin_loop();
}

impl crate::backend::TimelineBlockingWait for MetalCommandBufferBlockingWait {
    fn block(self: Box<Self>) -> Result<()> {
        use std::sync::atomic::Ordering;
        let _wz = crate::tracy_zone!("mtl.wait_until.waitUntilCompleted");
        let start = std::time::Instant::now();
        let predicted = std::time::Duration::from_nanos(self.estimate_ns.load(Ordering::Relaxed));
        if !self.poll_predicted(start, predicted) {
            self.cb.wait_until_completed();
        }
        let took = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.estimate_ns.store(took, Ordering::Relaxed);
        // An errored buffer retires the wait but is not success. The
        // completion handler latches first in the usual ordering; latch
        // here too in case it has not run yet.
        if self.cb.status() == mtl::MTLCommandBufferStatus::Error {
            let description =
                super::super::compute::read_command_buffer_error_description(self.cb.buffer_ref());
            self.ld.latch_cb_error(format!(
                "Metal command buffer (timeline={}) finished with status=Error: {description}",
                self.value
            ));
        }
        if let Some(error) = self.ld.take_cb_error() {
            return Err(error);
        }
        Ok(())
    }
}

pub(super) struct MetalWaiterBlockingWait {
    pub(super) waiter: types::TimelineWaiter,
    pub(super) value: crate::timeline::TimelineValue,
    pub(super) ld: types::SharedLogicalDevice,
}

impl crate::backend::TimelineBlockingWait for MetalWaiterBlockingWait {
    fn block(self: Box<Self>) -> Result<()> {
        let timeout = std::time::Duration::from_secs(300);
        let reached = {
            let _wz = crate::tracy_zone!("mtl.wait_until.condvar_fallback");
            self.waiter.wait_until(self.value, timeout)
        };
        if !reached {
            if let Some(error) = self.ld.take_cb_error() {
                return Err(error);
            }
            if self.ld.is_device_lost() {
                anyhow::bail!("Metal device lost");
            }
            anyhow::bail!("wait_until exceeded 300s");
        }
        if let Some(error) = self.ld.take_cb_error() {
            return Err(error);
        }
        Ok(())
    }
}

pub(super) struct MetalContextGpuProgress {
    pub(super) sc: types::SharedMetalSubmissionContext,
}

impl crate::backend::ContextGpuProgress for MetalContextGpuProgress {
    fn gpu_progress(&self) -> crate::timeline::TimelineValue {
        context::context_gpu_progress(&self.sc.lock_unpoisoned())
    }
}

pub(super) struct MetalContextDeferredDeletionFlush {
    pub(super) sc: types::SharedMetalSubmissionContext,
    pub(super) ld: types::SharedLogicalDevice,
}

impl crate::backend::ContextDeferredDeletionFlush for MetalContextDeferredDeletionFlush {
    fn flush(&self) {
        let ctx_signaled = if let Ok(sc) = self.sc.lock() {
            context::context_gpu_progress(&sc)
        } else {
            return;
        };
        let device_retired = self
            .ld
            .retired_floor
            .load(std::sync::atomic::Ordering::Relaxed)
            .max(ctx_signaled);
        if let Ok(mut sc) = self.sc.lock() {
            drain_context_deletion_queue_up_to(&mut sc, ctx_signaled);
        }
        self.ld.process_deletion_queue_up_to(device_retired, None);
    }
}

pub(super) struct MetalContextReclamationScope {
    pub(super) sc: types::SharedMetalSubmissionContext,
}

impl crate::backend::ContextReclamationScope for MetalContextReclamationScope {
    fn set_epoch(&self, epoch: Option<crate::timeline::TimelineValue>) {
        if let Ok(mut sc) = self.sc.lock() {
            sc.reclamation_context = epoch.map(|epoch| (std::thread::current().id(), epoch));
        }
    }
}
