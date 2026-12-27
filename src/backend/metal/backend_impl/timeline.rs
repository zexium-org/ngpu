//! Timeline wait and present-split trait impls.

use super::super::{
    Context, ContextHandle, FrameToken, MetalBackend, MutexExt, Result, context,
    drain_completed_cbs, drain_context_deletion_queue_up_to, gpu_progress_of,
    process_device_deletions_up_to, surface,
};
use super::waiters::{MetalCommandBufferBlockingWait, MetalWaiterBlockingWait};

impl crate::backend::GpuBackendTimelineWait for MetalBackend {
    fn take_timeline_submission_epoch_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<crate::backend::submission_worker::SubmissionEpochWait>> {
        let state = self.shared.read();
        if gpu_progress_of(&state, ctx) >= value {
            return Ok(None);
        }
        let device = context::context_device(&state, ctx)?;
        let Some(ld) = state.devices.logical.get(&device) else {
            return Ok(None);
        };
        let horizon = ld
            .timeline_scheduled_max
            .load(std::sync::atomic::Ordering::Acquire);
        if value == 0 || value > horizon {
            return Ok(None);
        }
        let wait = crate::backend::submission_worker::SubmissionEpochWait::new(
            std::sync::Arc::clone(&ld.submission_worker),
            value,
            horizon,
        );
        drop(state);
        Ok(Some(wait))
    }

    fn take_timeline_blocking_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<Box<dyn crate::backend::TimelineBlockingWait>>> {
        use std::sync::atomic::Ordering;

        let state = self.shared.read();
        if state.device_lost.load(Ordering::Relaxed) {
            anyhow::bail!("Metal device lost");
        }

        if gpu_progress_of(&state, ctx) >= value {
            return Ok(None);
        }

        let cb_to_wait = state.contexts.map.get(&ctx).and_then(|sc_arc| {
            let sc = sc_arc.lock_unpoisoned();
            sc.in_flight_command_buffers
                .iter()
                .find(|(tv, _)| *tv >= value)
                .map(|(_, cb)| MetalCommandBufferBlockingWait {
                    cb: cb.clone(),
                    event: sc.timeline_event.clone(),
                    waiter: sc.timeline_waiter.clone(),
                    value,
                    estimate_ns: std::sync::Arc::clone(&sc.host_wait_estimate_ns),
                })
        });

        if let Some(wait) = cb_to_wait {
            return Ok(Some(Box::new(wait)));
        }

        let waiter = state
            .contexts
            .map
            .get(&ctx)
            .context("Invalid context handle")?
            .lock_unpoisoned()
            .timeline_waiter
            .clone();
        Ok(Some(Box::new(MetalWaiterBlockingWait {
            waiter,
            value,
            device_lost: std::sync::Arc::clone(&state.device_lost),
        })))
    }

    fn finish_timeline_wait(
        &mut self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()> {
        use std::sync::atomic::Ordering;
        let state = self.shared.write();
        let device = context::context_device(&state, ctx)?;
        if let Some(ld) = state.devices.logical.get(&device) {
            let _ = ld.submission_worker.flush();
            ld.submission_worker.check_error()?;
        }
        let _dz = crate::tracy_zone!("mtl.wait_until.deletion_queue");
        let retired = context::device_retired(&state, device);
        if state.devices.logical.contains_key(&device) {
            if let Some(sc_arc) = state.contexts.map.get(&ctx) {
                let mut sc = sc_arc.lock_unpoisoned();
                drain_completed_cbs(&mut sc);
                drain_context_deletion_queue_up_to(&mut sc, value);
            }
            process_device_deletions_up_to(&state, device, value.min(retired));
        }
        let device_lost = state.device_lost.load(Ordering::Relaxed);
        drop(state);
        if device_lost {
            anyhow::bail!("Metal device lost");
        }
        Ok(())
    }
}

impl crate::backend::GpuBackendPresentSplit for MetalBackend {
    fn take_present_gpu_work(
        &mut self,
        frame: FrameToken,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<Box<dyn crate::backend::PresentGpuWork>> {
        let mut state = self.shared.write();
        surface::prepare_present_work(&mut state, frame, submit_tv)
    }

    fn finish_present(
        &mut self,
        finish: crate::backend::PresentFinishState,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<crate::timeline::TimelineValue> {
        let mut state = self.shared.write();
        surface::finish_present(&mut state, &finish, submit_tv)
    }
}
