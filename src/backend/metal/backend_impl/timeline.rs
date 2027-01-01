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
        let state = self.shared.read();
        if gpu_progress_of(&state, ctx) >= value {
            // Already retired; a latched error for it surfaces in
            // `finish_timeline_wait`.
            return Ok(None);
        }
        let device = context::context_device(&state, ctx)?;
        let ld = state
            .devices
            .logical
            .get(&device)
            .context("Invalid device handle")?
            .clone();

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
                    ld: std::sync::Arc::clone(&ld),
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
        drop(state);
        Ok(Some(Box::new(MetalWaiterBlockingWait {
            waiter,
            value,
            ld,
        })))
    }

    fn finish_timeline_wait(
        &mut self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()> {
        let state = self.shared.write();
        let device = context::context_device(&state, ctx)?;
        // Drain deletions even when the worker or a command buffer
        // errored: the value is retired either way, and skipping the
        // drain would strand resources behind the failure.
        let mut first_error: Option<anyhow::Error> = None;
        if let Some(ld) = state.devices.logical.get(&device) {
            if let Err(error) = ld.submission_worker.flush() {
                first_error = Some(error);
            }
            if first_error.is_none()
                && let Err(error) = ld.submission_worker.check_error()
            {
                first_error = Some(error);
            }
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
        if first_error.is_none()
            && let Some(ld) = state.devices.logical.get(&device)
        {
            first_error = ld.take_cb_error();
            if first_error.is_none() && ld.is_device_lost() {
                first_error = Some(anyhow::anyhow!("Metal device lost"));
            }
        }
        drop(state);
        first_error.map_or_else(|| Ok(()), Err)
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
