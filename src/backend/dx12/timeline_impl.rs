use super::instance::Dx12Backend;
use super::waiters::Dx12TimelineBlockingWait;
use super::{compute, context, diagnostic, surface};
use crate::backend::{ContextHandle, FrameToken, GpuBackendMut};
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};

impl crate::backend::GpuBackendTimelineWait for Dx12Backend {
    fn take_timeline_submission_epoch_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<crate::backend::submission_worker::SubmissionEpochWait>> {
        if self.gpu_progress(ctx) >= value {
            return Ok(None);
        }
        let device_handle = context::context_device(&self.state, ctx)?;
        let Some(ld) = self.state.devices.logical.get(&device_handle) else {
            return Ok(None);
        };
        let horizon = crate::backend::submission_worker::submission_horizon(&ld.timeline_next);
        if value == 0 || value > horizon {
            return Ok(None);
        }
        Ok(Some(
            crate::backend::submission_worker::SubmissionEpochWait::new(
                std::sync::Arc::clone(&ld.submission_worker),
                value,
                horizon,
            ),
        ))
    }

    fn take_timeline_blocking_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<Box<dyn crate::backend::TimelineBlockingWait>>> {
        if self.gpu_progress(ctx) >= value {
            return Ok(None);
        }
        let fence = self
            .state
            .contexts
            .fences
            .read_unpoisoned()
            .get(&ctx)
            .context("Invalid context handle")?
            .1
            .clone();
        let device_handle = context::context_device(&self.state, ctx)?;
        let device = self
            .state
            .devices
            .logical
            .get(&device_handle)
            .map(|ld| ld.device.clone());
        Ok(Some(Box::new(Dx12TimelineBlockingWait {
            fence,
            value,
            device,
        })))
    }

    fn finish_timeline_wait(
        &mut self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()> {
        let device_handle = self.context_device(ctx)?;
        if let Some(ld) = self.state.devices.logical.get(&device_handle) {
            ld.submission_worker.flush()?;
        }
        let fence = self
            .state
            .contexts
            .fences
            .read_unpoisoned()
            .get(&ctx)
            .context("Invalid context handle")?
            .1
            .clone();
        let completed = unsafe { fence.GetCompletedValue() };
        if completed == u64::MAX {
            if let Some(ld) = self.state.devices.logical.get(&device_handle) {
                diagnostic::first_touch_device_removed(
                    &ld.device,
                    &self.state.device_removed,
                    "dx12::finish_timeline_wait",
                    value,
                    completed,
                );
                let reason = unsafe { ld.device.GetDeviceRemovedReason() };
                anyhow::bail!("GPU device removed (TDR): {reason:?}");
            }
            anyhow::bail!("GPU device removed (TDR)");
        }
        if let Some(ld) = self.state.devices.logical.get(&device_handle) {
            compute::dump_info_queue(&ld.device, &format!("finish timeline wait {value}"));
        }
        let drain_to = value.min(completed);
        if let Some(ld) = self.state.devices.logical.get(&device_handle) {
            let context_arc = self.state.contexts.map.read_unpoisoned().get(&ctx).cloned();
            if let Some(sc_arc) = context_arc {
                let mut sc = sc_arc.lock_unpoisoned();
                context::drain_context_deletion_queue_up_to(ld, &mut sc, drain_to);
                context::drain_pending_gpu_profiles_up_to(ld, &mut sc, completed);
            }
            ld.process_deletion_queue_up_to(&self.state.contexts.fences);
            let descriptors_arc = std::sync::Arc::clone(&ld.descriptors);
            let fences = self.state.contexts.fences.read_unpoisoned();
            descriptors_arc
                .lock_unpoisoned()
                .drain_ready_slot_reclamations(&fences);
        }
        Ok(())
    }
}

impl crate::backend::GpuBackendPresentSplit for Dx12Backend {
    fn take_present_gpu_work(
        &mut self,
        frame: FrameToken,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<Box<dyn crate::backend::PresentGpuWork>> {
        surface::prepare_present_work(&mut self.state, frame, submit_tv)
    }

    fn finish_present(
        &mut self,
        finish: crate::backend::PresentFinishState,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<crate::timeline::TimelineValue> {
        surface::finish_present(&mut self.state, &finish, submit_tv)
    }
}
