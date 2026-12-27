use super::super::{
    Context, ContextHandle, FrameToken, GpuBackendMut, HandleMapExt, MutexExt, Result, RwLockExt,
    compute, pending_submit, present_split, types,
};
use super::instance::VulkanBackend;
use super::progress::VulkanTimelineBlockingWait;

impl crate::backend::GpuBackendTimelineWait for VulkanBackend {
    fn take_timeline_submission_epoch_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<crate::backend::submission_worker::SubmissionEpochWait>> {
        if self.gpu_progress(ctx) >= value {
            return Ok(None);
        }
        let device_handle = self.context_device(ctx)?;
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
        let device_handle = self.context_device(ctx)?;
        let sem = self
            .state
            .contexts
            .map
            .read_unpoisoned()
            .get(&ctx)
            .context("Invalid context handle")?
            .lock_unpoisoned()
            .timeline_semaphore;
        let device = self
            .state
            .devices
            .logical
            .require(&device_handle)?
            .device
            .clone();
        Ok(Some(Box::new(VulkanTimelineBlockingWait {
            device,
            semaphore: sem,
            value,
            device_lost: std::sync::Arc::clone(&self.state.device_lost),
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
        {
            let _reap = crate::tracy_zone!("vk.wait_until.reap_timeline_cmd_buffers");
            compute::reap_timeline_cmd_buffers_up_to(&self.state, ctx, value);
        }
        if let Some(ld) = self.state.devices.logical.get(&device_handle) {
            if let Some(sc_arc) = self.state.contexts.map.read_unpoisoned().get(&ctx) {
                pending_submit::vulkan_drain_context_deletion_up_to(
                    ld,
                    &self.state.contexts.map,
                    device_handle,
                    sc_arc,
                    value,
                );
                pending_submit::vulkan_drain_pending_gpu_profiles_up_to(
                    ld,
                    &mut sc_arc.lock_unpoisoned(),
                    value,
                );
            }
            {
                let _destroy = crate::tracy_zone!("vk.wait_until.deletion_queue.destroy");
                let completed_values = types::snapshot_context_completed_values(
                    &ld.device,
                    &self.state.contexts.map,
                    device_handle,
                );
                let device_batch = ld.drain_deletion_queue_ready(&completed_values);
                let descriptors_arc = std::sync::Arc::clone(&ld.descriptors);
                let mut registry = descriptors_arc.lock_unpoisoned();
                for r in device_batch {
                    types::destroy_pending_deletion(ld, &mut registry, r);
                }
                registry.drain_ready_slot_reclamations(&completed_values);
            }
        }
        self.with_validation_errors(Ok(()))
    }
}

impl crate::backend::GpuBackendPresentSplit for VulkanBackend {
    fn take_present_gpu_work(
        &mut self,
        frame: FrameToken,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<Box<dyn crate::backend::PresentGpuWork>> {
        present_split::prepare_present_work(&self.state, frame, submit_tv)
    }

    fn finish_present(
        &mut self,
        finish: crate::backend::PresentFinishState,
        _submit_tv: crate::timeline::TimelineValue,
    ) -> Result<crate::timeline::TimelineValue> {
        present_split::finish_present(&mut self.state, &finish)
    }
}
