use super::super::{ContextHandle, DeviceHandle, MutexExt, Result, submit_session, sys, types};
use super::instance::VulkanBackend;

pub(super) struct VulkanTimelineBlockingWait {
    pub(super) ld: types::SharedLogicalDevice,
    pub(super) semaphore: sys::Semaphore,
    pub(super) value: crate::timeline::TimelineValue,
}

impl crate::backend::TimelineBlockingWait for VulkanTimelineBlockingWait {
    fn block(self: Box<Self>) -> Result<()> {
        let _wait = crate::tracy_zone!("vk.wait_until.wait_semaphores");
        self.ld
            .wait_timeline_sliced(self.semaphore, self.value)
            .map_err(|e| {
                if self.ld.is_device_lost() {
                    anyhow::Error::new(crate::error::BackendFailure::DeviceLost).context(e)
                } else {
                    e
                }
            })
    }
}

pub(super) struct VulkanContextGpuProgress {
    pub(super) sc: types::SharedSubmissionContext,
    pub(super) ld: types::SharedLogicalDevice,
}

impl crate::backend::ContextGpuProgress for VulkanContextGpuProgress {
    fn gpu_progress(&self) -> crate::timeline::TimelineValue {
        let sc = self.sc.lock_unpoisoned();
        unsafe {
            self.ld
                .device
                .get_semaphore_counter_value(sc.timeline_semaphore)
        }
        .unwrap_or(0)
    }
}

pub(super) struct VulkanContextDeferredDeletionFlush {
    pub(super) ctx: ContextHandle,
    pub(super) sc: types::SharedSubmissionContext,
    pub(super) ld: types::SharedLogicalDevice,
    pub(super) contexts: types::SharedContextMap,
    pub(super) device_handle: DeviceHandle,
}

impl crate::backend::ContextDeferredDeletionFlush for VulkanContextDeferredDeletionFlush {
    fn flush(&self) {
        let completed_values = types::snapshot_context_completed_values(
            &self.ld.device,
            &self.contexts,
            self.device_handle,
        );
        let completed = completed_values.get(&self.ctx).copied().unwrap_or(0);
        let ctx_batch: Vec<_> = self
            .sc
            .lock_unpoisoned()
            .deletion_queue
            .drain_up_to(completed);
        let descriptors_arc = std::sync::Arc::clone(&self.ld.descriptors);
        {
            let mut registry = descriptors_arc.lock_unpoisoned();
            for r in ctx_batch {
                types::destroy_pending_deletion(&self.ld, &mut registry, r);
            }
            registry.drain_ready_slot_reclamations(&completed_values);
        }
        self.ld.process_deletion_queue_up_to(&completed_values);
    }
}

impl crate::backend::GpuBackendSubmitSession for VulkanBackend {
    fn clone_context_submit_session(
        &self,
        ctx: ContextHandle,
        _backend: std::sync::Arc<std::sync::Mutex<Box<dyn crate::backend::GpuBackendMut>>>,
    ) -> anyhow::Result<std::sync::Arc<dyn crate::backend::ContextSubmitSession>> {
        let session = submit_session::VulkanSubmitSession::clone_from_state(&self.state, ctx)?;
        Ok(session)
    }
}
