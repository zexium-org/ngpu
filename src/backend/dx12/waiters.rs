use super::{compute, types, utils};
use crate::backend::ContextHandle;
use crate::sync::{MutexExt, RwLockExt};
use anyhow::Result;

pub(super) struct Dx12TimelineBlockingWait {
    pub(super) fence: windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    pub(super) value: crate::timeline::TimelineValue,
    pub(super) device: Option<windows::Win32::Graphics::Direct3D12::ID3D12Device10>,
}

impl crate::backend::TimelineBlockingWait for Dx12TimelineBlockingWait {
    fn block(self: Box<Self>) -> Result<()> {
        let result = utils::wait_for_fence(&self.fence, self.value);
        if let Some(device) = &self.device {
            compute::dump_info_queue(device, &format!("timeline wait {}", self.value));
        }
        result
    }
}

pub(super) struct Dx12ContextReclamationScope {
    pub(super) sc: types::SharedSubmissionContext,
}

impl crate::backend::ContextReclamationScope for Dx12ContextReclamationScope {
    fn set_epoch(&self, epoch: Option<crate::timeline::TimelineValue>) {
        if let Ok(mut sc) = self.sc.lock() {
            sc.reclamation_context = epoch.map(|epoch| (std::thread::current().id(), epoch));
        }
    }
}

pub(super) struct Dx12ContextDeferredDeletionFlush {
    pub(super) ctx: ContextHandle,
    pub(super) sc: types::SharedSubmissionContext,
    pub(super) ld: types::SharedLogicalDevice,
    pub(super) context_fences: std::sync::Arc<
        std::sync::RwLock<std::collections::HashMap<ContextHandle, types::ContextFenceEntry>>,
    >,
}

pub(super) struct Dx12ContextGpuProgress {
    pub(super) ctx: ContextHandle,
    pub(super) context_fences: std::sync::Arc<
        std::sync::RwLock<std::collections::HashMap<ContextHandle, types::ContextFenceEntry>>,
    >,
}

impl crate::backend::ContextGpuProgress for Dx12ContextGpuProgress {
    fn gpu_progress(&self) -> crate::timeline::TimelineValue {
        self.context_fences
            .read_unpoisoned()
            .get(&self.ctx)
            .map_or(0, |(_, fence, _)| unsafe { fence.GetCompletedValue() })
    }
}

impl crate::backend::ContextDeferredDeletionFlush for Dx12ContextDeferredDeletionFlush {
    fn flush(&self) {
        let completed = self
            .context_fences
            .read_unpoisoned()
            .get(&self.ctx)
            .map_or(0, |(_, fence, _)| unsafe { fence.GetCompletedValue() });
        let ctx_batch: Vec<_> = self
            .sc
            .lock_unpoisoned()
            .deletion_queue
            .drain_up_to_completed(completed);
        let descriptors_arc = std::sync::Arc::clone(&self.ld.descriptors);
        if !ctx_batch.is_empty() {
            let mut registry = descriptors_arc.lock_unpoisoned();
            for r in ctx_batch {
                types::destroy_pending_deletion(&self.ld, &mut registry, r, Vec::new());
            }
        }
        self.ld.process_deletion_queue_up_to(&self.context_fences);
        let fences = self.context_fences.read_unpoisoned();
        descriptors_arc
            .lock_unpoisoned()
            .drain_ready_slot_reclamations(&fences);
    }
}
