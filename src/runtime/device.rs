use super::adapter::Adapter;
use super::partition::ComputePartitionSplit;
use super::registry::ShaderLibraryRegistry;
use super::submit_lock::SubmitLockEntry;
use crate::backend::{BarrierResource, ContextHandle, SharedBackend};
use crate::barrier::UsageTracker;
use crate::handles::DeviceHandle;
use crate::slang::SlangCompiler;
use crate::types::ResourceCategory;
use crate::validation_env::Validation;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Logical-device runtime shared by a branded `Device` and its resources.
pub struct Runtime {
    pub(crate) inner: Arc<DeviceInner>,
}

pub struct DeviceInner {
    pub(crate) backend: SharedBackend,
    pub(crate) handle: DeviceHandle,
    pub(super) adapter: Adapter,
    pub(super) library_registry: Arc<Mutex<ShaderLibraryRegistry>>,
    /// Frontend Slang session for compile-outside-mutex. Shared across device aliases.
    pub(crate) slang: Arc<OnceLock<Arc<SlangCompiler>>>,
    /// The backend's [`Validation`], read once so hot paths need not lock the backend.
    pub(crate) validation: Validation,
    /// Partition policy for this runtime. See [`resolve_compute_partition_split`].
    pub(super) compute_partition_split: ComputePartitionSplit,
    /// Bytes one storage binding addresses on this runtime. See [`Runtime::storage_binding_range`].
    pub(super) storage_binding_range: u64,
    /// Per-resource submit locks; see [`Runtime::lock_submit_resources`].
    pub(super) submit_locks: Mutex<HashMap<BarrierResource, SubmitLockEntry>>,
    /// Weak refs to context trackers; destruction forgets in all of them.
    /// Dead contexts pruned lazily.
    pub(super) usage_trackers: Mutex<Vec<Weak<Mutex<UsageTracker<BarrierResource>>>>>,
    /// Slot -> resource for declare-miss validation (`Validation::DECLARE`).
    /// Populated at `bindless_id` issue only when that check is on, so normal
    /// mode never locks or allocates here; empty otherwise.
    pub(super) bindless_resources: Mutex<HashMap<(ResourceCategory, u32), BarrierResource>>,
    /// Backend context handle -> frontend context id, for converting
    /// slot-exhaustion blockers into `SubmissionIndex` retry hints.
    /// Registered at `Context::new`, removed on context drop.
    pub(super) frontend_contexts: Mutex<HashMap<ContextHandle, u64>>,
}

impl Clone for Runtime {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        tracing::debug!(
            %self.handle,
            adapter_id = self.adapter.id(),
            device_type = ?self.adapter.device_type(),
            "Dropping GPU device handle"
        );
        if !self.backend.is_device_lost(self.handle) {
            let _ = self.backend.device_wait_idle(self.handle);
        }
        if let Some(slang) = self.slang.get() {
            slang.flush_disk_cache();
        }
        self.backend.destroy_device(self.handle);
    }
}
