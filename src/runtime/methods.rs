use super::adapter::Adapter;
#[cfg(any(test, feature = "mock"))]
use super::adapter::AdapterInner;
use super::capabilities::RuntimeCapabilities;
use super::device::Runtime;
#[cfg(any(test, feature = "mock"))]
use super::device::{DeviceInner, next_bindless_device_id};
#[cfg(any(test, feature = "mock"))]
use super::instance::AdapterInfo;
use super::instance::{BufferHeapStats, TextureHeapStats, VideoMemoryInfo};
#[cfg(any(test, feature = "mock"))]
use super::partition::resolve_compute_partition_split;
#[cfg(any(test, feature = "mock"))]
use super::registry::ShaderLibraryRegistry;
use super::submit_lock::{ResourceSubmitLock, SubmitLockEntry, SubmitResourceGuards};
use crate::backend::BarrierResource;
use crate::barrier::UsageTracker;
use crate::error::{NgpuError, Result};
use crate::shader_library::ShaderLibrary;
use crate::slang::{ShaderTarget, SlangCompiler, StructLayout};
use crate::sync::MutexExt;
use crate::types::{BackendType, DeviceType, ResourceCategory};
use crate::validation_env::Validation;
use anyhow::Context;
#[cfg(any(test, feature = "mock"))]
use std::collections::HashMap;
use std::path::PathBuf;
#[cfg(any(test, feature = "mock"))]
use std::sync::OnceLock;
use std::sync::{Arc, Mutex, Weak};

impl Runtime {
    #[must_use]
    pub fn adapter(&self) -> &Adapter {
        &self.inner.adapter
    }

    #[must_use]
    pub fn adapter_id(&self) -> u32 {
        self.inner.adapter.id()
    }

    #[must_use]
    pub fn device_type(&self) -> DeviceType {
        self.inner.adapter.device_type()
    }

    #[must_use]
    pub fn backend_type(&self) -> BackendType {
        self.inner.backend.backend_type()
    }

    /// Validation checks this backend runs.
    #[must_use]
    pub fn validation(&self) -> Validation {
        self.inner.validation
    }

    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.inner.backend.is_device_valid(self.inner.handle)
    }

    /// Create the submission context owned by an [`api::Queue`](crate::api::Queue).
    pub(crate) fn create_context(&self) -> Result<crate::context::Context> {
        crate::context::Context::new(self.clone())
    }

    /// Register a context's usage tracker for destroy-time forgetting.
    pub(crate) fn register_usage_tracker(
        &self,
        tracker: &Arc<Mutex<UsageTracker<BarrierResource>>>,
    ) {
        let mut trackers = self.inner.usage_trackers.lock_unpoisoned();
        trackers.retain(|weak| weak.strong_count() > 0);
        trackers.push(Arc::downgrade(tracker));
    }

    pub(crate) fn bindless_device_id(&self) -> u64 {
        self.inner.bindless_device_id
    }

    /// Register the lease behind a bindless id for later resolution.
    pub(crate) fn register_bindless_lease(
        &self,
        token: u64,
        lease: &Arc<dyn std::any::Any + Send + Sync>,
    ) {
        let mut leases = self.inner.bindless_leases.lock_unpoisoned();
        leases.retain(|_, weak| weak.strong_count() > 0);
        leases.insert(token, Arc::downgrade(lease));
    }

    /// Resolve a lease token; `None` means expired.
    pub(crate) fn bindless_lease(
        &self,
        token: u64,
    ) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        let mut leases = self.inner.bindless_leases.lock_unpoisoned();
        let lease = leases.get(&token).and_then(Weak::upgrade);
        if lease.is_none() {
            leases.remove(&token);
        }
        lease
    }

    /// Record the resource behind a bindless slot for declare-miss
    /// validation. Callers gate on `Validation::DECLARE`. Slot reuse
    /// overwrites: a stale non-leased id already references the new resource
    /// in the shader, so resolving to it is the accurate answer.
    pub(crate) fn register_bindless_resource(
        &self,
        category: ResourceCategory,
        index: u32,
        resource: BarrierResource,
    ) {
        self.inner
            .bindless_resources
            .lock_unpoisoned()
            .insert((category, index), resource);
    }

    /// Resources behind `slots`, skipping unregistered ones (samplers and
    /// acceleration structures, which `declare_uses` cannot name).
    pub(crate) fn bindless_resources(
        &self,
        slots: &[(ResourceCategory, u32)],
    ) -> Vec<BarrierResource> {
        let registry = self.inner.bindless_resources.lock_unpoisoned();
        slots
            .iter()
            .filter_map(|slot| registry.get(slot).copied())
            .collect()
    }

    /// Forget in every context tracker, at destroy-request time before backend destroy:
    /// reuse cannot race ahead of the forget, and recorded uses hold keepalives through
    /// derivation.
    ///
    /// Lock order: registry, then each tracker; submission takes only its own tracker.
    pub(crate) fn forget_barrier_resource(&self, resource: BarrierResource) {
        // Single-context fast path (the common epoch): no retain scan,
        // no collection allocation.
        let single = {
            let mut trackers = self.inner.usage_trackers.lock_unpoisoned();
            match trackers.len() {
                0 => return,
                1 => {
                    let upgraded = trackers.first().and_then(Weak::upgrade);
                    if upgraded.is_none() {
                        trackers.clear();
                    }
                    upgraded
                }
                _ => None,
            }
        };
        if let Some(tracker) = single {
            tracker.lock_unpoisoned().forget(&resource);
            return;
        }
        let trackers: Vec<_> = {
            let mut trackers = self.inner.usage_trackers.lock_unpoisoned();
            if trackers.len() > 1 {
                trackers.retain(|weak| weak.strong_count() > 0);
            }
            // Raced with context drops down to the single epoch: the
            // collect below yields at most that one tracker.
            trackers.iter().filter_map(Weak::upgrade).collect()
        };
        for tracker in trackers {
            tracker.lock_unpoisoned().forget(&resource);
        }
    }

    /// Lock resources in global (kind, handle) order across derivation and backend
    /// submit, so both orders match for shared resources; disjoint submissions never
    /// wait. `resources` must already be sorted by
    /// [`BarrierResource::sort_key`] and deduped (the submit path's
    /// `submit_resources` guarantees both); re-sorting here was a second
    /// O(U log U) per submit.
    ///
    /// Lock order: registry, resource locks, tracker, backend.
    pub(crate) fn lock_submit_resources(
        &self,
        resources: &[BarrierResource],
    ) -> SubmitResourceGuards {
        debug_assert!(
            resources
                .windows(2)
                .all(|pair| matches!(pair, [a, b] if a.sort_key() < b.sort_key())),
            "submit resources must be sorted and deduped"
        );
        let held: Vec<(BarrierResource, Arc<ResourceSubmitLock>)> = {
            let mut registry = self.inner.submit_locks.lock_unpoisoned();
            resources
                .iter()
                .copied()
                .map(|resource| {
                    let entry = registry.entry(resource).or_insert_with(|| SubmitLockEntry {
                        lock: Arc::new(ResourceSubmitLock::new()),
                        refs: 0,
                    });
                    entry.refs += 1;
                    (resource, Arc::clone(&entry.lock))
                })
                .collect()
        };
        for (_, lock) in &held {
            lock.lock();
        }
        SubmitResourceGuards {
            inner: Arc::clone(&self.inner),
            held,
        }
    }

    pub(crate) fn context_gpu_progress(
        &self,
        ctx: crate::backend::ContextHandle,
    ) -> crate::timeline::TimelineValue {
        self.inner.backend.gpu_progress(ctx)
    }

    /// Device permanently lost; later submit/wait fails, recreate it.
    #[must_use]
    pub fn is_device_lost(&self) -> bool {
        self.inner.backend.is_device_lost(self.inner.handle)
    }

    /// OS/driver video-memory usage for this device, when the backend can query it.
    #[must_use]
    pub fn video_memory_info(&self) -> Option<VideoMemoryInfo> {
        self.inner.backend.query_video_memory(self.inner.handle)
    }

    /// Free bindless slots in `category`; `u32::MAX` if uncapped.
    #[must_use]
    pub fn available_bindless_slots(&self, category: ResourceCategory) -> u32 {
        let backend = &self.inner.backend;
        backend.available_bindless_slots(self.inner.handle, category)
    }

    /// Bindless slot cap per category; `u32::MAX` if uncapped.
    #[must_use]
    pub fn max_bindless_slots_per_category(&self, category: ResourceCategory) -> u32 {
        let backend = &self.inner.backend;
        backend.max_bindless_slots_per_category(self.inner.handle, category)
    }

    /// Max submission contexts (`u32::MAX` on DX12/Metal).
    #[must_use]
    pub fn max_submission_contexts(&self) -> u32 {
        let backend = &self.inner.backend;
        backend.max_submission_contexts(self.inner.handle)
    }

    /// Metal buffer-heap stats; `None` elsewhere.
    #[doc(hidden)]
    #[must_use]
    pub fn buffer_heap_stats(&self) -> Option<BufferHeapStats> {
        let backend = &self.inner.backend;
        backend.buffer_heap_stats(self.inner.handle)
    }

    /// Metal texture-heap stats; `None` elsewhere.
    #[doc(hidden)]
    #[must_use]
    pub fn texture_heap_stats(&self) -> Option<TextureHeapStats> {
        let backend = &self.inner.backend;
        backend.texture_heap_stats(self.inner.handle)
    }

    #[doc(hidden)]
    #[must_use]
    pub fn device_deferred_deletion_pending_count(&self) -> usize {
        let backend = &self.inner.backend;
        backend.device_deferred_deletion_pending_count(self.inner.handle)
    }

    /// Capabilities and format preferences.
    #[must_use]
    pub fn capabilities(&self) -> RuntimeCapabilities {
        let mut caps = self.inner.adapter.capabilities();
        caps.compute_partition_split = self.inner.compute_partition_split;
        caps.storage_binding_range = self.inner.storage_binding_range;
        caps
    }

    /// Effective per-binding storage range. Larger buffers bind through
    /// windows starting half a range apart, covering any half-range span.
    #[must_use]
    pub fn storage_binding_range(&self) -> u64 {
        self.inner.storage_binding_range
    }

    /// Register a shader library for `import <name>;`.
    ///
    /// # Errors
    /// A library with the same name is already registered.
    pub fn register_library(&self, library: ShaderLibrary) -> Result<()> {
        tracing::debug!(library_name = %library.name(), "Registering shader library");
        self.inner
            .library_registry
            .lock_unpoisoned()
            .register(library)
    }

    /// Unregister a library; returns whether it existed. Unregistering
    /// built-in `ngpu` is allowed but not recommended.
    #[must_use]
    pub fn unregister_library(&self, name: &str) -> bool {
        self.inner
            .library_registry
            .lock_unpoisoned()
            .unregister(name)
    }

    /// Whether a library is registered.
    #[must_use]
    pub fn has_library(&self, name: &str) -> bool {
        self.inner.library_registry.lock_unpoisoned().has(name)
    }

    /// Registered library names.
    #[must_use]
    pub fn list_libraries(&self) -> Vec<String> {
        self.inner
            .library_registry
            .lock_unpoisoned()
            .list()
            .iter()
            .map(std::string::ToString::to_string)
            .collect()
    }

    /// Rebalance buffer heaps after transient buffers are freed (Metal: right-sized
    /// primary heap, overflow dropped).
    ///
    /// Backend waits for GPU work; callers must have dropped heap buffer references
    /// first.
    pub fn reset_buffer_heaps(&self) {
        self.inner.backend.reset_buffer_heaps(self.inner.handle);
    }

    /// Heap can fit `min_capacity` in one allocation without overflow.
    pub fn ensure_buffer_heap_capacity(&self, min_capacity: u64) {
        self.inner
            .backend
            .ensure_buffer_heap_capacity(self.inner.handle, min_capacity);
    }

    /// Drop empty overflow heaps after frame cleanup.
    pub fn compact_overflow_heaps(&self) {
        self.inner.backend.compact_overflow_heaps(self.inner.handle);
    }

    /// Drop compiler session state to reduce RSS; later compiles recreate it.
    pub fn release_idle_shader_compiler(&self) {
        self.inner.backend.release_idle_shader_compiler();
    }

    /// Upload row-pitch/staging layout (DX12 pads rows to 256 bytes).
    ///
    /// # Errors
    /// Operation fails.
    pub fn texture_copy_footprint(
        &self,
        width: u32,
        height: u32,
        format: crate::types::TextureFormat,
    ) -> Result<crate::texture::TextureCopyFootprint> {
        let backend = &self.inner.backend;
        backend
            .query_texture_copy_footprint(self.inner.handle, width, height, format)
            .map_err(NgpuError::from_backend)
    }

    pub(crate) fn get_shader_search_paths(&self) -> Result<Vec<PathBuf>> {
        self.inner
            .library_registry
            .lock_unpoisoned()
            .get_search_paths()
    }

    /// Reflect a Slang struct layout using the backend target; source must
    /// declare `vs_main`.
    ///
    /// # Errors
    /// Operation fails.
    pub fn reflect_struct(&self, shader_source: &str, type_name: &str) -> Result<StructLayout> {
        let paths = self.get_shader_search_paths()?;
        let path_strings: Vec<String> = paths
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let path_refs: Vec<&str> = path_strings
            .iter()
            .map(std::string::String::as_str)
            .collect();
        let value = self.inner.backend.backend_type();
        let target = match value {
            BackendType::Vulkan => ShaderTarget::Spirv,
            BackendType::Dx12 => ShaderTarget::Dxil,
            BackendType::Metal => ShaderTarget::Metal,
        };
        let compiler = SlangCompiler::new()
            .context("Failed to create Slang compiler for reflect_struct")
            .map_err(crate::error::NgpuError::from_backend)?;
        compiler.reflect_struct_layout(shader_source, target, &path_refs, type_name)
    }

    /// Create a device from a backend for testing purposes.
    #[cfg(any(test, feature = "mock"))]
    pub(crate) fn from_backend(
        backend: Box<dyn crate::backend::GpuBackendMut>,
    ) -> anyhow::Result<Self> {
        let backend = crate::backend::SerialBackend::shared(backend);
        let adapter_info = {
            let b = &backend;
            b.enumerate_adapters()
                .into_iter()
                .next()
                .unwrap_or_else(|| AdapterInfo {
                    id: 0,
                    name: "Test GPU".to_string(),
                    vendor: "Ngpu Test".to_string(),
                    backend: BackendType::Vulkan,
                    device_type: DeviceType::Other,
                })
        };
        let caps = backend.adapter_capabilities(adapter_info.id);
        let compute_partition_split =
            resolve_compute_partition_split(caps.compute_partition_split, None);
        let storage_binding_range = caps.storage_binding_range;
        let adapter = Adapter {
            inner: Arc::new(AdapterInner {
                backend: Arc::clone(&backend),
                info: adapter_info,
                caps,
            }),
        };
        let (handle, validation) = {
            let b = &backend;
            (b.create_device(adapter.id())?, b.validation())
        };

        let mut registry = ShaderLibraryRegistry::new();
        registry.register(ShaderLibrary::ngpu_std())?;

        Ok(Self {
            inner: Arc::new(DeviceInner {
                backend,
                handle,
                adapter,
                library_registry: Arc::new(Mutex::new(registry)),
                slang: Arc::new(OnceLock::new()),
                validation,
                compute_partition_split,
                storage_binding_range,
                submit_locks: Mutex::new(HashMap::new()),
                usage_trackers: Mutex::new(Vec::new()),
                bindless_device_id: next_bindless_device_id(),
                bindless_leases: Mutex::new(HashMap::new()),
                bindless_resources: Mutex::new(HashMap::new()),
            }),
        })
    }

    /// Closure runs under the backend lock; resource drops inside defer
    /// destroy until it returns.
    ///
    /// # Errors
    /// Backend is not `MockBackend`.
    #[cfg(test)]
    pub(crate) fn with_mock_backend<R>(
        &self,
        f: impl FnOnce(&mut crate::backend::mock::MockBackend) -> R,
    ) -> Result<R> {
        let mut f = Some(f);
        let mut result = None;
        self.inner.backend.with_any_mut(&mut |any| {
            if let (Some(mock), Some(f)) = (
                any.downcast_mut::<crate::backend::mock::MockBackend>(),
                f.take(),
            ) {
                result = Some(f(mock));
            }
        });
        result.ok_or_else(|| {
            NgpuError::Validation(
                "Runtime::with_mock_backend: backend is not MockBackend".to_owned(),
            )
        })
    }
}
