//! GPU runtime, the device-scoped root.
//!
//! Recording does not lock the backend; creation/submission call
//! [`crate::backend::GpuBackend`] (`&self`), each backend owning its synchronization.

use crate::backend::{self, BarrierResource, SharedBackend};
use crate::barrier::UsageTracker;
use crate::error::NgpuError;
use crate::error::Result;
use crate::handles::DeviceHandle;
use crate::shader_library::ShaderLibrary;
use crate::slang::{ShaderTarget, SlangCompiler, StructLayout};
use crate::sync::MutexExt;
use crate::types::{BackendType, BufferResizeCost, DeviceType, ResourceCategory, TextureFormat};
use crate::validation_env::Validation;
use anyhow::Context;
use bitflags::bitflags;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

static REGISTRY_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Device identity stamped into bindless ids; starts at 1, 0 is never issued.
static NEXT_BINDLESS_DEVICE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub struct AdapterInfo {
    pub id: u32,
    pub name: String,
    pub vendor: String,
    pub backend: BackendType,
    pub device_type: DeviceType,
}

/// OS/driver GPU memory usage when available (DX12 `QueryVideoMemoryInfo`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VideoMemoryInfo {
    /// Bytes currently used in the local (device) memory segment.
    pub local_current_bytes: u64,
    /// OS-reported budget for the local segment.
    pub local_budget_bytes: u64,
    /// Bytes currently used in the non-local (system / shared) segment, if queried.
    pub non_local_current_bytes: u64,
    /// OS-reported budget for the non-local segment.
    pub non_local_budget_bytes: u64,
}

/// Snapshot of a Metal buffer heap allocator's state.
#[derive(Debug, Clone, Copy, Default)]
pub struct BufferHeapStats {
    /// Buffers ever allocated; never decreases on free.
    pub buffer_count: u32,
    /// Live overflow heaps (0 steady-state).
    pub overflow_count: usize,
    /// Peak heap bytes since reset.
    pub high_water_bytes: u64,
    pub primary_heap_bytes: u64,
}

/// Snapshot of a Metal texture heap allocator's state.
#[derive(Debug, Clone, Copy, Default)]
pub struct TextureHeapStats {
    /// Number of live textures currently allocated from the heap hierarchy.
    pub texture_count: u32,
    /// Live overflow heaps (0 steady-state).
    pub overflow_count: usize,
}

pub struct Instance {
    backend: SharedBackend,
}

impl Instance {
    /// Create a new Ngpu instance, validating as [`Validation::from_env`] requests.
    ///
    /// # Errors
    /// Operation fails.
    pub fn new() -> Result<Self> {
        Self::with_validation(Validation::from_env())
    }

    /// Create with `validation`; some switches are process-wide (Metal reads
    /// `MTL_SHADER_VALIDATION` before its first device).
    ///
    /// # Errors
    /// Operation fails.
    pub fn with_validation(validation: Validation) -> Result<Self> {
        let backend = backend::create_shared_backend(validation)
            .map_err(crate::error::NgpuError::from_backend)?;
        let backend_type = backend.backend_type();
        tracing::info!(?backend_type, ?validation, "Ngpu instance created");
        Ok(Self { backend })
    }

    fn adapter_from_info(&self, info: AdapterInfo) -> Adapter {
        let caps = self.backend.adapter_capabilities(info.id);
        Adapter {
            inner: Arc::new(AdapterInner {
                backend: Arc::clone(&self.backend),
                info,
                caps,
            }),
        }
    }

    pub fn enumerate_adapters(&self) -> Vec<Adapter> {
        let infos = self.backend.enumerate_adapters();
        let adapters: Vec<Adapter> = infos
            .into_iter()
            .map(|info| self.adapter_from_info(info))
            .collect();
        tracing::debug!(count = adapters.len(), "Enumerated GPU adapters");
        for adapter in &adapters {
            tracing::debug!(
                id = adapter.inner.info.id,
                name = %adapter.inner.info.name,
                vendor = %adapter.inner.info.vendor,
                device_type = ?adapter.inner.info.device_type,
                "  adapter"
            );
        }
        adapters
    }

    /// Request an adapter matching the given options (wgpu-style).
    ///
    /// # Errors
    /// Operation fails.
    pub fn request_adapter(&self, opts: &RequestAdapterOptions) -> Result<Adapter> {
        #[cfg(all(feature = "dx12", target_os = "windows"))]
        {
            if self.backend_type() == BackendType::Dx12 && opts.force_fallback_adapter {
                tracing::info!("Using WARP fallback adapter");
                return self.adapter_for_id(crate::backend::dx12::WARP_ADAPTER_ID);
            }
        }

        tracing::info!(?opts.power_preference, "Requesting GPU adapter");
        let adapters = self.enumerate_adapters();
        if adapters.is_empty() {
            return Err(crate::error::NgpuError::Validation(
                "No GPU adapters available".to_string(),
            ));
        }

        let adapter = match opts.power_preference {
            PowerPreference::HighPerformance => adapters
                .iter()
                .find(|a| a.device_type() == DeviceType::DiscreteGpu)
                .or_else(|| {
                    adapters
                        .iter()
                        .find(|a| a.device_type() == DeviceType::IntegratedGpu)
                })
                .or_else(|| {
                    adapters
                        .iter()
                        .find(|a| a.device_type() == DeviceType::Other)
                })
                .or_else(|| adapters.first()),
            PowerPreference::LowPower => adapters
                .iter()
                .find(|a| a.device_type() == DeviceType::IntegratedGpu)
                .or_else(|| adapters.iter().find(|a| a.device_type() == DeviceType::Cpu))
                .or_else(|| adapters.first()),
            PowerPreference::None => adapters.first(),
        }
        .context("No GPU adapters available")
        .map_err(crate::error::NgpuError::from_backend)?;

        tracing::info!(
            adapter_id = adapter.inner.info.id,
            adapter_name = %adapter.inner.info.name,
            adapter_type = ?adapter.inner.info.device_type,
            "Selected GPU adapter"
        );

        Ok(adapter.clone())
    }

    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn adapter_for_id(&self, adapter_id: u32) -> Result<Adapter> {
        let info = self
            .backend
            .enumerate_adapters()
            .into_iter()
            .find(|a| a.id == adapter_id)
            .with_context(|| format!("Invalid adapter ID: {adapter_id}"))
            .map_err(crate::error::NgpuError::from_backend)?;
        Ok(self.adapter_from_info(info))
    }

    #[must_use]
    pub fn backend_type(&self) -> BackendType {
        self.backend.backend_type()
    }
}

#[derive(Debug, Clone)]
pub struct RequestAdapterOptions {
    /// Prefer a high-performance or low-power adapter when multiple are available.
    pub power_preference: PowerPreference,
    /// DX12: select the WARP software adapter.
    pub force_fallback_adapter: bool,
}

impl Default for RequestAdapterOptions {
    fn default() -> Self {
        #[cfg(all(feature = "dx12", target_os = "windows"))]
        let force_fallback_adapter = crate::backend::dx12::env_force_warp();
        #[cfg(not(all(feature = "dx12", target_os = "windows")))]
        let force_fallback_adapter = false;
        Self {
            power_preference: PowerPreference::HighPerformance,
            force_fallback_adapter,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerPreference {
    /// First enumerated adapter.
    None,
    /// Prefer integrated / low-power GPUs.
    LowPower,
    /// Prefer discrete, then integrated/other.
    HighPerformance,
}

#[derive(Debug, Clone, Default)]
pub struct RuntimeDescriptor {
    pub label: Option<String>,

    /// Pure-compute partition subdivision. `None` is the backend default;
    /// `NGPU_PARTITION_SPLIT` overrides when it parses.
    pub compute_partition_split: Option<ComputePartitionSplit>,

    /// Per-binding storage range cap (at least 4096); larger buffers bind
    /// through windows of it.
    pub storage_binding_range: Option<u64>,
}

const MIN_STORAGE_BINDING_RANGE: u64 = 4096;

pub struct AdapterInner {
    backend: SharedBackend,
    info: AdapterInfo,
    caps: RuntimeCapabilities,
}

/// Physical adapter with immutable capabilities.
#[derive(Clone)]
pub struct Adapter {
    pub(crate) inner: Arc<AdapterInner>,
}

impl std::fmt::Debug for Adapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Adapter")
            .field("info", &self.inner.info)
            .finish_non_exhaustive()
    }
}

impl Adapter {
    #[must_use]
    pub fn get_info(&self) -> AdapterInfo {
        self.inner.info.clone()
    }

    #[must_use]
    pub fn capabilities(&self) -> RuntimeCapabilities {
        self.inner.caps.clone()
    }

    /// Create a logical [`Runtime`] on this adapter.
    ///
    /// # Errors
    /// Operation fails.
    pub fn request_runtime(&self, desc: &RuntimeDescriptor) -> Result<Runtime> {
        let compute_partition_split = resolve_compute_partition_split(
            self.inner.caps.compute_partition_split,
            desc.compute_partition_split,
        );
        let storage_binding_range = match desc.storage_binding_range {
            Some(bytes) if bytes < MIN_STORAGE_BINDING_RANGE => {
                return Err(crate::error::NgpuError::Validation(format!(
                    "storage_binding_range {bytes} is below {MIN_STORAGE_BINDING_RANGE} bytes"
                )));
            }
            Some(bytes) => bytes.min(self.inner.caps.storage_binding_range),
            None => self.inner.caps.storage_binding_range,
        };
        tracing::debug!(
            adapter_id = self.inner.info.id,
            "Creating device for adapter"
        );
        let backend = &self.inner.backend;
        let handle = backend
            .create_device(self.inner.info.id)
            .map_err(crate::error::NgpuError::from_backend)?;
        if storage_binding_range < self.inner.caps.storage_binding_range {
            backend.limit_storage_binding_range(handle, storage_binding_range);
        }
        let validation = backend.validation();

        #[cfg(all(feature = "dx12", target_os = "windows"))]
        {
            if self.inner.info.id == crate::backend::dx12::WARP_ADAPTER_ID
                && backend.backend_type() == BackendType::Dx12
            {
                crate::backend::dx12::log_warp_module_path_once();
            }
        }

        let mut registry = ShaderLibraryRegistry::new();
        registry.register(ShaderLibrary::ngpu_std())?;

        tracing::info!(
            adapter_id = self.inner.info.id,
            device_type = ?self.inner.info.device_type,
            ?compute_partition_split,
            "GPU device created"
        );

        Ok(Runtime {
            inner: Arc::new(DeviceInner {
                backend: Arc::clone(&self.inner.backend),
                handle,
                adapter: self.clone(),
                library_registry: Arc::new(Mutex::new(registry)),
                slang: Arc::new(OnceLock::new()),
                validation,
                compute_partition_split,
                storage_binding_range,
                submit_locks: Mutex::new(HashMap::new()),
                usage_trackers: Mutex::new(Vec::new()),
                bindless_device_id: NEXT_BINDLESS_DEVICE_ID.fetch_add(1, Ordering::Relaxed),
                bindless_leases: Mutex::new(HashMap::new()),
                bindless_resources: Mutex::new(HashMap::new()),
            }),
        })
    }

    #[must_use]
    pub fn id(&self) -> u32 {
        self.inner.info.id
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.inner.info.name
    }

    #[must_use]
    pub fn device_type(&self) -> DeviceType {
        self.inner.info.device_type
    }

    #[must_use]
    pub fn vendor(&self) -> &str {
        &self.inner.info.vendor
    }
}

/// Pure-compute partition subdivision; other boundaries always split.
/// Deterministic in schedule shape alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputePartitionSplit {
    /// One submission per partition.
    None,
    /// Split at the wave boundary with most barriered resources.
    BarrierCost,
    /// Commit a short head early; chunks grow by `growth`x from `head` nodes.
    /// Remainder under `head` joins the last chunk; under `2*head` stays whole.
    EncodeOverlap { head: u32, growth: u32 },
}

impl ComputePartitionSplit {
    /// Default [`Self::EncodeOverlap`] preset.
    pub const ENCODE_OVERLAP_DEFAULT: Self = Self::EncodeOverlap { head: 8, growth: 2 };

    fn parse(v: &str) -> Option<Self> {
        match v {
            "none" => Some(Self::None),
            "barrier" => Some(Self::BarrierCost),
            "overlap" => Some(Self::ENCODE_OVERLAP_DEFAULT),
            _ => {
                let (head, growth) = v.strip_prefix("overlap:")?.split_once(',')?;
                Some(Self::EncodeOverlap {
                    head: head.trim().parse().ok().filter(|&h| h > 0)?,
                    growth: growth.trim().parse().ok().filter(|&g| g > 0)?,
                })
            }
        }
    }
}

/// Env value wins when it parses; unrecognized is logged once, ignored.
/// Fixed at runtime creation (plans cache against it).
fn resolve_compute_partition_split(
    backend: ComputePartitionSplit,
    requested: Option<ComputePartitionSplit>,
) -> ComputePartitionSplit {
    let env = std::env::var("NGPU_PARTITION_SPLIT").ok();
    select_compute_partition_split(backend, requested, env.as_deref())
}

fn select_compute_partition_split(
    backend: ComputePartitionSplit,
    requested: Option<ComputePartitionSplit>,
    env: Option<&str>,
) -> ComputePartitionSplit {
    let fallback = requested.unwrap_or(backend);
    let Some(value) = env else {
        return fallback;
    };
    ComputePartitionSplit::parse(value).unwrap_or_else(|| {
        tracing::warn!(
            %value,
            "unrecognized NGPU_PARTITION_SPLIT; using the runtime's partition split"
        );
        fallback
    })
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct RuntimeFeatures: u16 {
        /// CPU-readable scattered buffers readable without GPU copy (Vulkan/Metal).
        const ZERO_COPY_STORAGE_READBACK = 1 << 0;
        /// `hint_unused_above` can return physical memory.
        const BUFFER_DECOMMIT = 1 << 1;
        /// Deferred host writes/waits apply before GPU execute; enables
        /// nonblocking reuse instead of a coarse `begin_frame` wait.
        const HOST_SIDECAR_ON_SUBMIT_WORKER = 1 << 2;
        /// Upload partition may fuse with the next compute partition (Metal).
        const FUSE_UPLOAD_WITH_COMPUTE_PARTITIONS = 1 << 3;
        /// Inline ray queries and acceleration structures.
        const RAY_QUERY = 1 << 4;
        /// Ray-tracing pipelines (not Metal; use [`Self::RAY_QUERY`]).
        const RAY_TRACING_PIPELINES = 1 << 5;
        /// Mesh shaders and mesh dispatch.
        const MESH_SHADERS = 1 << 6;
        /// Amplification shaders; [`crate::api::MeshPipelineDesc::amplification`] may be set.
        const AMPLIFICATION_SHADERS = 1 << 7;
        /// External image import without copying.
        const EXTERNAL_TEXTURE = 1 << 8;
        /// Hardware sampler YCbCr conversion (multiplanar image sampled
        /// straight to RGB). Clear on every backend today. Vulkan
        /// (`VK_KHR_sampler_ycbcr_conversion`) conversion is baked into an
        /// immutable sampler in a descriptor set layout and needs a
        /// combined image-sampler over a multiplanar view, per
        /// format/model/range conversion objects, and format-feature
        /// queries; the bindless heap holds separate texture and sampler
        /// arrays updated after bind, so it cannot express that, and
        /// external import exposes per-plane views only. DX12 and Metal
        /// have no sampler-level equivalent (plane SRVs / `IOSurface` plane
        /// textures; conversion lives in separate video-processor APIs).
        /// Use the manual shader path in [`crate::api::video`] instead;
        /// see [`crate::api::video::YcbcrConversion`].
        const YCBCR_SAMPLER = 1 << 9;
    }
}

#[derive(Debug, Clone)]
pub struct RuntimeCapabilities {
    /// Preferred swapchain format.
    pub preferred_surface_format: TextureFormat,

    /// Preferred offscreen format.
    pub preferred_render_target_format: TextureFormat,

    pub supported_surface_formats: Vec<TextureFormat>,

    pub supported_render_target_formats: Vec<TextureFormat>,

    pub features: RuntimeFeatures,

    /// How costly in-place buffer resize (`resize_to`) is on this device.
    pub buffer_resize_cost: BufferResizeCost,

    /// Sparse / tile page size when applicable; informational for aligning resize hints.
    pub buffer_page_size: u64,

    /// Partition subdivision: backend default on [`Adapter`]; descriptor then
    /// env override on [`Runtime`].
    pub compute_partition_split: ComputePartitionSplit,

    /// Fixed subgroup width with consecutive invocations, else `None`.
    pub subgroup_width: Option<u32>,

    /// Bytes one storage binding addresses; `u64::MAX` if unbounded.
    /// Larger buffers bind through windows.
    pub storage_binding_range: u64,

    pub(crate) sample_support: crate::types::SampleSupport,
}

impl RuntimeCapabilities {
    /// Sample counts usable for render targets of `format`, including the depth buffer.
    #[must_use]
    pub fn supported_sample_counts(&self, format: TextureFormat) -> crate::types::SampleCounts {
        self.sample_support.get(format)
    }
}

impl Default for RuntimeCapabilities {
    fn default() -> Self {
        Self {
            preferred_surface_format: TextureFormat::Bgra8UnormSrgb,
            preferred_render_target_format: TextureFormat::Rgba8Unorm,
            supported_surface_formats: vec![
                TextureFormat::Bgra8UnormSrgb,
                TextureFormat::Bgra8Unorm,
            ],
            supported_render_target_formats: vec![
                TextureFormat::Rgba8Unorm,
                TextureFormat::Rgba8UnormSrgb,
                TextureFormat::Bgra8Unorm,
                TextureFormat::Bgra8UnormSrgb,
                TextureFormat::Rgba16Float,
                TextureFormat::Rgba32Float,
            ],
            features: RuntimeFeatures::ZERO_COPY_STORAGE_READBACK,
            buffer_resize_cost: BufferResizeCost::Copy,
            buffer_page_size: 64 * 1024,
            compute_partition_split: ComputePartitionSplit::BarrierCost,
            subgroup_width: None,
            storage_binding_range: u64::MAX,
            sample_support: crate::types::SampleSupport::probe(|_| crate::types::SampleCounts::X4),
        }
    }
}

/// Submit lock plus holder/waiter count; refcount under the registry
/// lock keeps waiters on the holder's lock object.
struct SubmitLockEntry {
    lock: Arc<ResourceSubmitLock>,
    refs: usize,
}

/// Owned-guard exclusive lock, held across derivation and submit.
struct ResourceSubmitLock {
    locked: Mutex<bool>,
    released: Condvar,
}

impl ResourceSubmitLock {
    const fn new() -> Self {
        Self {
            locked: Mutex::new(false),
            released: Condvar::new(),
        }
    }

    fn lock(&self) {
        let mut locked = self.locked.lock_unpoisoned();
        while *locked {
            locked = self
                .released
                .wait(locked)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *locked = true;
    }

    fn unlock(&self) {
        *self.locked.lock_unpoisoned() = false;
        self.released.notify_one();
    }
}

/// Held per-resource submit locks; dropping unlocks and unregisters them.
pub struct SubmitResourceGuards {
    inner: Arc<DeviceInner>,
    held: Vec<(BarrierResource, Arc<ResourceSubmitLock>)>,
}

impl Drop for SubmitResourceGuards {
    fn drop(&mut self) {
        for (_, lock) in self.held.iter().rev() {
            lock.unlock();
        }
        if self.held.is_empty() {
            return;
        }
        let mut registry = self.inner.submit_locks.lock_unpoisoned();
        for (resource, _) in &self.held {
            if let Some(entry) = registry.get_mut(resource) {
                entry.refs -= 1;
                if entry.refs == 0 {
                    registry.remove(resource);
                }
            }
        }
    }
}

/// Logical device handle; clones share one device, torn down after the
/// last handle and resource drop. Backend calls take `&self`.
pub struct Runtime {
    pub(crate) inner: Arc<DeviceInner>,
}

pub struct DeviceInner {
    pub(crate) backend: SharedBackend,
    pub(crate) handle: DeviceHandle,
    adapter: Adapter,
    library_registry: Arc<Mutex<ShaderLibraryRegistry>>,
    /// Frontend Slang session for compile-outside-mutex. Shared across device aliases.
    pub(crate) slang: Arc<OnceLock<Arc<SlangCompiler>>>,
    /// The backend's [`Validation`], read once so hot paths need not lock the backend.
    pub(crate) validation: Validation,
    /// Partition policy for this runtime. See [`resolve_compute_partition_split`].
    compute_partition_split: ComputePartitionSplit,
    /// Bytes one storage binding addresses on this runtime. See [`Runtime::storage_binding_range`].
    storage_binding_range: u64,
    /// Per-resource submit locks; see [`Runtime::lock_submit_resources`].
    submit_locks: Mutex<HashMap<BarrierResource, SubmitLockEntry>>,
    /// Weak refs to context trackers; destruction forgets in all of them.
    /// Dead contexts pruned lazily.
    usage_trackers: Mutex<Vec<Weak<Mutex<UsageTracker<BarrierResource>>>>>,
    /// Identity stamped into bindless ids issued on this device; see `NEXT_BINDLESS_DEVICE_ID`.
    bindless_device_id: u64,
    /// Weak lease refs by token (`BindlessId` is `Copy`); generation compared
    /// at record time. Dead entries pruned on register/lookup.
    bindless_leases: Mutex<HashMap<u64, Weak<dyn std::any::Any + Send + Sync>>>,
    /// Slot -> resource for declare-miss validation (`Validation::DECLARE`).
    /// Populated at `bindless_id` issue only when that check is on, so normal
    /// mode never locks or allocates here; empty otherwise.
    bindless_resources: Mutex<HashMap<(ResourceCategory, u32), BarrierResource>>,
}

impl Clone for Runtime {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

struct ShaderLibraryRegistry {
    libraries: HashMap<String, ShaderLibrary>,
    temp_dir: Option<PathBuf>,
    dirty: bool,
}

impl ShaderLibraryRegistry {
    fn new() -> Self {
        Self {
            libraries: HashMap::new(),
            temp_dir: None,
            dirty: true,
        }
    }

    fn register(&mut self, library: ShaderLibrary) -> Result<()> {
        let name = library.name().to_string();
        if self.libraries.contains_key(&name) {
            return Err(crate::error::NgpuError::Validation(format!(
                "Library '{name}' is already registered"
            )));
        }
        self.libraries.insert(name, library);
        self.dirty = true;
        Ok(())
    }

    fn unregister(&mut self, name: &str) -> bool {
        if self.libraries.remove(name).is_some() {
            self.dirty = true;
            true
        } else {
            false
        }
    }

    fn has(&self, name: &str) -> bool {
        self.libraries.contains_key(name)
    }

    fn list(&self) -> Vec<&str> {
        self.libraries
            .keys()
            .map(std::string::String::as_str)
            .collect()
    }

    /// Ensure temp files are written and return search paths.
    fn get_search_paths(&mut self) -> Result<Vec<PathBuf>> {
        if self.libraries.is_empty() {
            return Ok(vec![]);
        }

        if self.temp_dir.is_none() {
            let unique_id = REGISTRY_COUNTER.fetch_add(1, Ordering::Relaxed);
            let temp_dir = std::env::temp_dir().join(format!(
                "ngpu-shaders-{}-{}",
                std::process::id(),
                unique_id
            ));
            std::fs::create_dir_all(&temp_dir)
                .context("Failed to create shader library temp directory")
                .map_err(crate::error::NgpuError::from_backend)?;
            self.temp_dir = Some(temp_dir);
        }

        if self.dirty {
            let temp_dir = self
                .temp_dir
                .as_ref()
                .context("shader library temp directory missing")
                .map_err(crate::error::NgpuError::from_backend)?;

            for library in self.libraries.values() {
                for (module_path, source) in library.modules() {
                    let mut file_path = temp_dir.clone();
                    for component in module_path.split('/') {
                        file_path = file_path.join(component);
                    }
                    file_path.set_extension("slang");

                    if let Some(parent) = file_path.parent() {
                        std::fs::create_dir_all(parent)
                            .context("Failed to create module directory")
                            .map_err(crate::error::NgpuError::from_backend)?;
                    }

                    std::fs::write(&file_path, source)
                        .with_context(|| format!("Failed to write module: {module_path}"))
                        .map_err(crate::error::NgpuError::from_backend)?;
                }
            }

            self.dirty = false;
        }

        let temp_dir = self
            .temp_dir
            .clone()
            .context("shader library temp directory missing")
            .map_err(crate::error::NgpuError::from_backend)?;
        Ok(vec![temp_dir])
    }
}

impl Drop for ShaderLibraryRegistry {
    fn drop(&mut self) {
        if let Some(temp_dir) = self.temp_dir.take() {
            let _ = std::fs::remove_dir_all(temp_dir);
        }
    }
}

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
        let trackers: Vec<_> = {
            let mut trackers = self.inner.usage_trackers.lock_unpoisoned();
            trackers.retain(|weak| weak.strong_count() > 0);
            trackers.iter().filter_map(Weak::upgrade).collect()
        };
        for tracker in trackers {
            tracker.lock_unpoisoned().forget(&resource);
        }
    }

    /// Lock resources in global (kind, handle) order across derivation and backend
    /// submit, so both orders match for shared resources; disjoint submissions never
    /// wait.
    ///
    /// Lock order: registry, resource locks, tracker, backend.
    pub(crate) fn lock_submit_resources(
        &self,
        resources: &[BarrierResource],
    ) -> SubmitResourceGuards {
        let mut sorted: Vec<BarrierResource> = resources.to_vec();
        sorted.sort_unstable_by_key(|resource| match resource {
            BarrierResource::Buffer(handle) => (0, *handle),
            BarrierResource::Texture(handle) => (1, *handle),
            BarrierResource::DepthAttachment(handle) => (2, *handle),
        });
        sorted.dedup();
        let held: Vec<(BarrierResource, Arc<ResourceSubmitLock>)> = {
            let mut registry = self.inner.submit_locks.lock_unpoisoned();
            sorted
                .into_iter()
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
                bindless_device_id: NEXT_BINDLESS_DEVICE_ID.fetch_add(1, Ordering::Relaxed),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mock::MockBackend;

    fn test_device() -> Runtime {
        Runtime::from_backend(Box::new(MockBackend::new())).unwrap()
    }

    #[test]
    fn partition_split_override_parses() {
        use ComputePartitionSplit as S;
        assert_eq!(S::parse("none"), Some(S::None));
        assert_eq!(S::parse("barrier"), Some(S::BarrierCost));
        assert_eq!(S::parse("overlap"), Some(S::ENCODE_OVERLAP_DEFAULT));
        assert_eq!(
            S::parse("overlap:4, 3"),
            Some(S::EncodeOverlap { head: 4, growth: 3 })
        );
        assert_eq!(S::parse("overlap:0,2"), None);
        assert_eq!(S::parse("overlap:4"), None);
        assert_eq!(S::parse("fast"), None);
    }

    #[test]
    fn partition_split_selection_prefers_env_then_descriptor_then_backend() {
        use ComputePartitionSplit as S;
        let backend = S::BarrierCost;
        let requested = Some(S::None);
        assert_eq!(
            select_compute_partition_split(backend, requested, None),
            S::None
        );
        assert_eq!(select_compute_partition_split(backend, None, None), backend);
        assert_eq!(
            select_compute_partition_split(backend, requested, Some("overlap")),
            S::ENCODE_OVERLAP_DEFAULT
        );
        assert_eq!(
            select_compute_partition_split(backend, requested, Some("overlap:4,3")),
            S::EncodeOverlap { head: 4, growth: 3 }
        );
        assert_eq!(
            select_compute_partition_split(backend, requested, Some("fast")),
            S::None
        );
    }

    /// Panic under the backend lock must not cause a second teardown panic.
    #[test]
    fn test_ngpu_library_registered_by_default() {
        let device = test_device();
        assert!(device.has_library("ngpu_std"));
    }

    #[test]
    fn test_register_custom_library() {
        let device = test_device();

        let lib = ShaderLibrary::from_source("custom", "module custom;");
        device.register_library(lib).unwrap();

        assert!(device.has_library("custom"));
    }

    #[test]
    fn test_register_duplicate_fails() {
        let device = test_device();

        let lib1 = ShaderLibrary::from_source("mylib", "module mylib;");
        let lib2 = ShaderLibrary::from_source("mylib", "module mylib;");

        device.register_library(lib1).unwrap();
        let result = device.register_library(lib2);

        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("already registered")
        );
    }

    #[test]
    fn test_unregister_library() {
        let device = test_device();

        let lib = ShaderLibrary::from_source("temp", "module temp;");
        device.register_library(lib).unwrap();
        assert!(device.has_library("temp"));

        assert!(device.unregister_library("temp"));
        assert!(!device.has_library("temp"));
    }

    #[test]
    fn test_unregister_nonexistent_returns_false() {
        let device = test_device();
        assert!(!device.unregister_library("nonexistent"));
    }

    #[test]
    fn test_list_libraries() {
        let device = test_device();

        let libs = device.list_libraries();
        assert!(libs.contains(&"ngpu_std".to_string()));

        device
            .register_library(ShaderLibrary::from_source("extra", "module extra;"))
            .unwrap();
        let libs = device.list_libraries();
        assert!(libs.contains(&"ngpu_std".to_string()));
        assert!(libs.contains(&"extra".to_string()));
    }

    #[test]
    fn test_search_paths_writes_files() {
        let device = test_device();

        let paths = device.get_shader_search_paths().unwrap();
        assert_eq!(paths.len(), 1);

        let ngpu_file = paths[0].join("ngpu_std.slang");
        assert!(
            ngpu_file.exists(),
            "ngpu_std.slang should exist at {ngpu_file:?}"
        );

        let math_file = paths[0].join("ngpu_std/math.slang");
        assert!(
            math_file.exists(),
            "ngpu_std/math.slang should exist at {math_file:?}"
        );
    }
}
