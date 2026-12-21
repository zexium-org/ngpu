//! GPU runtime — the public machine root.
//!
//! [`Runtime`] is the cloneable, device-scoped agent. The public recording and
//! submission surface lives in [`crate::api`].
//!
//! - Recording with [`crate::api::CommandEncoder`] does not lock the backend.
//! - Resource creation and [`crate::api::Queue::submit`] call [`crate::backend::GpuBackend`] (`&self`); each backend owns its synchronization.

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

/// Unique ID generator for temp directories
static REGISTRY_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Process-unique identity for each logical device, stamped into every
/// `BindlessId` the device issues so a recording on another device can
/// reject it instead of silently binding whatever occupies the same slot
/// there. Starts at 1; 0 means "no device" and is never issued.
static NEXT_BINDLESS_DEVICE_ID: AtomicU64 = AtomicU64::new(1);

/// Information about a GPU adapter (physical device).
#[derive(Debug, Clone)]
pub struct AdapterInfo {
    /// Adapter index.
    pub id: u32,
    /// Runtime name.
    pub name: String,
    /// Vendor name.
    pub vendor: String,
    /// Backend type.
    pub backend: BackendType,
    /// Runtime type (discrete, integrated, etc.).
    pub device_type: DeviceType,
}

/// Process GPU memory usage reported by the OS / driver (when available).
///
/// On DX12 this comes from `IDXGIAdapter3::QueryVideoMemoryInfo`. Other backends
/// may leave this unset; callers can still use tracked allocator bytes.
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
    /// Total number of buffers ever allocated from the heap hierarchy (monotonically increasing).
    /// This counter does NOT decrease when buffers are freed.
    pub buffer_count: u32,
    /// Number of overflow heaps currently alive (0 in steady state).
    pub overflow_count: usize,
    /// Peak total bytes used across all heaps since last reset.
    pub high_water_bytes: u64,
    /// Size of the primary heap in bytes.
    pub primary_heap_bytes: u64,
}

/// Snapshot of a Metal texture heap allocator's state.
#[derive(Debug, Clone, Copy, Default)]
pub struct TextureHeapStats {
    /// Number of live textures currently allocated from the heap hierarchy.
    pub texture_count: u32,
    /// Number of overflow heaps currently alive (0 in steady state).
    pub overflow_count: usize,
}

/// GPU instance - entry point for Ngpu.
///
/// Create an instance to enumerate adapters and create devices.
pub struct Instance {
    backend: SharedBackend,
}

impl Instance {
    /// Create a new Ngpu instance, validating as [`Validation::from_env`] requests.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn new() -> Result<Self> {
        Self::with_validation(Validation::from_env())
    }

    /// Create a new Ngpu instance whose backend and runtimes run the checks in `validation`.
    ///
    /// Some API-level switches are process-wide by nature: Metal reads
    /// `MTL_SHADER_VALIDATION` once, before its first device exists.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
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

    /// Enumerate available GPU adapters.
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
    /// Returns an error if the operation fails.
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

    /// Get the backend type (Vulkan, Metal, DX12).
    #[must_use]
    pub fn backend_type(&self) -> BackendType {
        self.backend.backend_type()
    }
}

/// Options for [`Instance::request_adapter`].
#[derive(Debug, Clone)]
pub struct RequestAdapterOptions {
    /// Prefer a high-performance or low-power adapter when multiple are available.
    pub power_preference: PowerPreference,
    /// When true on DX12, select the WARP software adapter.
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

/// Power preference for adapter selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerPreference {
    /// No preference — use the first enumerated adapter.
    None,
    /// Prefer integrated / low-power GPUs.
    LowPower,
    /// Prefer discrete / high-performance GPUs, with integrated and other fallbacks.
    HighPerformance,
}

/// Descriptor for [`Adapter::request_runtime`].
#[derive(Debug, Clone, Default)]
pub struct RuntimeDescriptor {
    /// Optional debug label for the logical device.
    pub label: Option<String>,

    /// How large pure-compute partitions are subdivided into submissions.
    ///
    /// `None` keeps the backend default ([`ComputePartitionSplit::None`] on Metal, CUDA,
    /// and WebGPU; [`ComputePartitionSplit::BarrierCost`] on Vulkan, DX12, and CPU).
    /// `NGPU_PARTITION_SPLIT` overrides this when it parses as `none`, `barrier`,
    /// `overlap`, or `overlap:<head>,<growth>`. An unrecognized value is logged and ignored.
    pub compute_partition_split: Option<ComputePartitionSplit>,

    /// Bytes one storage binding may address, when below the adapter's
    /// [`RuntimeCapabilities::storage_binding_range`]. At least 4096.
    ///
    /// Buffers larger than the effective range bind through windows of it, so a
    /// small value runs those paths on any adapter.
    pub storage_binding_range: Option<u64>,
}

/// The smallest [`RuntimeDescriptor::storage_binding_range`].
const MIN_STORAGE_BINDING_RANGE: u64 = 4096;

pub struct AdapterInner {
    backend: SharedBackend,
    info: AdapterInfo,
    caps: RuntimeCapabilities,
}

/// A physical GPU adapter with immutable capabilities.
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
    /// Immutable adapter metadata (name, vendor, device type, backend).
    #[must_use]
    pub fn get_info(&self) -> AdapterInfo {
        self.inner.info.clone()
    }

    /// Immutable capability snapshot for this adapter.
    #[must_use]
    pub fn capabilities(&self) -> RuntimeCapabilities {
        self.inner.caps.clone()
    }

    /// Create a logical [`Runtime`] on this adapter.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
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
            }),
        })
    }

    /// Get the adapter ID.
    #[must_use]
    pub fn id(&self) -> u32 {
        self.inner.info.id
    }

    /// Get the adapter name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.inner.info.name
    }

    /// Get the device type.
    #[must_use]
    pub fn device_type(&self) -> DeviceType {
        self.inner.info.device_type
    }

    /// Get the vendor name.
    #[must_use]
    pub fn vendor(&self) -> &str {
        &self.inner.info.vendor
    }
}

/// How a large pure-compute partition is subdivided into separate submissions.
///
/// Present, render-pass, CPU-dispatch, and retainability boundaries always split a
/// schedule; this policy only refines the pure-compute partitions between them.
/// Every choice is a function of the schedule's shape alone, so identical command
/// streams split identically on every submit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputePartitionSplit {
    /// One submission per partition.
    None,
    /// Split once at the wave boundary with the most barriered resources (typically
    /// coarse→fine), so the two halves can overlap in the GPU pipeline.
    BarrierCost,
    /// Commit a short head early so the GPU executes it while the CPU encodes the
    /// rest. Chunks are counted in schedule nodes: the first holds `head`, and each
    /// later chunk holds `growth` times the previous one, so each chunk can be encoded
    /// while the GPU runs the one before it. A remainder smaller than `head` joins the
    /// last chunk, and partitions under `2 * head` nodes stay whole.
    EncodeOverlap { head: u32, growth: u32 },
}

impl ComputePartitionSplit {
    /// Preset for [`Self::EncodeOverlap`]. On an M1 llama decode step (about 63
    /// dispatches), heads of 4–16 nodes and growth from 2 up to a plain two-way split
    /// all measured within noise.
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

/// `NGPU_PARTITION_SPLIT`, when it parses, wins over `requested` and `backend`.
///
/// An unrecognized value is logged once per runtime and ignored. The result is fixed
/// when the runtime is created: partition plans are cached against it.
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
    /// Boolean adapter capabilities reported by [`RuntimeCapabilities::features`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct RuntimeFeatures: u16 {
        /// [`crate::types::BufferFlags::CPU_READABLE`] scattered buffers can be read from CPU
        /// without a GPU copy.
        ///
        /// Set on Vulkan (`HOST_VISIBLE` storage) and Metal (Shared storage). Clear on Direct3D 12
        /// (requires GPU copy to a READBACK heap).
        const ZERO_COPY_STORAGE_READBACK = 1 << 0;
        /// `hint_unused_above` on backing buffer allocations can return physical memory to the system.
        const BUFFER_DECOMMIT = 1 << 1;
        /// Deferred host writes / host-observed waits are applied before GPU execute (DX12,
        /// Vulkan, and Metal submission workers; WebGPU at enqueue on the caller thread via
        /// queue-ordered `Queue::write_buffer`).
        ///
        /// When set, callers may use nonblocking resource reuse (timeline epochs) instead of a
        /// coarse `begin_frame` GPU wait. When clear, callers must keep synchronous host
        /// writes and render-thread reuse gates.
        const HOST_SIDECAR_ON_SUBMIT_WORKER = 1 << 2;
        /// The submit path may fuse an upload-only partition with the immediately following
        /// compute partition into one command buffer.
        ///
        /// Set on Metal so blit uploads and compute dispatches share one `MTLCommandBuffer`
        /// (blit encoder → compute encoder). Clear elsewhere: upload and compute partitions
        /// remain separate submissions.
        const FUSE_UPLOAD_WITH_COMPUTE_PARTITIONS = 1 << 3;
        /// Inline ray queries (Vulkan `VK_KHR_ray_query` + acceleration structures, DXR tier 1.1,
        /// Metal `supportsRaytracing`).
        ///
        /// When set, [`crate::accel::AccelerationStructure`] create/build and `Accel` shader
        /// parameters are available. WebGPU clears this until WGSL inline ray query is wired
        /// through Slang.
        const RAY_QUERY = 1 << 4;
        /// Ray-tracing pipelines (Vulkan `VK_KHR_ray_tracing_pipeline`, DXR tier 1.0+). Metal
        /// clears this (use [`Self::RAY_QUERY`] instead).
        ///
        /// When set, [`crate::api::RayTracingPipeline`] and [`crate::api::RayTracingPass::trace_rays`] are available.
        const RAY_TRACING_PIPELINES = 1 << 5;
        /// Mesh shaders (Vulkan `VK_EXT_mesh_shader`, DX12 mesh-shader tier 1, Metal Apple7 /
        /// Mac2 / Metal3).
        ///
        /// When set, [`crate::api::MeshPipeline`] and mesh dispatch are available on Vulkan, DX12, and Metal.
        const MESH_SHADERS = 1 << 6;
        /// Amplification / task / object shaders alongside mesh shaders.
        ///
        /// When set, [`crate::api::MeshPipelineDesc::amplification`] may be set.
        const AMPLIFICATION_SHADERS = 1 << 7;
        /// External image import ([`crate::api::Device::import_texture`],
        /// [`crate::video::PlanarVideoFrame::from_external`]).
        ///
        /// Vulkan sets it with `VK_KHR_external_memory_fd`, `VK_EXT_external_memory_dma_buf`,
        /// and `VK_EXT_image_drm_format_modifier` (dma-buf only). Clear on DX12 and Metal.
        const EXTERNAL_TEXTURE = 1 << 8;
    }
}

/// Runtime capabilities and format preferences.
///
/// Use this to query the optimal formats and limits for your use case.
#[derive(Debug, Clone)]
pub struct RuntimeCapabilities {
    /// Preferred format for window surfaces (swapchains).
    /// For windowed apps, use this for `RenderPipelineDesc::target_format`.
    pub preferred_surface_format: TextureFormat,

    /// Preferred format for off-screen render targets.
    /// For headless rendering (video encoding, CPU readback), use this format.
    pub preferred_render_target_format: TextureFormat,

    /// Formats supported for window surfaces.
    pub supported_surface_formats: Vec<TextureFormat>,

    /// Formats supported for render targets.
    pub supported_render_target_formats: Vec<TextureFormat>,

    /// Boolean adapter capabilities; see [`RuntimeFeatures`].
    pub features: RuntimeFeatures,

    /// How costly in-place buffer resize (`resize_to`) is on this device.
    pub buffer_resize_cost: BufferResizeCost,

    /// Sparse / tile page size when applicable; informational for aligning resize hints.
    pub buffer_page_size: u64,

    /// How large pure-compute partitions are subdivided into separate submissions.
    ///
    /// On an [`Adapter`] this is the backend default: [`ComputePartitionSplit::None`] on
    /// Metal, CUDA, and WebGPU, and [`ComputePartitionSplit::BarrierCost`] on Vulkan,
    /// DX12, and CPU. On a [`Runtime`] it is that default, then
    /// [`RuntimeDescriptor::compute_partition_split`], then `NGPU_PARTITION_SPLIT`
    /// when the variable parses.
    pub compute_partition_split: ComputePartitionSplit,

    /// Threads per subgroup (warp, wave) of a compute workgroup, when every subgroup
    /// has exactly this many and holds consecutive local invocations of a
    /// one-dimensional workgroup. `None` when the width can vary or is unknown.
    pub subgroup_width: Option<u32>,

    /// Bytes one storage-buffer binding may address (Vulkan `maxStorageBufferRange`).
    /// `u64::MAX` where bindings are unbounded.
    ///
    /// A larger buffer binds through windows of this range; see
    /// [`Runtime::storage_binding_range`].
    pub storage_binding_range: u64,

    /// Multisample support; see [`Self::supported_sample_counts`].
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

/// A GPU device - used to create resources and render.
///
/// `Runtime` is a lightweight, cloneable handle (internally reference-counted).
/// Cloning a `Runtime` is cheap (`Arc` bump) and gives you another handle to the
/// same underlying GPU device. The physical device is only torn down once every
/// `Runtime` handle **and** every resource created from it have been dropped.
///
/// # Thread Safety
///
/// Internally, `Runtime` calls the backend through `&self`; the backend owns its synchronization:
/// - Resource creation is thread-safe
/// - Command recording does not touch the backend
/// - Submission uses per-context sessions
///
/// See the crate documentation for best practices.
///
/// # Shader Libraries
///
/// The device maintains a registry of shader libraries that are automatically
/// available to all shaders compiled for this device. The built-in `ngpu`
/// library is registered by default.
///
/// ```rust,ignore
/// use ngpu::api::ShaderLibrary;
///
/// // Register a custom library
/// runtime.register_library(ShaderLibrary::from_source("mylib", "module mylib;"))?;
///
/// // Check if a library is registered
/// assert!(runtime.has_library("ngpu"));
/// ```
/// One resource's submit lock plus how many submits hold or wait on it.
/// The refcount (mutated only under the registry lock, incremented before
/// blocking and decremented after unlocking) keeps the entry alive while
/// anyone is queued on it, so a waiter can never end up on a different
/// lock object than the holder it is waiting for.
struct SubmitLockEntry {
    lock: Arc<ResourceSubmitLock>,
    refs: usize,
}

/// A plain exclusive lock whose guard can be owned (`Arc` + drop), unlike
/// [`Mutex`]'s borrowing guard: a submission locks a whole set of these
/// and holds them across derivation and the backend submit.
struct ResourceSubmitLock {
    locked: Mutex<bool>,
    released: Condvar,
}

impl ResourceSubmitLock {
    fn new() -> Self {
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
pub(crate) struct SubmitResourceGuards {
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
    /// Per-resource submit locks, created on demand and removed when the
    /// last holder/waiter releases. See [`Runtime::lock_submit_resources`].
    submit_locks: Mutex<HashMap<BarrierResource, SubmitLockEntry>>,
    /// Weak refs to every live context's barrier-derivation tracker on this
    /// runtime. Resources are runtime-scoped while trackers are per-context,
    /// so destroying a resource must forget it in *all* of them; otherwise a
    /// later resource reusing the handle on another queue would inherit the
    /// destroyed resource's synced usage. Dead contexts are pruned lazily.
    usage_trackers: Mutex<Vec<Weak<Mutex<UsageTracker<BarrierResource>>>>>,
    /// Identity stamped into bindless ids issued on this device; see
    /// `NEXT_BINDLESS_DEVICE_ID`.
    bindless_device_id: u64,
    /// Weak refs to the expirable leases (surface frames) behind bindless
    /// ids issued on this device, keyed by the lease token the id carries.
    /// A `BindlessId` is `Copy` and cannot hold the lease itself, so
    /// `set_bindings` resolves the token here and compares the lease
    /// generation the id captured at issuance. The concrete lease type
    /// lives in the API layer, hence the erasure; dead entries are pruned
    /// on registration and lookup.
    bindless_leases: Mutex<HashMap<u64, Weak<dyn std::any::Any + Send + Sync>>>,
}

impl Clone for Runtime {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

/// Internal registry for shader libraries.
struct ShaderLibraryRegistry {
    libraries: HashMap<String, ShaderLibrary>,
    /// Temp directory for library sources (lazily created)
    temp_dir: Option<PathBuf>,
    /// Whether temp files are out of sync with libraries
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
    /// Physical adapter this device was created from.
    #[must_use]
    pub fn adapter(&self) -> &Adapter {
        &self.inner.adapter
    }

    /// Get the adapter ID this device was created on.
    #[must_use]
    pub fn adapter_id(&self) -> u32 {
        self.inner.adapter.id()
    }

    /// Get the device type (discrete GPU, integrated GPU, CPU/software, etc.).
    #[must_use]
    pub fn device_type(&self) -> DeviceType {
        self.inner.adapter.device_type()
    }

    /// Graphics backend used by this device (Vulkan, Dx12, Metal, ...).
    #[must_use]
    pub fn backend_type(&self) -> BackendType {
        self.inner.backend.backend_type()
    }

    /// The checks this runtime's backend runs (see [`Instance::with_validation`]).
    #[must_use]
    pub fn validation(&self) -> Validation {
        self.inner.validation
    }

    /// Check if the device is still valid.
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

    /// Identity stamped into bindless ids issued on this device.
    pub(crate) fn bindless_device_id(&self) -> u64 {
        self.inner.bindless_device_id
    }

    /// Register (or refresh) the expirable lease behind a bindless id so a
    /// later recording can resolve the id's lease token. See
    /// `DeviceInner::bindless_leases`.
    pub(crate) fn register_bindless_lease(
        &self,
        token: u64,
        lease: &Arc<dyn std::any::Any + Send + Sync>,
    ) {
        let mut leases = self.inner.bindless_leases.lock_unpoisoned();
        leases.retain(|_, weak| weak.strong_count() > 0);
        leases.insert(token, Arc::downgrade(lease));
    }

    /// Resolve a bindless id's lease token to the live lease, if it still
    /// exists. `None` means the lease (and everything that held it) is
    /// gone, so the id has expired.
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

    /// Forget `resource` in every live context tracker on this runtime.
    ///
    /// Called at destroy *request* time (last API reference dropped, present,
    /// resize, readback free), before the backend destroy runs. That timing
    /// is the safe side of deferred destruction: the backend may only hand
    /// the handle out again after it executes the deferred destroy, by which
    /// point the forget has already happened, so no new incarnation can race
    /// ahead of it and inherit stale synced state. Conversely no legitimate
    /// use of the old incarnation can still be derived after this point:
    /// recorded-but-unsubmitted uses hold a keepalive that keeps the resource
    /// alive, and `Queue::submit` retains those keepalives until derivation
    /// and backend submission are done. Waiting for deferred-destroy
    /// execution instead would need a backend callback and would open exactly
    /// the reuse-before-forget race this avoids.
    ///
    /// Lock order: registry lock, then each tracker lock in turn. Submission
    /// takes only its own tracker lock, so there is no reverse ordering.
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

    /// Lock every resource in `resources` for one submission, in a global
    /// (kind, handle) order so overlapping submissions cannot deadlock.
    ///
    /// Barrier derivation commits to the per-context tracker before the
    /// backend submit runs, so derivation order is only meaningful if
    /// backend submission (recording included: Vulkan reads and stores
    /// each texture's current layout while recording barriers) happens in
    /// the same order for submissions that share a resource. Holding
    /// these locks across derivation + backend submit makes the two
    /// atomic with respect to other submissions touching any of the same
    /// resources, on any queue of this runtime. Submissions over disjoint
    /// resources never wait on each other and keep recording in parallel.
    ///
    /// Lock order: registry lock (briefly, to refcount entries), then the
    /// per-resource locks in sorted order, then the context tracker lock
    /// and backend locks. Nothing else takes a per-resource submit lock,
    /// so there is no reverse ordering.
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

    /// GPU progress for a live context on this device.
    pub(crate) fn context_gpu_progress(
        &self,
        ctx: crate::backend::ContextHandle,
    ) -> crate::timeline::TimelineValue {
        self.inner.backend.gpu_progress(ctx)
    }

    /// Returns `true` if the device has been permanently lost.
    ///
    /// After this returns `true`, all further submit / wait calls will fail with
    /// [`NgpuError::DeviceLost`]. The device should be dropped and re-created.
    #[must_use]
    pub fn is_device_lost(&self) -> bool {
        self.inner.backend.is_device_lost(self.inner.handle)
    }

    /// OS/driver video-memory usage for this device, when the backend can query it.
    ///
    /// On DX12 this is `IDXGIAdapter3::QueryVideoMemoryInfo` (local + non-local segments).
    #[must_use]
    pub fn video_memory_info(&self) -> Option<VideoMemoryInfo> {
        self.inner.backend.query_video_memory(self.inner.handle)
    }

    /// Number of bindless descriptor slots still available for allocation in
    /// the given `category`.
    ///
    /// Use this to check remaining capacity and make adaptive cleanup
    /// decisions (e.g. calling `Queue::poll`
    /// when slots are low) rather than relying on fixed heuristics.
    ///
    /// Returns `u32::MAX` on backends that don't enforce a per-category cap
    /// (currently Vulkan and DX12, which support 16 384+ per category).
    #[must_use]
    pub fn available_bindless_slots(&self, category: ResourceCategory) -> u32 {
        let backend = &self.inner.backend;
        backend.available_bindless_slots(self.inner.handle, category)
    }

    /// Maximum number of bindless descriptor slots per category for this device.
    ///
    /// Returns `u32::MAX` on backends that don't enforce a meaningful per-category cap.
    #[must_use]
    pub fn max_bindless_slots_per_category(&self, category: ResourceCategory) -> u32 {
        let backend = &self.inner.backend;
        backend.max_bindless_slots_per_category(self.inner.handle, category)
    }

    /// Maximum concurrent submission contexts this device can create.
    ///
    /// On Vulkan this is the size of the per-device compute-queue pool (fixed at
    /// device create). On DX12/Metal it is effectively unlimited (`u32::MAX`).
    #[must_use]
    pub fn max_submission_contexts(&self) -> u32 {
        let backend = &self.inner.backend;
        backend.max_submission_contexts(self.inner.handle)
    }

    /// Snapshot of the Metal buffer heap allocator state.
    /// Returns `None` on non-Metal backends.
    #[doc(hidden)]
    #[must_use]
    pub fn buffer_heap_stats(&self) -> Option<BufferHeapStats> {
        let backend = &self.inner.backend;
        backend.buffer_heap_stats(self.inner.handle)
    }

    /// Snapshot of the Metal texture heap allocator state.
    /// Returns `None` on non-Metal backends.
    #[doc(hidden)]
    #[must_use]
    pub fn texture_heap_stats(&self) -> Option<TextureHeapStats> {
        let backend = &self.inner.backend;
        backend.texture_heap_stats(self.inner.handle)
    }

    /// Bindless buffer/texture destroys that may span contexts (device-level deferred queue).
    #[doc(hidden)]
    #[must_use]
    pub fn device_deferred_deletion_pending_count(&self) -> usize {
        let backend = &self.inner.backend;
        backend.device_deferred_deletion_pending_count(self.inner.handle)
    }

    /// Get device capabilities and format preferences.
    ///
    /// Use this to query optimal formats for your use case:
    /// - Windowed apps: use `preferred_surface_format` for pipelines
    /// - Headless/streaming: use `preferred_render_target_format` for `RenderTarget`
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use ngpu::api::{Instance, RequestAdapterOptions, RuntimeDescriptor, RuntimeFeatures};
    ///
    /// let instance = Instance::new()?;
    /// let adapter = instance.request_adapter(&RequestAdapterOptions::default())?;
    /// let device = adapter.request_runtime(&RuntimeDescriptor::default())?;
    /// let caps = device.capabilities();
    ///
    /// println!("Surface format: {:?}", caps.preferred_surface_format);
    /// println!("RenderTarget format: {:?}", caps.preferred_render_target_format);
    /// println!("Zero-copy CPU storage readback: {}", caps.features.contains(RuntimeFeatures::ZERO_COPY_STORAGE_READBACK));
    /// # Ok::<(), ngpu::api::NgpuError>(())
    /// ```
    #[must_use]
    pub fn capabilities(&self) -> RuntimeCapabilities {
        let mut caps = self.inner.adapter.capabilities();
        caps.compute_partition_split = self.inner.compute_partition_split;
        caps.storage_binding_range = self.inner.storage_binding_range;
        caps
    }

    /// Bytes one storage binding addresses on this runtime: the adapter's
    /// [`RuntimeCapabilities::storage_binding_range`], or the smaller
    /// [`RuntimeDescriptor::storage_binding_range`].
    ///
    /// A buffer larger than this binds through overlapping windows of it, each starting
    /// half a range after the last, so any span of up to half the range has one.
    #[must_use]
    pub fn storage_binding_range(&self) -> u64 {
        self.inner.storage_binding_range
    }

    /// Register a shader library for use in shader imports.
    ///
    /// After registration, shaders can use `import <library_name>;` to access
    /// the library's modules.
    ///
    /// # Errors
    ///
    /// Returns an error if a library with the same name is already registered.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use ngpu::api::ShaderLibrary;
    ///
    /// let my_lib = ShaderLibrary::from_source("myutils", r#"
    ///     module myutils;
    ///     public float3 custom_color() { return float3(1, 0, 0); }
    /// "#);
    ///
    /// device.register_library(my_lib)?;
    ///
    /// // Now shaders can use: import myutils;
    /// ```
    pub fn register_library(&self, library: ShaderLibrary) -> Result<()> {
        tracing::debug!(library_name = %library.name(), "Registering shader library");
        self.inner
            .library_registry
            .lock_unpoisoned()
            .register(library)
    }

    /// Unregister a shader library.
    ///
    /// Returns `true` if the library was found and removed, `false` if it
    /// wasn't registered.
    ///
    /// # Note
    ///
    /// Unregistering the built-in `ngpu` library is allowed but not recommended,
    /// as many shader utilities depend on it.
    #[must_use]
    pub fn unregister_library(&self, name: &str) -> bool {
        self.inner
            .library_registry
            .lock_unpoisoned()
            .unregister(name)
    }

    /// Check if a shader library is registered.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // The ngpu library is registered by default
    /// assert!(device.has_library("ngpu"));
    /// ```
    #[must_use]
    pub fn has_library(&self, name: &str) -> bool {
        self.inner.library_registry.lock_unpoisoned().has(name)
    }

    /// List all registered shader libraries.
    ///
    /// Returns the names of all currently registered libraries.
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

    /// Notify the backend that all transient buffers have been freed and the
    /// underlying heap/allocator bookkeeping should be rebalanced. On Metal
    /// this replaces the primary heap (right-sized to recent peak usage) and
    /// drops overflow heaps, so subsequent frames allocate from one contiguous
    /// heap instead of chasing overflow after overflow.
    ///
    /// The backend is responsible for making the call safe: it will block
    /// until in-flight GPU work finishes before touching the heaps, so
    /// callers do not need to issue their own `wait_fence` first. They must
    /// however have already dropped any Rust-side references to buffers
    /// allocated from these heaps (otherwise the underlying Metal allocation
    /// remains alive and the reset is a no-op for that range).
    ///
    /// Typical use is just before a large reallocation (e.g. recreating a
    /// long-lived pool backing buffer) or at a natural steady-state boundary
    /// such as a resize or scene change.
    pub fn reset_buffer_heaps(&self) {
        self.inner.backend.reset_buffer_heaps(self.inner.handle);
    }

    /// Ensure the internal heap can accommodate at least `min_capacity` bytes
    /// in a single allocation without overflow. Call after `reset_buffer_heaps`
    /// and before creating large pool backing buffers.
    pub fn ensure_buffer_heap_capacity(&self, min_capacity: u64) {
        self.inner
            .backend
            .ensure_buffer_heap_capacity(self.inner.handle, min_capacity);
    }

    /// Drop empty overflow heaps (both buffer and texture) after frame cleanup.
    ///
    /// Safe to call after retired buffers/textures have been dropped. On Metal
    /// this releases `MTLHeap` objects that accumulated during frames when the
    /// primary heaps couldn't satisfy all allocations.
    pub fn compact_overflow_heaps(&self) {
        self.inner.backend.compact_overflow_heaps(self.inner.handle);
    }

    /// Drop backend-held Slang / driver compiler session state to reduce host RSS.
    ///
    /// On Metal this frees the persistent Slang compiler that usually holds large
    /// IR caches. Call after all pipelines you need are created; any later lazy
    /// compile will re-instantiate the compiler.
    pub fn release_idle_shader_compiler(&self) {
        self.inner.backend.release_idle_shader_compiler();
    }

    /// Query the platform row-pitch and staging buffer layout for an UPLOAD from a 2-D texture region.
    ///
    /// On DX12 rows are padded to 256-byte alignment; on Vulkan and Metal rows are tight
    /// (`width × bpp`).  Use the returned [`crate::texture::TextureCopyFootprint`] to allocate
    /// a `CPU_WRITABLE` buffer of `staging_bytes` capacity and write each row at `row_pitch`
    /// stride starting from byte `footprint_offset` — then pass `row_pitch` as the
    /// `src_row_pitch` argument to a buffer-to-texture copy so the
    /// backend can skip the intermediate repack step.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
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

    /// Get search paths for shader compilation (internal use).
    pub(crate) fn get_shader_search_paths(&self) -> Result<Vec<PathBuf>> {
        self.inner
            .library_registry
            .lock_unpoisoned()
            .get_search_paths()
    }

    /// Reflect the memory layout of a Slang `struct` by compiling `shader_source` once for reflection.
    ///
    /// Search paths include registered shader libraries (same as [`ShaderModule::from_slang`](crate::api::ShaderModule::from_slang)). The
    /// active backend's codegen target (SPIR-V / DXIL / Metal) is used so reported layout matches
    /// real shader compilation.
    ///
    /// `shader_source` must declare a vertex entry point named **`vs_main`**.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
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
            }),
        })
    }

    /// The closure runs under the backend lock. Dropping the last reference to a
    /// resource inside it does not deadlock: the destroy is deferred and runs
    /// after the closure returns, before this call returns.
    ///
    /// # Errors
    /// Fails when the backend is not `MockBackend`.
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

    /// A panic while the backend lock is held must not turn later teardown into a
    /// second panic, which aborts the process when it happens during unwinding.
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
