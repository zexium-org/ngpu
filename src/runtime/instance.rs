use super::adapter::{Adapter, AdapterInner};
use super::partition::ComputePartitionSplit;
use crate::backend::{self, SharedBackend};
use crate::error::Result;
use crate::types::{BackendType, DeviceType};
use crate::validation_env::Validation;
use anyhow::Context;
use std::sync::Arc;

#[derive(Debug, Clone)]
/// Adapter identity, vendor, backend, and device class.
pub struct AdapterInfo {
    /// Stable adapter identifier within this instance.
    pub id: u32,
    /// Adapter display name.
    pub name: String,
    /// Adapter vendor name.
    pub vendor: String,
    /// Graphics backend serving this adapter.
    pub backend: BackendType,
    /// Adapter device class.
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
    /// Primary device-local heap size in bytes.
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

/// Backend instance used to enumerate adapters and create runtimes.
pub struct Instance {
    backend: SharedBackend,
}

impl Instance {
    /// Create a new Ngpu instance, validating as [`Validation::from_env`] requests.
    ///
    /// # Errors
    /// No usable backend can be created for this platform.
    pub fn new() -> Result<Self> {
        Self::with_validation(Validation::from_env())
    }

    /// Create with `validation`; some switches are process-wide (Metal reads
    /// `MTL_SHADER_VALIDATION` before its first device).
    ///
    /// # Errors
    /// No usable backend can be created, or `validation` cannot be applied.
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

    /// All adapters visible to this instance.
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
    /// No adapter matches `opts`, or adapter enumeration fails.
    pub fn request_adapter(&self, opts: &AdapterRequestDesc) -> Result<Adapter> {
        #[cfg(all(feature = "dx12", target_os = "windows"))]
        {
            if self.backend_type() == BackendType::Dx12
                && opts.adapter_selection == AdapterSelection::ForceFallback
            {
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
    /// Graphics backend used by this instance.
    pub fn backend_type(&self) -> BackendType {
        self.backend.backend_type()
    }
}

#[derive(Debug, Clone)]
/// Adapter selection request: power preference and selection policy.
pub struct AdapterRequestDesc {
    /// Prefer a high-performance or low-power adapter when multiple are available.
    pub power_preference: PowerPreference,
    /// Adapter selection policy.
    pub adapter_selection: AdapterSelection,
}

impl Default for AdapterRequestDesc {
    fn default() -> Self {
        #[cfg(all(feature = "dx12", target_os = "windows"))]
        let adapter_selection = if crate::backend::dx12::env_force_warp() {
            AdapterSelection::ForceFallback
        } else {
            AdapterSelection::Automatic
        };
        #[cfg(not(all(feature = "dx12", target_os = "windows")))]
        let adapter_selection = AdapterSelection::Automatic;
        Self {
            power_preference: PowerPreference::HighPerformance,
            adapter_selection,
        }
    }
}

/// Which adapter to select.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AdapterSelection {
    /// Select by [`PowerPreference`].
    #[default]
    Automatic,
    /// DX12: select the WARP software adapter.
    ForceFallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Which GPU class to prefer when several adapters are present.
pub enum PowerPreference {
    /// First enumerated adapter.
    None,
    /// Prefer integrated / low-power GPUs.
    LowPower,
    /// Prefer discrete, then integrated/other.
    HighPerformance,
}

/// Portable bindless capacity used when
/// [`RuntimeDesc::bindless_capacity`] is `None`.
///
/// This is the single definition of the default; backends lower it to a queried
/// device limit where one exists (Vulkan) and callers may request a
/// larger capacity up to the backend maximum.
pub const DEFAULT_BINDLESS_CAPACITY: std::num::NonZeroU32 =
    std::num::NonZeroU32::new(16_384).expect("non-zero");

#[derive(Debug, Clone, Default)]
/// Runtime/device creation descriptor: capacities, budgets, and policy overrides.
pub struct RuntimeDesc {
    /// Optional logical-device debug label.
    pub label: Option<String>,

    /// Pure-compute partition subdivision. `None` is the backend default;
    /// `NGPU_PARTITION_SPLIT` overrides when it parses.
    pub compute_partition_split: Option<ComputePartitionSplit>,

    /// Per-binding storage range cap; larger buffers bind through
    /// windows starting half a range apart. Must be non-zero and a
    /// multiple of twice the adapter's
    /// [`super::RuntimeCapabilities::storage_binding_alignment`], so
    /// half-range window steps satisfy the offset alignment. Values
    /// above the adapter cap are rounded down to that multiple; the
    /// effective value is reported by
    /// [`super::Runtime::storage_binding_range`]. `None` uses the
    /// adapter cap unchanged.
    pub storage_binding_range: Option<std::num::NonZeroU64>,

    /// Bindless slots per resource category. `None` uses
    /// [`DEFAULT_BINDLESS_CAPACITY`], lowered to the queried device
    /// maximum where that is smaller. A request above the backend
    /// maximum (queried Vulkan limits, the DX12 heap specification
    /// limit) is an error, never a silent clamp. The effective
    /// capacity is reported by
    /// [`super::Runtime::max_bindless_slots_per_category`].
    pub bindless_capacity: Option<std::num::NonZeroU32>,

    /// Total bytes retained staging/heap pools may keep idle.
    /// `None` retains nothing beyond each pool's single-entry
    /// floor (budget 0): there is no groundless default budget,
    /// so a caller that wants idle retention states its size.
    /// Each pool trims against the full budget independently.
    pub retained_memory_budget: Option<std::num::NonZeroU64>,
}
