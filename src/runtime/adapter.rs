use super::capabilities::RuntimeCapabilities;
use super::device::{DeviceInner, Runtime};
use super::instance::{AdapterInfo, RuntimeDesc};
use super::partition::resolve_compute_partition_split;
use super::registry::ShaderLibraryRegistry;
use crate::backend::SharedBackend;
use crate::error::Result;
use crate::shader_library::ShaderLibrary;
#[cfg(all(feature = "dx12", target_os = "windows"))]
use crate::types::BackendType;
use crate::types::DeviceType;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

pub struct AdapterInner {
    pub(super) backend: SharedBackend,
    pub(super) info: AdapterInfo,
    pub(super) caps: RuntimeCapabilities,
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
    /// Adapter identity and backend information.
    pub fn get_info(&self) -> AdapterInfo {
        self.inner.info.clone()
    }

    #[must_use]
    /// Capabilities reported by this adapter.
    pub fn capabilities(&self) -> RuntimeCapabilities {
        self.inner.caps.clone()
    }

    /// Create a logical [`Runtime`] on this adapter.
    ///
    /// # Errors
    /// Descriptor values are invalid for this adapter, or logical-device creation fails.
    pub fn request_runtime(&self, desc: &RuntimeDesc) -> Result<Runtime> {
        let compute_partition_split = resolve_compute_partition_split(
            self.inner.caps.compute_partition_split,
            desc.compute_partition_split,
        );
        let storage_binding_range = match desc.storage_binding_range {
            Some(bytes) => validate_storage_binding_range(
                bytes.get(),
                self.inner.caps.storage_binding_range,
                self.inner.caps.storage_binding_alignment,
            )?,
            None => self.inner.caps.storage_binding_range,
        };
        tracing::debug!(
            adapter_id = self.inner.info.id,
            "Creating device for adapter"
        );
        let backend = &self.inner.backend;
        let handle = backend
            .create_device(
                self.inner.info.id,
                crate::backend::DeviceCreateParams {
                    bindless_capacity: desc.bindless_capacity,
                    retained_memory_budget: desc.retained_memory_budget,
                },
            )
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
                bindless_resources: Mutex::new(HashMap::new()),
                frontend_contexts: Mutex::new(HashMap::new()),
            }),
        })
    }

    #[must_use]
    /// Stable adapter identifier within this instance.
    pub fn id(&self) -> u32 {
        self.inner.info.id
    }

    #[must_use]
    /// Adapter display name.
    pub fn name(&self) -> &str {
        &self.inner.info.name
    }

    #[must_use]
    /// Adapter device class.
    pub fn device_type(&self) -> DeviceType {
        self.inner.info.device_type
    }

    #[must_use]
    /// Adapter vendor name.
    pub fn vendor(&self) -> &str {
        &self.inner.info.vendor
    }
}

/// Effective storage binding range for a requested `bytes` against the
/// adapter `cap` and window-offset `alignment`.
///
/// Windows start half a range apart, so the range must be a multiple
/// of `2 * alignment` for every window step to satisfy the offset
/// alignment; there is no other minimum. A request above `cap` is
/// rounded down to that multiple (the caller reports the effective
/// value), never up past the cap.
///
/// # Errors
/// `bytes` is zero or not a multiple of `2 * alignment`, `alignment`
/// is zero, or `cap` rounds down to zero.
pub(super) fn validate_storage_binding_range(bytes: u64, cap: u64, alignment: u64) -> Result<u64> {
    let step = alignment
        .checked_mul(2)
        .filter(|step| *step != 0)
        .ok_or_else(|| {
            crate::error::NgpuError::Validation(format!(
                "storage_binding_alignment {alignment} is not a usable alignment"
            ))
        })?;
    if bytes == 0 || !bytes.is_multiple_of(step) {
        return Err(crate::error::NgpuError::Validation(format!(
            "storage_binding_range {bytes} must be a non-zero multiple of {step} \
             (twice the storage offset alignment {alignment})"
        )));
    }
    if bytes <= cap {
        return Ok(bytes);
    }
    let effective = cap - cap % step;
    if effective == 0 {
        return Err(crate::error::NgpuError::Validation(format!(
            "storage_binding_range cap {cap} is below one aligned step of {step} bytes"
        )));
    }
    Ok(effective)
}
