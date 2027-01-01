use super::capabilities::RuntimeCapabilities;
use super::device::{DeviceInner, Runtime, next_bindless_device_id};
use super::instance::{AdapterInfo, MIN_STORAGE_BINDING_RANGE, RuntimeDescriptor};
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
                bindless_device_id: next_bindless_device_id(),
                bindless_leases: Mutex::new(HashMap::new()),
                bindless_resources: Mutex::new(HashMap::new()),
                frontend_contexts: Mutex::new(HashMap::new()),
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
