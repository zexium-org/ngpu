use super::env::{install_debug_layer_exception_handler, is_debug_mode};
use super::types;
use super::types::{Dx12State, LogicalDevice};
use super::{api_log, context, frame_table, process_shared, pso_cache, utils};
use crate::backend::DeviceHandle;
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub fn shared_backend(
    validation: crate::validation_env::Validation,
) -> anyhow::Result<Arc<Mutex<Box<dyn super::GpuBackendMut>>>> {
    let backend = Dx12Backend::with_validation(validation)?;
    Ok(Arc::new(Mutex::new(
        Box::new(backend) as Box<dyn super::GpuBackendMut>
    )))
}

pub struct Dx12Backend {
    pub(in crate::backend::dx12) state: Dx12State,
}

impl Dx12Backend {
    pub fn with_validation(validation: crate::validation_env::Validation) -> Result<Self> {
        tracing::info!("Initializing DX12 backend");

        api_log::init();

        let shared = process_shared::process_shared()?;
        install_debug_layer_exception_handler();
        if validation.contains(crate::validation_env::Validation::GPU_API) && !is_debug_mode() {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    target: "ngpu::validation",
                    "GPU API validation was requested but the D3D12 debug layer is off (release \
                     build or NGPU_DX12_NO_DEBUG); set NGPU_DX12_DEBUG=1 before the first DX12 \
                     instance to enable it"
                );
            });
        }

        let slang_compiler =
            crate::slang::SlangCompiler::new().context("Failed to create Slang compiler")?;

        let state = Dx12State {
            factory: shared.factory.clone(),
            allow_tearing: shared.allow_tearing,
            adapters: shared.adapters.clone(),
            devices: types::DeviceState {
                logical: HashMap::new(),
                next_handle: 1,
                owners: HashMap::new(),
            },
            contexts: types::ContextState {
                map: std::sync::Arc::new(std::sync::RwLock::new(HashMap::new())),
                next_id: 1,
                fences: std::sync::Arc::new(std::sync::RwLock::new(HashMap::new())),
            },
            resources: types::ResourceTables {
                buffers: std::sync::Arc::new(std::sync::RwLock::new(types::BufferTable::new())),
                shaders: std::sync::Arc::new(std::sync::RwLock::new(types::ShaderTable::new())),
                pipelines: std::sync::Arc::new(std::sync::RwLock::new(types::PipelineTable::new())),
                compute_pipelines: std::sync::Arc::new(std::sync::RwLock::new(
                    types::ComputePipelineTable::new(),
                )),
                rt_pipelines: std::sync::Arc::new(std::sync::RwLock::new(
                    types::RayTracingPipelineTable::new(),
                )),
                render_targets: std::sync::Arc::new(std::sync::RwLock::new(
                    types::RenderTargetTable::new(),
                )),
                surfaces: HashMap::new(),
                next_surface_handle: 1,
                textures: std::sync::Arc::new(std::sync::RwLock::new(types::TextureTable::new())),
                samplers: std::sync::Arc::new(std::sync::RwLock::new(types::SamplerTable::new())),
                accels: std::sync::Arc::new(std::sync::RwLock::new(types::AccelTable::new())),
            },
            slang_compiler,
            device_removed: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            validation,
        };

        Ok(Self { state })
    }

    /// Drains every context queue, then the device queue.
    pub(in crate::backend::dx12) fn wait_for_gpu(
        &self,
        device_handle: DeviceHandle,
        device: &LogicalDevice,
    ) -> Result<()> {
        context::wait_for_all_contexts_on_device(&self.state, device_handle)?;
        // Allocate the value so no later submission reuses a fence value
        // that has already completed.
        let fence_value = utils::signal_device_fence_allocated(device)?;
        utils::wait_for_fence_on_device(&device.fence, fence_value, Some(device))
    }
}

/// Serializes device create/destroy process-wide: the debug layer tracks objects
/// globally and concurrent teardown races there (observed access violation).
pub(in crate::backend) static DEVICE_LIFETIME_LOCK: std::sync::Mutex<()> =
    std::sync::Mutex::new(());

impl Dx12Backend {
    pub(in crate::backend::dx12) fn destroy_device_inner(&mut self, device_handle: DeviceHandle) {
        self.destroy_contexts_on_device(device_handle);
        let _lifetime = DEVICE_LIFETIME_LOCK.lock_unpoisoned();
        self.destroy_device_inner_locked(device_handle);
    }

    /// Context destroy takes `DEVICE_LIFETIME_LOCK` in its finish step,
    /// so this runs before that lock is held. Without it, backend drop
    /// left contexts (and their fence poller threads) behind.
    fn destroy_contexts_on_device(&mut self, device_handle: DeviceHandle) {
        let ctxs: Vec<_> = self
            .state
            .contexts
            .map
            .read_unpoisoned()
            .iter()
            .filter(|(_, sc_arc)| sc_arc.lock_unpoisoned().device == device_handle)
            .map(|(k, _)| *k)
            .collect();
        for ctx in ctxs {
            crate::backend::destroy_context_mut(self, ctx);
        }
    }

    fn destroy_device_inner_locked(&mut self, device_handle: DeviceHandle) {
        super::teardown_diag(format_args!("device destroy start device={device_handle}"));
        if api_log::enabled() {
            api_log::log_device_destroy(device_handle);
        }
        let Some(logical_device) = self.state.devices.logical.remove(&device_handle) else {
            return;
        };
        let safe_to_release = self.drain_device(device_handle, &logical_device);
        if let Some(owner) = self.state.devices.owners.remove(&device_handle) {
            self.state.contexts.fences.write_unpoisoned().remove(&owner);
        }
        save_pso_cache(&logical_device);
        super::teardown_diag(format_args!(
            "device resources clear start device={device_handle}"
        ));
        if safe_to_release {
            self.remove_device_resources(device_handle);
        } else {
            // The GPU never retired the last work and the device is not
            // removed: releasing would final-release in-flight resources.
            // Leak the device and its resource tables instead.
            tracing::error!(
                "device {device_handle} teardown wait failed; leaking device resources"
            );
            std::mem::forget(logical_device);
        }
        super::teardown_diag(format_args!("device destroy done device={device_handle}"));

        tracing::info!("Destroyed DX12 device {}", device_handle);
    }

    /// Returns whether every queue retired its last submit (or the
    /// device was removed), so resources may be released.
    fn drain_device(&self, device_handle: DeviceHandle, logical_device: &LogicalDevice) -> bool {
        super::teardown_diag(format_args!("device drain start device={device_handle}"));
        if let Err(e) = logical_device.submission_worker.flush() {
            tracing::error!("device {device_handle} worker flush failed: {e:#}");
        }
        super::teardown_diag(format_args!("device worker flushed device={device_handle}"));
        if let Err(e) = self.wait_for_gpu(device_handle, logical_device) {
            tracing::error!("device {device_handle} gpu wait failed: {e:#}");
        }
        super::teardown_diag(format_args!("device gpu wait done device={device_handle}"));
        let device_completed = unsafe { logical_device.fence.GetCompletedValue() };
        let device_retired = device_completed == u64::MAX
            || device_completed
                >= logical_device
                    .device_last_submitted_seq
                    .load(std::sync::atomic::Ordering::Relaxed);
        let safe_to_release =
            device_retired && context::contexts_retired_on_device(&self.state, device_handle);
        if !safe_to_release {
            super::teardown_diag(format_args!("device drain unsafe device={device_handle}"));
            return false;
        }
        let fences = self.state.contexts.fences.read_unpoisoned();
        logical_device.flush_deletion_queue(&fences);
        drop(fences);

        let legacy_frame_table = logical_device.legacy_frame_table.lock_unpoisoned().take();
        if let Some(ft) = legacy_frame_table {
            frame_table::destroy_context(&self.state, device_handle, &ft);
        }
        super::teardown_diag(format_args!("device drain done device={device_handle}"));
        true
    }

    fn remove_device_resources(&mut self, device_handle: DeviceHandle) {
        let resources = &mut self.state.resources;
        resources
            .buffers
            .write_unpoisoned()
            .entries
            .retain(|_, v| v.device_handle != device_handle);
        resources
            .shaders
            .write_unpoisoned()
            .entries
            .retain(|_, v| v.device_handle != device_handle);
        resources
            .pipelines
            .write_unpoisoned()
            .entries
            .retain(|_, v| v.device_handle != device_handle);
        resources
            .compute_pipelines
            .write_unpoisoned()
            .entries
            .retain(|_, v| v.device_handle != device_handle);
        resources
            .rt_pipelines
            .write_unpoisoned()
            .entries
            .retain(|_, v| v.device_handle != device_handle);
        resources
            .accels
            .write_unpoisoned()
            .entries
            .retain(|_, v| v.device_handle != device_handle);
        resources
            .render_targets
            .write_unpoisoned()
            .entries
            .retain(|_, v| v.device_handle != device_handle);
        resources
            .surfaces
            .retain(|_, v| v.device_handle != device_handle);
        resources
            .textures
            .write_unpoisoned()
            .entries
            .retain(|_, v| v.device_handle != device_handle);
        resources
            .samplers
            .write_unpoisoned()
            .entries
            .retain(|_, v| v.device_handle != device_handle);
    }
}

fn save_pso_cache(logical_device: &LogicalDevice) {
    let pso_cache = logical_device.pso_cache.read_unpoisoned();
    if !pso_cache.dirty {
        return;
    }
    let Some(cache_root) = dirs::cache_dir() else {
        return;
    };
    let path = cache_root
        .join("ngpu")
        .join(format!("dx12_pso_{}.bin", logical_device.adapter_id));
    let identity = pso_cache::PsoCacheIdentity {
        driver_version: pso_cache.driver_version,
        vendor_id: pso_cache.vendor_id,
        device_id: pso_cache.device_id,
    };
    if let Err(e) = pso_cache::save_maps(
        &path,
        identity,
        &pso_cache.graphics_blobs,
        &pso_cache.compute_blobs,
    ) {
        tracing::warn!(error = ?e, path = ?path, "failed to save DX12 PSO disk cache");
    }
}

impl Drop for Dx12Backend {
    fn drop(&mut self) {
        tracing::info!("Shutting down DX12 backend");

        let device_handles: Vec<_> = self.state.devices.logical.keys().copied().collect();
        super::teardown_diag(format_args!(
            "backend drop devices={}",
            device_handles.len()
        ));
        for handle in device_handles {
            self.destroy_device_inner(handle);
        }
        super::teardown_diag(format_args!("backend drop done"));
    }
}
