//! DirectX 12 backend (Feature Level 12.0+, Slang to DXIL SM 6.6).
//!
//! `NGPU_DX12_TRACE=1` enables the debug layer plus barrier/dispatch stage
//! markers and info-queue drains (debug builds drain the info queue after
//! command-list close, execute, and fence waits even without it, printing
//! only actual debug-layer messages and device-removed reasons);
//! `NGPU_DX12_FORCE_WARP=1` forces the WARP software rasterizer (headless CI);
//! `NGPU_DX12_DISABLE_RESERVED_BUFFERS=1` uses committed resources instead of
//! reserved/tiled buffers. Contexts own COMPUTE queues; graphics and present run
//! on the device DIRECT queue.

mod api_log;
mod barriers;
mod buffer;
mod cast;
mod compute;
mod context;
mod diagnostic;
mod tiles;
pub use diagnostic::log_warp_module_path_once;
mod accel;
mod device;
mod frame_table;
mod host_wait;
mod pending_submit;
mod pipeline;
mod process_shared;
mod pso_cache;
mod render_commands;
mod render_target;
mod rt_pipeline;
mod sampler;
mod shader;
mod staging;
mod submit_session;
mod surface;
mod texture;
mod texture_heap;
mod types;
mod utils;

use crate::sync::{MutexExt, RwLockExt};
use types::{Dx12State, LogicalDevice};

use super::{
    AccelerationStructureHandle, BackendType, BufferHandle, BufferKind, ComputePipelineHandle,
    ContextHandle, DeviceHandle, FrameToken, GpuBackendGraphicsMut, GpuBackendMut, GpuCommand,
    GraphCommand, PipelineHandle, RayTracingPipelineHandle, RenderCommand, RenderTargetHandle,
    SamplerHandle, ShaderHandle, SubmitSync, SurfaceHandle, SwapchainImageHandle, TextureFlags,
    TextureFormat, TextureHandle, TextureKind,
};
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub const WARP_ADAPTER_ID: u32 = u32::MAX;

pub fn env_force_warp() -> bool {
    std::env::var("NGPU_DX12_FORCE_WARP").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Always the queue-agnostic tag: queue-specific layouts are illegal as
/// `LayoutBefore` on the other queue type and fail layout tracking.
pub const fn storage_uav_layout(
    _on_direct_queue: bool,
) -> windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT {
    windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
}

pub const fn shader_resource_layout(
    _on_direct_queue: bool,
) -> windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT {
    windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
}

/// Maps legacy queue-specific tags in `last_layout` to queue-agnostic ones.
pub const fn texture_layout_for_command_list(
    stored: windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT,
    _on_direct_queue: bool,
) -> windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    };
    match stored {
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS => {
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
        }
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE
        | D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE => {
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
        }
        _ => stored,
    }
}

fn env_allow_warp() -> bool {
    env_force_warp()
}

/// `NGPU_DX12_DISABLE_RESERVED_BUFFERS=1`: committed allocations instead of tile
/// heaps; capabilities then report `BufferResizeCost::Copy`.
pub fn env_disable_reserved_buffers() -> bool {
    std::env::var("NGPU_DX12_DISABLE_RESERVED_BUFFERS")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes"))
}

/// Catches the debug layer's SEH exception 0x87D so its message surfaces via the
/// info queue instead of terminating the process (exit 2173).
pub(super) fn install_debug_layer_exception_handler() {
    const D3D12_DEBUG_LAYER_EXCEPTION: u32 = 0x87D;

    static HANDLER_INIT: std::sync::Once = std::sync::Once::new();
    HANDLER_INIT.call_once(|| {
        unsafe extern "system" {
            fn SetUnhandledExceptionFilter(
                filter: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
            ) -> Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>;
        }

        unsafe extern "system" fn d3d12_exception_filter(info: *mut std::ffi::c_void) -> i32 {
            #[repr(C)]
            struct ExceptionRecord {
                exception_code: u32,
                _rest: [usize; 5],
            }
            #[repr(C)]
            struct ExceptionPointers {
                exception_record: *mut ExceptionRecord,
                _context_record: *mut std::ffi::c_void,
            }
            let ptrs = info as *const ExceptionPointers;
            let code = unsafe {
                if !ptrs.is_null() && !(*ptrs).exception_record.is_null() {
                    (*(*ptrs).exception_record).exception_code
                } else {
                    0
                }
            };
            if code == D3D12_DEBUG_LAYER_EXCEPTION {
                -1
            } else {
                0
            }
        }
        unsafe {
            SetUnhandledExceptionFilter(Some(d3d12_exception_filter));
        }
    });
}

pub(super) fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

pub(super) fn rt_trace_enabled() -> bool {
    env_flag("NGPU_DX12_RT_TRACE")
}

/// General DX12 stage tracing; the RT trace implies it.
pub(super) fn dx12_trace_enabled() -> bool {
    env_flag("NGPU_DX12_TRACE") || rt_trace_enabled()
}

/// `NGPU_DX12_DEBUG=1`/`NGPU_DX12_TRACE=1`/`NGPU_DX12_RT_TRACE=1` override
/// `NGPU_DX12_NO_DEBUG=1`; otherwise debug builds only.
pub fn is_debug_mode() -> bool {
    if env_flag("NGPU_DX12_DEBUG") || dx12_trace_enabled() {
        return true;
    }
    !env_flag("NGPU_DX12_NO_DEBUG") && cfg!(debug_assertions)
}

pub(super) fn gbv_enabled() -> bool {
    (env_flag("NGPU_DX12_GBV") || rt_trace_enabled()) && !env_flag("NGPU_DX12_NO_GBV")
}

/// Process-wide device create/drop counters for diagnosing concurrent
/// `D3D12CreateDevice` failures (e.g. `DXGI_ERROR_INVALID_CALL` under WARP
/// with many parallel test devices). Diagnostics only: printed in debug
/// mode, no behaviour change.
static DEVICE_CREATE_ATTEMPTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DEVICE_CREATE_SUCCESSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LIVE_LOGICAL_DEVICES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn device_diag_counts() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        DEVICE_CREATE_ATTEMPTS.load(Relaxed),
        DEVICE_CREATE_SUCCESSES.load(Relaxed),
        LIVE_LOGICAL_DEVICES.load(Relaxed),
    )
}

pub(super) fn device_diag_attempt(
    adapter_id: u32,
    adapter_name: &str,
    vendor_id: u32,
    device_id: u32,
    warp: bool,
) -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    let attempt = DEVICE_CREATE_ATTEMPTS.fetch_add(1, Relaxed) + 1;
    if is_debug_mode() {
        let (_, successes, live) = device_diag_counts();
        eprintln!(
            "[ngpu dx12] device create attempt={attempt} thread={:?} adapter_id={adapter_id} \
             adapter={adapter_name:?} vendor=0x{vendor_id:04x} device=0x{device_id:04x} \
             warp={warp} debug={} dred={} gbv={} successes={successes} live={live}",
            std::thread::current().id(),
            is_debug_mode(),
            env_enable_dred(),
            gbv_enabled(),
        );
    }
    attempt
}

pub(super) fn device_diag_created(attempt: u64, adapter_id: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    DEVICE_CREATE_SUCCESSES.fetch_add(1, Relaxed);
    let live = LIVE_LOGICAL_DEVICES.fetch_add(1, Relaxed) + 1;
    if is_debug_mode() {
        eprintln!(
            "[ngpu dx12] device create ok attempt={attempt} thread={:?} \
             adapter_id={adapter_id} live={live}",
            std::thread::current().id(),
        );
    }
}

pub(super) fn device_diag_failed(attempt: u64, adapter_id: u32, error: &str) {
    if is_debug_mode() {
        let (_, successes, live) = device_diag_counts();
        eprintln!(
            "[ngpu dx12] device create FAILED attempt={attempt} thread={:?} \
             adapter_id={adapter_id} successes={successes} live={live} error={error}",
            std::thread::current().id(),
        );
    }
}

/// Called from `LogicalDevice::drop`, i.e. when the last `Arc` clone goes
/// away and the COM device is about to be released, which can happen
/// outside `DEVICE_LIFETIME_LOCK`.
pub(super) fn device_diag_dropped(adapter_id: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let live = LIVE_LOGICAL_DEVICES.fetch_sub(1, Relaxed).saturating_sub(1);
    if is_debug_mode() {
        eprintln!(
            "[ngpu dx12] logical device dropped thread={:?} adapter_id={adapter_id} live={live}",
            std::thread::current().id(),
        );
    }
}

pub fn env_enable_dred() -> bool {
    if std::env::var("NGPU_DX12_NO_DRED").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        return false;
    }
    is_debug_mode()
        || std::env::var("NGPU_DX12_DRED").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Each instance owns independent `Dx12State`; DXGI factory/adapters are process-wide.
pub fn shared_backend(
    validation: crate::validation_env::Validation,
) -> anyhow::Result<Arc<Mutex<Box<dyn super::GpuBackendMut>>>> {
    let backend = Dx12Backend::with_validation(validation)?;
    Ok(Arc::new(Mutex::new(
        Box::new(backend) as Box<dyn super::GpuBackendMut>
    )))
}

pub struct Dx12Backend {
    state: Dx12State,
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
    fn wait_for_gpu(&self, device_handle: DeviceHandle, device: &LogicalDevice) -> Result<()> {
        context::wait_for_all_contexts_on_device(&self.state, device_handle);
        let fence_value = device
            .timeline_next
            .load(std::sync::atomic::Ordering::Relaxed);
        unsafe { device.command_queue.Signal(&device.fence, fence_value) }
            .context("Failed to signal fence")?;
        utils::wait_for_fence_on_device(&device.fence, fence_value, Some(device))
    }
}

/// Serializes device create/destroy process-wide: the debug layer tracks objects
/// globally and concurrent teardown races there (observed access violation).
pub(super) static DEVICE_LIFETIME_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

impl Dx12Backend {
    fn destroy_device_inner(&mut self, device_handle: DeviceHandle) {
        let _lifetime = DEVICE_LIFETIME_LOCK.lock_unpoisoned();
        self.destroy_device_inner_locked(device_handle);
    }

    fn destroy_device_inner_locked(&mut self, device_handle: DeviceHandle) {
        if api_log::enabled() {
            api_log::log_device_destroy(device_handle);
        }
        let Some(logical_device) = self.state.devices.logical.remove(&device_handle) else {
            return;
        };
        if let Some(owner) = self.state.devices.owners.remove(&device_handle) {
            self.state.contexts.fences.write_unpoisoned().remove(&owner);
        }
        self.drain_device(device_handle, &logical_device);
        save_pso_cache(&logical_device);
        self.remove_device_resources(device_handle);

        tracing::info!("Destroyed DX12 device {}", device_handle);
    }

    fn drain_device(&self, device_handle: DeviceHandle, logical_device: &LogicalDevice) {
        let _ = logical_device.submission_worker.flush();
        let _ = self.wait_for_gpu(device_handle, logical_device);
        logical_device
            .timeline_next
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let fences = self.state.contexts.fences.read_unpoisoned();
        logical_device.flush_deletion_queue(&fences);
        drop(fences);

        let legacy_frame_table = logical_device.legacy_frame_table.lock_unpoisoned().take();
        if let Some(ft) = legacy_frame_table {
            frame_table::destroy_context(&self.state, device_handle, &ft);
        }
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

        let _lifetime = DEVICE_LIFETIME_LOCK.lock_unpoisoned();
        let device_handles: Vec<_> = self.state.devices.logical.keys().copied().collect();
        for handle in device_handles {
            self.destroy_device_inner_locked(handle);
        }
    }
}

impl crate::backend::GpuBackendTimelineWait for Dx12Backend {
    fn take_timeline_submission_epoch_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<crate::backend::submission_worker::SubmissionEpochWait>> {
        if self.gpu_progress(ctx) >= value {
            return Ok(None);
        }
        let device_handle = context::context_device(&self.state, ctx)?;
        let Some(ld) = self.state.devices.logical.get(&device_handle) else {
            return Ok(None);
        };
        let horizon = crate::backend::submission_worker::submission_horizon(&ld.timeline_next);
        if value == 0 || value > horizon {
            return Ok(None);
        }
        Ok(Some(
            crate::backend::submission_worker::SubmissionEpochWait::new(
                std::sync::Arc::clone(&ld.submission_worker),
                value,
                horizon,
            ),
        ))
    }

    fn take_timeline_blocking_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<Box<dyn crate::backend::TimelineBlockingWait>>> {
        if self.gpu_progress(ctx) >= value {
            return Ok(None);
        }
        let fence = self
            .state
            .contexts
            .fences
            .read_unpoisoned()
            .get(&ctx)
            .context("Invalid context handle")?
            .1
            .clone();
        let device_handle = context::context_device(&self.state, ctx)?;
        let device = self
            .state
            .devices
            .logical
            .get(&device_handle)
            .map(|ld| ld.device.clone());
        Ok(Some(Box::new(Dx12TimelineBlockingWait {
            fence,
            value,
            device,
        })))
    }

    fn finish_timeline_wait(
        &mut self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()> {
        let device_handle = self.context_device(ctx)?;
        if let Some(ld) = self.state.devices.logical.get(&device_handle) {
            ld.submission_worker.flush()?;
        }
        let fence = self
            .state
            .contexts
            .fences
            .read_unpoisoned()
            .get(&ctx)
            .context("Invalid context handle")?
            .1
            .clone();
        let completed = unsafe { fence.GetCompletedValue() };
        if completed == u64::MAX {
            if let Some(ld) = self.state.devices.logical.get(&device_handle) {
                diagnostic::first_touch_device_removed(
                    &ld.device,
                    &self.state.device_removed,
                    "dx12::finish_timeline_wait",
                    value,
                    completed,
                );
                let reason = unsafe { ld.device.GetDeviceRemovedReason() };
                anyhow::bail!("GPU device removed (TDR): {reason:?}");
            }
            anyhow::bail!("GPU device removed (TDR)");
        }
        if let Some(ld) = self.state.devices.logical.get(&device_handle) {
            compute::dump_info_queue(&ld.device, &format!("finish timeline wait {value}"));
        }
        let drain_to = value.min(completed);
        if let Some(ld) = self.state.devices.logical.get(&device_handle) {
            let context_arc = self.state.contexts.map.read_unpoisoned().get(&ctx).cloned();
            if let Some(sc_arc) = context_arc {
                let mut sc = sc_arc.lock_unpoisoned();
                context::drain_context_deletion_queue_up_to(ld, &mut sc, drain_to);
                context::drain_pending_gpu_profiles_up_to(ld, &mut sc, completed);
            }
            ld.process_deletion_queue_up_to(&self.state.contexts.fences);
            let descriptors_arc = std::sync::Arc::clone(&ld.descriptors);
            let fences = self.state.contexts.fences.read_unpoisoned();
            descriptors_arc
                .lock_unpoisoned()
                .drain_ready_slot_reclamations(&fences);
        }
        Ok(())
    }
}

impl crate::backend::GpuBackendPresentSplit for Dx12Backend {
    fn take_present_gpu_work(
        &mut self,
        frame: FrameToken,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<Box<dyn crate::backend::PresentGpuWork>> {
        surface::prepare_present_work(&mut self.state, frame, submit_tv)
    }

    fn finish_present(
        &mut self,
        finish: crate::backend::PresentFinishState,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<crate::timeline::TimelineValue> {
        surface::finish_present(&mut self.state, &finish, submit_tv)
    }
}

impl GpuBackendMut for Dx12Backend {
    #[cfg(test)]
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn backend_type(&self) -> BackendType {
        BackendType::Dx12
    }

    fn validation(&self) -> crate::validation_env::Validation {
        self.state.validation
    }

    fn compute_shader_target(&self) -> Option<crate::slang::ShaderTarget> {
        Some(crate::slang::ShaderTarget::Dxil)
    }

    fn seed_compute_stage(
        &mut self,
        shader: ShaderHandle,
        bytecode: &[u8],
        reflection: crate::slang::ShaderReflection,
    ) -> Result<()> {
        shader::seed_compute_stage(&self.state, shader, bytecode, reflection)
    }

    fn enumerate_adapters(&self) -> Vec<super::AdapterInfo> {
        device::enumerate(&self.state.adapters)
    }

    fn adapter_capabilities(&self, adapter_id: u32) -> crate::runtime::RuntimeCapabilities {
        device::adapter_capabilities(&self.state.adapters, adapter_id)
    }

    fn create_device(&mut self, adapter_id: u32) -> Result<DeviceHandle> {
        let _lifetime = DEVICE_LIFETIME_LOCK.lock_unpoisoned();
        device::create(&mut self.state, adapter_id)
    }

    fn destroy_device(&mut self, device_handle: DeviceHandle) {
        let ctxs: Vec<ContextHandle> = self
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
        self.state.slang_compiler.flush_disk_cache();
        self.destroy_device_inner(device_handle);
    }

    fn device_wait_idle(&mut self, device_handle: DeviceHandle) -> Result<()> {
        let logical_device = self
            .state
            .devices
            .logical
            .get(&device_handle)
            .context("Invalid device handle")?
            .clone();
        self.wait_for_gpu(device_handle, &logical_device)
    }

    fn create_context(&mut self, device: DeviceHandle) -> Result<ContextHandle> {
        context::create(&mut self.state, device)
    }

    fn detach_context_for_destroy(
        &mut self,
        ctx: ContextHandle,
    ) -> Option<Box<dyn crate::backend::ContextDestroyHandle>> {
        context::detach_for_destroy(&self.state, ctx)
            .map(|work| Box::new(work) as Box<dyn crate::backend::ContextDestroyHandle>)
    }

    fn clone_context_deletion_flush(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn crate::backend::ContextDeferredDeletionFlush>> {
        let device_handle = self.context_device(ctx).ok()?;
        Some(std::sync::Arc::new(Dx12ContextDeferredDeletionFlush {
            ctx,
            sc: std::sync::Arc::clone(self.state.contexts.map.read_unpoisoned().get(&ctx)?),
            ld: std::sync::Arc::clone(self.state.devices.logical.get(&device_handle)?),
            context_fences: std::sync::Arc::clone(&self.state.contexts.fences),
        }))
    }

    fn clone_context_gpu_progress(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn crate::backend::ContextGpuProgress>> {
        self.state.contexts.map.read_unpoisoned().get(&ctx)?;
        Some(std::sync::Arc::new(Dx12ContextGpuProgress {
            ctx,
            context_fences: std::sync::Arc::clone(&self.state.contexts.fences),
        }))
    }

    fn clone_context_reclamation_scope(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<dyn crate::backend::ContextReclamationScope> {
        if let Some(sc) = self.state.contexts.map.read_unpoisoned().get(&ctx) {
            return std::sync::Arc::new(Dx12ContextReclamationScope {
                sc: std::sync::Arc::clone(sc),
            });
        }
        std::sync::Arc::new(crate::backend::NoOpReclamationScope)
    }

    fn context_device(&self, ctx: ContextHandle) -> Result<DeviceHandle> {
        context::context_device(&self.state, ctx)
    }

    fn is_device_valid(&self, device: DeviceHandle) -> bool {
        self.state.devices.logical.contains_key(&device)
    }

    fn is_device_lost(&self, _device: DeviceHandle) -> bool {
        self.state
            .device_removed
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    fn query_video_memory(&self, device: DeviceHandle) -> Option<crate::backend::VideoMemoryInfo> {
        use windows::Win32::Graphics::Dxgi::{
            DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
            DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3,
        };
        use windows::core::Interface;

        let ld = self.state.devices.logical.get(&device)?;
        let adapter = self
            .state
            .adapters
            .iter()
            .find(|a| a.adapter_id == ld.adapter_id)
            .map(|a| &a.adapter)?;
        let adapter3: IDXGIAdapter3 = adapter.cast().ok()?;

        let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        unsafe {
            adapter3
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &raw mut local)
                .ok()?;
        }
        let mut non_local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let non_local_ok = unsafe {
            adapter3
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &raw mut non_local)
                .is_ok()
        };

        Some(crate::backend::VideoMemoryInfo {
            local_current_bytes: local.CurrentUsage,
            local_budget_bytes: local.Budget,
            non_local_current_bytes: if non_local_ok {
                non_local.CurrentUsage
            } else {
                0
            },
            non_local_budget_bytes: if non_local_ok { non_local.Budget } else { 0 },
        })
    }

    fn create_buffer(
        &mut self,
        device_handle: DeviceHandle,
        size: u64,
        access: BufferKind,
        element_stride: Option<u32>,
        flags: crate::types::BufferFlags,
    ) -> Result<BufferHandle> {
        buffer::create(
            &self.state,
            device_handle,
            size,
            size,
            access,
            element_stride,
            flags,
        )
    }

    fn destroy_buffer(&mut self, buffer_handle: BufferHandle) {
        buffer::destroy(&self.state, buffer_handle);
    }

    fn write_buffer(
        &mut self,
        buffer_handle: BufferHandle,
        offset: u64,
        data: &[u8],
    ) -> Result<()> {
        buffer::write(&self.state, buffer_handle, offset, data)
    }

    fn buffer_bindless_index(&self, buffer_handle: BufferHandle) -> Option<u32> {
        buffer::bindless_index(&self.state, buffer_handle)
    }

    fn buffer_bindless_srv_index(&self, buffer_handle: BufferHandle) -> Option<u32> {
        buffer::bindless_srv_index(&self.state, buffer_handle)
    }

    fn alloc_readback_buffer(&mut self, device: DeviceHandle, size: u64) -> Result<BufferHandle> {
        buffer::alloc_readback_buffer(&self.state, device, size)
    }

    fn read_readback_buffer(&self, buffer: BufferHandle, output: &mut [u8]) -> Result<()> {
        buffer::read_readback_buffer(
            &self.state.resources.buffers.read_unpoisoned().entries,
            buffer,
            output,
        )
    }

    fn free_readback_buffer(&mut self, buffer: BufferHandle) {
        buffer::destroy(&self.state, buffer);
    }

    fn query_texture_copy_footprint(
        &self,
        device: DeviceHandle,
        width: u32,
        height: u32,
        format: crate::types::TextureFormat,
    ) -> Result<crate::backend::TextureCopyFootprint> {
        texture::query_texture_copy_footprint(&self.state, device, width, height, format)
    }

    fn alloc_texture_readback_staging(
        &mut self,
        device: DeviceHandle,
        layout: crate::backend::TextureCopyFootprint,
    ) -> Result<BufferHandle> {
        buffer::alloc_texture_readback_staging(&self.state, device, layout)
    }

    fn read_texture_readback_staging(
        &self,
        buffer: BufferHandle,
        layout: crate::backend::TextureCopyFootprint,
        output: &mut [u8],
    ) -> Result<()> {
        buffer::read_texture_readback_staging(
            &self.state.resources.buffers.read_unpoisoned().entries,
            buffer,
            layout,
            output,
        )
    }

    fn create_shader_with_paths(
        &mut self,
        device_handle: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
    ) -> Result<ShaderHandle> {
        self.create_shader_with_checks(
            device_handle,
            slang_source,
            search_paths,
            defines,
            optimization_level,
            vec![],
        )
    }

    fn create_shader_with_checks(
        &mut self,
        device_handle: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
        layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    ) -> Result<ShaderHandle> {
        shader::create_with_checks(
            &self.state,
            crate::backend::shared::ShaderDesc::new(
                device_handle,
                slang_source,
                search_paths,
                defines,
                optimization_level,
            )
            .with_layout_checks(layout_checks),
        )
    }

    fn destroy_shader(&mut self, shader_handle: ShaderHandle) {
        shader::destroy(&self.state, shader_handle);
    }

    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue {
        self.state
            .contexts
            .fences
            .read_unpoisoned()
            .get(&ctx)
            .map_or(0, |(_, fence, _)| unsafe { fence.GetCompletedValue() })
    }

    fn poll_signals(
        &mut self,
        ctx: ContextHandle,
        progress: crate::timeline::TimelineValue,
    ) -> Vec<crate::signal::QueuedSignal> {
        let Ok(device_handle) = self.context_device(ctx) else {
            return Vec::new();
        };
        let signal_queue = self
            .state
            .contexts
            .map
            .read_unpoisoned()
            .get(&ctx)
            .map(|sc_arc| std::sync::Arc::clone(&sc_arc.lock_unpoisoned().signal_queue));
        let Some(signal_queue) = signal_queue else {
            return Vec::new();
        };
        for surface in self.state.resources.surfaces.values_mut() {
            if surface.device_handle != device_handle {
                continue;
            }
            surface.pending_swapchain_returns.retain(|&(idx, tv)| {
                if progress >= tv {
                    signal_queue
                        .push(crate::signal::Signal::SwapchainReturned { image_index: idx });
                    surface.pending_acquire_count = surface.pending_acquire_count.saturating_sub(1);
                    false
                } else {
                    true
                }
            });
        }
        crate::signal::drain_all_queued_signals(&signal_queue)
    }

    fn submit_standalone(
        &mut self,
        ctx: ContextHandle,
        commands: &[GpuCommand],
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        compute::submit(&self.state, ctx, commands, sync)
    }

    fn submit_graph(
        &mut self,
        ctx: ContextHandle,
        commands: &[GraphCommand],
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        compute::submit_graph(&self.state, ctx, commands, sync)
    }

    fn import_external_texture(
        &mut self,
        device_handle: DeviceHandle,
        desc: &crate::types::ExternalTextureDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        texture::import_external(&self.state, device_handle, desc)
    }

    fn create_texture(
        &mut self,
        device_handle: DeviceHandle,
        extent: crate::backend::TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle> {
        texture::create(&self.state, device_handle, extent, format, access, flags)
    }

    fn write_texture_region(
        &mut self,
        texture_handle: TextureHandle,
        region: crate::backend::TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        texture::write_region(&self.state, texture_handle, region, data)
    }

    fn destroy_texture(&mut self, texture_handle: TextureHandle) {
        texture::destroy(&self.state, texture_handle);
    }

    fn texture_bindless_index(&self, texture_handle: TextureHandle, mip_level: u32) -> Option<u32> {
        texture::bindless_index(&self.state, texture_handle, mip_level)
    }

    fn texture_bindless_sampled_index(&self, texture_handle: TextureHandle) -> Option<u32> {
        texture::bindless_sampled_index(&self.state, texture_handle)
    }

    fn create_sampler(
        &mut self,
        device_handle: DeviceHandle,
        desc: &crate::types::SamplerDesc,
    ) -> Result<SamplerHandle> {
        sampler::create(&self.state, device_handle, desc)
    }

    fn destroy_sampler(&mut self, sampler_handle: SamplerHandle) {
        sampler::destroy(&self.state, sampler_handle);
    }

    fn sampler_bindless_index(&self, sampler_handle: SamplerHandle) -> Option<u32> {
        sampler::bindless_index(&self.state, sampler_handle)
    }

    fn create_acceleration_structure(
        &mut self,
        device: DeviceHandle,
        desc: &crate::backend::GpuAccelCreate,
    ) -> Result<AccelerationStructureHandle> {
        accel::create(&self.state, device, desc)
    }

    fn destroy_acceleration_structure(&mut self, accel: AccelerationStructureHandle) {
        accel::destroy(&self.state, accel);
    }

    fn accel_bindless_index(&self, accel: AccelerationStructureHandle) -> Option<u32> {
        accel::bindless_index(&self.state, accel)
    }

    fn create_compute_pipeline(
        &mut self,
        device_handle: DeviceHandle,
        compute_shader: ShaderHandle,
        debug_name: Option<&str>,
    ) -> Result<ComputePipelineHandle> {
        let handle = compute::create(&self.state, device_handle, compute_shader, debug_name)?;

        let (cats, slot_kinds, strides) = self
            .state
            .resources
            .shaders
            .read_unpoisoned()
            .entries
            .get(&compute_shader)
            .and_then(|s| s.reflection.as_ref())
            .map_or_default(|r| {
                (
                    r.push_constant_categories.clone(),
                    r.push_constant_slot_kinds.clone(),
                    r.binding_element_strides.clone(),
                )
            });

        {
            let mut compute_pipelines_write =
                self.state.resources.compute_pipelines.write_unpoisoned();
            if let Some(ps) = compute_pipelines_write.entries.get_mut(&handle) {
                ps.push_constant_categories = cats;
                ps.push_constant_slot_kinds = slot_kinds;
                ps.binding_element_strides = strides;
            }
        }
        Ok(handle)
    }

    fn destroy_compute_pipeline(&mut self, pipeline_handle: ComputePipelineHandle) {
        compute::destroy(&self.state, pipeline_handle);
    }

    fn create_ray_tracing_pipeline(
        &mut self,
        device_handle: DeviceHandle,
        desc: crate::backend::GpuRayTracingPipelineDesc,
        debug_name: Option<&str>,
    ) -> Result<RayTracingPipelineHandle> {
        let handle = rt_pipeline::create(
            &self.state,
            device_handle,
            desc.raygen,
            desc.miss,
            desc.closest_hit,
            debug_name,
        )?;
        let (cats, slot_kinds, strides) = self
            .state
            .resources
            .shaders
            .read_unpoisoned()
            .entries
            .get(&desc.raygen)
            .and_then(|s| s.reflection.as_ref())
            .map_or_default(|r| {
                (
                    r.push_constant_categories.clone(),
                    r.push_constant_slot_kinds.clone(),
                    r.binding_element_strides.clone(),
                )
            });
        {
            let mut rt_write = self.state.resources.rt_pipelines.write_unpoisoned();
            if let Some(ps) = rt_write.entries.get_mut(&handle) {
                ps.push_constant_categories = cats;
                ps.push_constant_slot_kinds = slot_kinds;
                ps.binding_element_strides = strides;
            }
        }
        Ok(handle)
    }

    fn destroy_ray_tracing_pipeline(&mut self, pipeline_handle: RayTracingPipelineHandle) {
        rt_pipeline::destroy(&self.state, pipeline_handle);
    }

    fn reset_buffer_heaps(&mut self, device_handle: DeviceHandle) {
        for sc_arc in self.state.contexts.map.read_unpoisoned().values() {
            let mut sc = sc_arc.lock_unpoisoned();
            if sc.device == device_handle {
                sc.staging_belt.trim();
            }
        }
    }

    fn available_bindless_slots(
        &self,
        device_handle: DeviceHandle,
        category: crate::types::ResourceCategory,
    ) -> u32 {
        self.state
            .devices
            .logical
            .get(&device_handle)
            .map_or(0, |ld| ld.resource_registry.available_slots(category))
    }

    fn max_bindless_slots_per_category(
        &self,
        _device_handle: DeviceHandle,
        category: crate::types::ResourceCategory,
    ) -> u32 {
        types::ResourceRegistry::max_slots(category)
    }

    fn deferred_deletion_pending_count(&self, ctx: ContextHandle) -> usize {
        self.state
            .contexts
            .map
            .read_unpoisoned()
            .get(&ctx)
            .map_or(0, |sc| sc.lock_unpoisoned().deletion_queue.pending_len())
    }

    fn device_deferred_deletion_pending_count(&self, device: DeviceHandle) -> usize {
        self.state
            .devices
            .logical
            .get(&device)
            .map_or(0, |ld| ld.deletion_queue.lock_unpoisoned().pending_len())
    }
}

impl GpuBackendGraphicsMut for Dx12Backend {
    fn create_pipeline(
        &mut self,
        device_handle: DeviceHandle,
        vertex_shader: ShaderHandle,
        fragment_shader: ShaderHandle,
        raster: &crate::backend::shared::PipelineDesc<'_>,
    ) -> Result<PipelineHandle> {
        let desc = crate::backend::shared::GraphicsPipelineCreateDesc {
            device_handle,
            vertex_shader,
            fragment_shader,
            raster,
        };
        if raster.depth_stencil.is_some() {
            pipeline::create_with_depth(&self.state, &desc)
        } else {
            pipeline::create(&self.state, &desc)
        }
    }
    fn destroy_pipeline(&mut self, pipeline_handle: PipelineHandle) {
        pipeline::destroy(&self.state, pipeline_handle);
    }
    fn create_render_target_with_depth(
        &mut self,
        device_handle: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle> {
        render_target::create_with_depth(&self.state, device_handle, spec)
    }
    fn render_target_texture(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle> {
        let index = usize::try_from(index).ok()?;
        self.state
            .resources
            .render_targets
            .read_unpoisoned()
            .entries
            .get(&target)?
            .colors
            .get(index)
            .copied()
    }
    fn destroy_render_target(&mut self, target: RenderTargetHandle) {
        render_target::destroy(&self.state, target);
    }
    fn render_to_target(
        &mut self,
        device_handle: DeviceHandle,
        target: RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        commands: &[RenderCommand],
    ) -> Result<()> {
        render_target::render(&self.state, device_handle, target, colors, commands)
    }
    fn create_surface(
        &mut self,
        device_handle: DeviceHandle,
        window: &dyn raw_window_handle::HasWindowHandle,
        display: &dyn raw_window_handle::HasDisplayHandle,
        config: &crate::types::SurfaceConfig,
    ) -> Result<SurfaceHandle> {
        surface::create(&mut self.state, device_handle, window, display, config)
    }
    fn destroy_surface(&mut self, surface_handle: SurfaceHandle) {
        surface::destroy(&mut self.state, surface_handle);
    }
    fn surface_resize(
        &mut self,
        surface_handle: SurfaceHandle,
        width: u32,
        height: u32,
    ) -> Result<()> {
        surface::resize(&mut self.state, surface_handle, width, height)
    }
    fn surface_size(&self, surface_handle: SurfaceHandle) -> (u32, u32) {
        surface::size(&self.state, surface_handle)
    }
    fn surface_format(&self, surface_handle: SurfaceHandle) -> TextureFormat {
        surface::format(&self.state, surface_handle)
    }
    fn surface_capabilities(
        &self,
        surface_handle: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities> {
        surface::capabilities(&self.state, surface_handle)
    }
    fn surface_set_present_mode(
        &mut self,
        surface_handle: SurfaceHandle,
        mode: crate::types::PresentMode,
    ) -> Result<()> {
        surface::set_present_mode(&mut self.state, surface_handle, mode)
    }
    fn begin_frame(
        &mut self,
        surface_handle: SurfaceHandle,
        ctx: ContextHandle,
    ) -> Result<(FrameToken, TextureHandle)> {
        let (image, present_slot) = surface::acquire(&mut self.state, surface_handle, ctx)?;
        let tex = surface::frame_texture(&self.state, surface_handle)
            .context("begin_frame: surface frame texture unavailable")?;
        Ok((
            FrameToken {
                surface: surface_handle,
                image,
                context: ctx,
                frame_slot: u32::try_from(image)?,
                present_slot,
            },
            tex,
        ))
    }
    fn submit_frame(&mut self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue> {
        surface::submit_frame(&mut self.state, frame)
    }
    fn create_mesh_pipeline(
        &mut self,
        device_handle: DeviceHandle,
        desc: crate::backend::GpuMeshPipelineDesc,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        depth_stencil: Option<&crate::types::DepthStencilState>,
        debug_name: Option<&str>,
    ) -> Result<PipelineHandle> {
        pipeline::create_mesh(
            &self.state,
            device_handle,
            desc.mesh,
            desc.fragment,
            desc.amplification,
            raster,
            depth_stencil,
            debug_name,
        )
    }
    fn set_shader_stage_slot_remap(
        &mut self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
        remap: std::collections::HashMap<String, u32>,
    ) {
        if let Some(s) = self
            .state
            .resources
            .shaders
            .write_unpoisoned()
            .entries
            .get_mut(&shader)
        {
            s.stage_slot_remaps.insert(stage, remap);
        }
    }
    fn compile_shader_stage(
        &mut self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Result<()> {
        let _ = shader::ensure_stage_compiled(&self.state, shader, stage)?;
        Ok(())
    }
    fn shader_stage_interface(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Option<crate::slang::graphics_link::StageInterface> {
        let shaders = self.state.resources.shaders.read_unpoisoned();
        let reflection = shaders.entries.get(&shader)?.reflection.as_ref()?;
        let want = match stage {
            crate::slang::SlangStage::Vertex => "vertex",
            crate::slang::SlangStage::Fragment => "fragment",
            crate::slang::SlangStage::Mesh => "mesh",
            crate::slang::SlangStage::Amplification => "amplification",
            _ => return None,
        };
        let owned = reflection
            .stage_interfaces
            .iter()
            .find(|s| s.stage == want)
            .cloned();
        drop(shaders);
        owned
    }
    fn apply_graphics_resource_contract(
        &mut self,
        pipeline: PipelineHandle,
        contract: &crate::slang::graphics_link::PipelineResourceContract,
    ) {
        if let Some(ps) = self
            .state
            .resources
            .pipelines
            .write_unpoisoned()
            .entries
            .get_mut(&pipeline)
        {
            ps.push_constant_categories = contract.categories();
            ps.push_constant_slot_kinds = contract
                .resources
                .iter()
                .map(super::super::slang::graphics_link::PipelineResource::slot_kind)
                .collect();
            if ps.binding_element_strides.len() != contract.resources.len() {
                ps.binding_element_strides = vec![None; contract.resources.len()];
            }
        }
    }
}

impl crate::backend::GpuBackendSubmitSession for Dx12Backend {
    fn clone_context_submit_session(
        &self,
        ctx: ContextHandle,
        _backend: std::sync::Arc<std::sync::Mutex<Box<dyn crate::backend::GpuBackendMut>>>,
    ) -> anyhow::Result<std::sync::Arc<dyn crate::backend::ContextSubmitSession>> {
        let session = submit_session::Dx12SubmitSession::clone_from_state(&self.state, ctx)?;
        Ok(session)
    }
}

struct Dx12TimelineBlockingWait {
    fence: windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    value: crate::timeline::TimelineValue,
    device: Option<windows::Win32::Graphics::Direct3D12::ID3D12Device10>,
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

struct Dx12ContextReclamationScope {
    sc: types::SharedSubmissionContext,
}

impl crate::backend::ContextReclamationScope for Dx12ContextReclamationScope {
    fn set_epoch(&self, epoch: Option<crate::timeline::TimelineValue>) {
        if let Ok(mut sc) = self.sc.lock() {
            sc.reclamation_context = epoch.map(|epoch| (std::thread::current().id(), epoch));
        }
    }
}

struct Dx12ContextDeferredDeletionFlush {
    ctx: ContextHandle,
    sc: types::SharedSubmissionContext,
    ld: types::SharedLogicalDevice,
    context_fences: std::sync::Arc<
        std::sync::RwLock<std::collections::HashMap<ContextHandle, types::ContextFenceEntry>>,
    >,
}

struct Dx12ContextGpuProgress {
    ctx: ContextHandle,
    context_fences: std::sync::Arc<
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
