//! Metal backend implementation for macOS.
//!
//! Targets Metal 3.0+ on macOS 13+.
//! Uses Slang for shader compilation (Slang -> MSL).
//!
//! ## Module Structure
//!
//! Domain modules mirror Vulkan/DX12 for cross-backend navigability:
//! - `device`, `buffer`, `shader`, `pipeline`, `render_target`, `render_commands`
//! - `texture`, `sampler`, `surface`, `compute`
//! - `types`: Internal state structs
//! - `utils`: Format conversion and helpers

mod accel;
pub(super) mod api_log;
mod buffer;
mod compute;
mod context;
mod device;
mod dispatch_timing;
mod frame_table;
pub(super) mod metal_capture;
mod mtl;
use mtl::MTLSharedEvent as _;
mod objc_catch;
mod objc_id;
mod pending_submit;
mod pipeline;
mod render_commands;
mod render_target;
mod residency;
mod sampler;
mod shader;
pub(super) mod staging;
mod submit_session;
mod surface;
mod texture;
mod texture_class_heap;
mod types;
mod utils;

use super::{
    AccelerationStructureHandle, AdapterInfo, BackendType, BufferHandle, BufferKind,
    ComputePipelineHandle, ContextHandle, DeviceHandle, FrameToken, GpuBackendMut, GpuCommand,
    GraphCommand, PipelineHandle, RenderCommand, RenderTargetHandle, SamplerDesc, SamplerHandle,
    ShaderHandle, SubmitSync, SurfaceHandle, TextureFlags, TextureFormat, TextureHandle,
    TextureKind,
};
use crate::sync::MutexExt;
use crate::{ngpu_event, ngpu_span};
use anyhow::{Context, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use types::MetalState;

/// Every Metal device visible to the process; iOS exposes only the system default.
fn all_devices() -> Vec<Retained<ProtocolObject<dyn mtl::MTLDevice>>> {
    #[cfg(target_os = "macos")]
    {
        mtl::MTLCopyAllDevices().iter().collect()
    }
    #[cfg(not(target_os = "macos"))]
    {
        mtl::MTLCreateSystemDefaultDevice().into_iter().collect()
    }
}

/// Returns `true` when each device's GPU timeline has caught up to all scheduled work.
pub(in crate::backend::metal) fn gpu_is_idle(state: &MetalState) -> bool {
    state.devices.logical.iter().all(|(device, ld)| {
        ld.timeline_scheduled_max
            .load(std::sync::atomic::Ordering::Relaxed)
            == 0
            || context::device_retired(state, *device)
                >= ld
                    .timeline_scheduled_max
                    .load(std::sync::atomic::Ordering::Relaxed)
    })
}

pub(in crate::backend::metal) fn drain_context_deletion_queue_up_to(
    sc: &mut types::MetalSubmissionContext,
    signaled: crate::timeline::TimelineValue,
) {
    sc.deletion_queue.process_up_to(signaled);
}

/// Process device deletion queue and reclaim bindless slots whose last-use epochs have retired.
pub(in crate::backend::metal) fn process_device_deletions_up_to(
    state: &MetalState,
    device: DeviceHandle,
    completed: crate::timeline::TimelineValue,
) {
    let completed_by_context = context::snapshot_context_completed_values(state, device);
    if let Some(ld) = state.devices.logical.get(&device) {
        ld.process_deletion_queue_up_to(completed, Some(&completed_by_context));
    }
}

/// Move every entry in each device's pending-slot list to its free list.
///
/// Promote all pending bindless slots unconditionally.
///
/// Only safe after [`wait_all_in_flight`] has confirmed device-wide GPU idle
/// (e.g. [`GpuBackendMut::reset_buffer_heaps`]). Per-context [`finish_timeline_wait`]
/// must use [`LogicalDevice::process_deletion_queue_up_to`] instead.
/// Drains the context's deletion queue up to its signaled timeline value and returns that value.
pub(in crate::backend::metal) fn drain_context_deletion_queue_to_signaled(
    sc_arc: &types::SharedMetalSubmissionContext,
) -> u64 {
    let sc = &mut *sc_arc.lock_unpoisoned();
    let signaled = sc.timeline_event.signaledValue();
    drain_context_deletion_queue_up_to(sc, signaled);
    signaled
}

pub(in crate::backend::metal) fn drain_all_pending_slots(state: &MetalState) {
    for device in state.devices.logical.values() {
        device.descriptors.lock_unpoisoned().drain_pending_slots();
    }
}

/// Drop all entries from the front of a context's in-flight CB deque whose timeline
/// value is <= the current retirement horizon.  Safe to call at any time.
pub(in crate::backend::metal) fn drain_completed_cbs(sc: &mut types::MetalSubmissionContext) {
    let progress = context::context_gpu_progress(sc);
    while sc
        .in_flight_command_buffers
        .front()
        .is_some_and(|(tv, _)| *tv <= progress)
    {
        sc.in_flight_command_buffers.pop_front();
    }
}

/// Block until scheduled timeline values have been signaled on one device, or timeout.
pub(in crate::backend::metal) fn wait_device_idle(
    state: &MetalState,
    device: DeviceHandle,
) -> Result<()> {
    const IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(5000);

    use std::sync::atomic::Ordering;
    if state.device_lost.load(Ordering::Relaxed) {
        anyhow::bail!("GPU device is lost; refusing to wait for in-flight work");
    }
    let ld = state
        .devices
        .logical
        .get(&device)
        .ok_or_else(|| anyhow::anyhow!("Invalid device handle"))?;
    let target = ld
        .timeline_scheduled_max
        .load(std::sync::atomic::Ordering::Relaxed);
    if target == 0 {
        return Ok(());
    }
    ld.submission_worker
        .wait_submitted_if_scheduled(target, target)?;
    ld.submission_worker.check_error()?;
    let reached = context::wait_until_device_seq_at_least(state, device, target, IDLE_TIMEOUT);
    if !reached {
        state.device_lost.store(true, Ordering::Relaxed);
        anyhow::bail!(
            "GPU wait_device_idle timed out after {}ms waiting for timeline {target}",
            IDLE_TIMEOUT.as_millis()
        );
    }
    Ok(())
}

/// Block until scheduled timeline values have been signaled on every device, or timeout.
pub(in crate::backend::metal) fn wait_all_in_flight(state: &MetalState) -> Result<()> {
    use std::sync::atomic::Ordering;
    if state.device_lost.load(Ordering::Relaxed) {
        anyhow::bail!("GPU device is lost; refusing to wait for in-flight work");
    }
    for device in state.devices.logical.keys().copied() {
        wait_device_idle(state, device)?;
    }
    Ok(())
}

static METAL_VALIDATION_INIT: std::sync::Once = std::sync::Once::new();

/// GPU timeline progress of `ctx` from already-locked tables.
fn gpu_progress_of(state: &MetalState, ctx: ContextHandle) -> crate::timeline::TimelineValue {
    state.contexts.map.get(&ctx).map_or(0, |sc_arc| {
        context::context_gpu_progress(&sc_arc.lock_unpoisoned())
    })
}

/// Metal backend for macOS.
///
/// All mutable tables live in [`types::MetalShared`] so per-context submit
/// sessions can record in parallel under its read guard; `MetalBackend`
/// methods take the read guard for queries/submits and the write guard for
/// mutation. No method may call another `MetalBackend` method while holding
/// a guard (the lock is not re-entrant) — go through the `&MetalState`
/// helpers in the domain modules instead.
pub struct MetalBackend {
    shared: types::MetalShared,
}

impl MetalBackend {
    /// Create a new Metal backend, validating as [`crate::validation_env::Validation::from_env`] requests.
    #[cfg(test)]
    pub fn new() -> Result<Self> {
        Self::with_validation(crate::validation_env::Validation::from_env())
    }

    /// Create a Metal backend with explicit validation. `MTL_SHADER_VALIDATION` is
    /// process-wide, so only the first backend's `gpu_api` choice reaches Metal itself.
    pub fn with_validation(validation: crate::validation_env::Validation) -> Result<Self> {
        let _span = ngpu_span!("backend.metal.init").entered();
        tracing::info!("Initializing Metal backend");

        api_log::init();

        METAL_VALIDATION_INIT.call_once(|| {
            if validation.contains(crate::validation_env::Validation::GPU_API)
                && std::env::var_os("MTL_SHADER_VALIDATION").is_none()
            {
                unsafe { std::env::set_var("MTL_SHADER_VALIDATION", "1") };
                tracing::info!("Set MTL_SHADER_VALIDATION=1 (NGPU_VALIDATION api)");
            }
            if metal_capture::enabled() && std::env::var_os("METAL_CAPTURE_ENABLED").is_none() {
                unsafe { std::env::set_var("METAL_CAPTURE_ENABLED", "1") };
                tracing::info!("Set METAL_CAPTURE_ENABLED=1 (NGPU_METAL_CAPTURE)");
            }
        });
        let shader_validation = std::env::var_os("MTL_SHADER_VALIDATION").is_some_and(|v| v != "0");
        if shader_validation != validation.contains(crate::validation_env::Validation::GPU_API) {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    target: "ngpu::validation",
                    "Metal shader validation is {} for the whole process (MTL_SHADER_VALIDATION), \
                     but this backend requested GPU API validation {}",
                    if shader_validation { "on" } else { "off" },
                    if validation.contains(crate::validation_env::Validation::GPU_API) { "on" } else { "off" },
                );
            });
        }

        let slang_compiler =
            crate::slang::SlangCompiler::new().context("Failed to create Slang compiler")?;

        let adapters: Vec<types::MetalAdapterInfo> = all_devices()
            .into_iter()
            .enumerate()
            .map(|(idx, device)| {
                Ok(types::MetalAdapterInfo {
                    device,
                    adapter_id: u32::try_from(idx)?,
                })
            })
            .collect::<Result<_>>()?;

        ngpu_event!("backend.metal.init", success = true);

        Ok(Self {
            shared: types::MetalShared::new(MetalState {
                adapters,
                device_lost: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                devices: types::DeviceState::new(),
                contexts: types::ContextState::new(),
                resources: types::ResourceTables::new(),
                slang_compiler: Some(slang_compiler),
                validation,
            }),
        })
    }
}

impl Drop for MetalBackend {
    fn drop(&mut self) {
        tracing::info!("Shutting down Metal backend");
        // The write guard waits for any session recording still in flight;
        // sessions cloned earlier fail with invalid handles afterwards.
        let mut state = self.shared.write();
        let device_handles: Vec<_> = state.devices.logical.keys().copied().collect();
        for handle in device_handles {
            device::destroy(&mut state, handle);
        }
        drop(state);
    }
}

impl crate::backend::GpuBackendTimelineWait for MetalBackend {
    fn take_timeline_submission_epoch_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<crate::backend::submission_worker::SubmissionEpochWait>> {
        let state = self.shared.read();
        if gpu_progress_of(&state, ctx) >= value {
            return Ok(None);
        }
        let device = context::context_device(&state, ctx)?;
        let Some(ld) = state.devices.logical.get(&device) else {
            return Ok(None);
        };
        let horizon = ld
            .timeline_scheduled_max
            .load(std::sync::atomic::Ordering::Acquire);
        if value == 0 || value > horizon {
            return Ok(None);
        }
        let wait = crate::backend::submission_worker::SubmissionEpochWait::new(
            std::sync::Arc::clone(&ld.submission_worker),
            value,
            horizon,
        );
        drop(state);
        Ok(Some(wait))
    }

    fn take_timeline_blocking_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<Box<dyn crate::backend::TimelineBlockingWait>>> {
        use std::sync::atomic::Ordering;

        let state = self.shared.read();
        if state.device_lost.load(Ordering::Relaxed) {
            anyhow::bail!("Metal device lost");
        }

        if gpu_progress_of(&state, ctx) >= value {
            return Ok(None);
        }

        let cb_to_wait = state.contexts.map.get(&ctx).and_then(|sc_arc| {
            let sc = sc_arc.lock_unpoisoned();
            sc.in_flight_command_buffers
                .iter()
                .find(|(tv, _)| *tv >= value)
                .map(|(_, cb)| MetalCommandBufferBlockingWait {
                    cb: cb.clone(),
                    event: sc.timeline_event.clone(),
                    waiter: sc.timeline_waiter.clone(),
                    value,
                    estimate_ns: std::sync::Arc::clone(&sc.host_wait_estimate_ns),
                })
        });

        if let Some(wait) = cb_to_wait {
            return Ok(Some(Box::new(wait)));
        }

        let waiter = state
            .contexts
            .map
            .get(&ctx)
            .context("Invalid context handle")?
            .lock_unpoisoned()
            .timeline_waiter
            .clone();
        Ok(Some(Box::new(MetalWaiterBlockingWait {
            waiter,
            value,
            device_lost: std::sync::Arc::clone(&state.device_lost),
        })))
    }

    fn finish_timeline_wait(
        &mut self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()> {
        use std::sync::atomic::Ordering;
        let state = self.shared.write();
        let device = context::context_device(&state, ctx)?;
        if let Some(ld) = state.devices.logical.get(&device) {
            let _ = ld.submission_worker.flush();
            ld.submission_worker.check_error()?;
        }
        let _dz = crate::tracy_zone!("mtl.wait_until.deletion_queue");
        let retired = context::device_retired(&state, device);
        if state.devices.logical.contains_key(&device) {
            if let Some(sc_arc) = state.contexts.map.get(&ctx) {
                let mut sc = sc_arc.lock_unpoisoned();
                drain_completed_cbs(&mut sc);
                drain_context_deletion_queue_up_to(&mut sc, value);
            }
            process_device_deletions_up_to(&state, device, value.min(retired));
        }
        let device_lost = state.device_lost.load(Ordering::Relaxed);
        drop(state);
        if device_lost {
            anyhow::bail!("Metal device lost");
        }
        Ok(())
    }
}

impl crate::backend::GpuBackendPresentSplit for MetalBackend {
    fn take_present_gpu_work(
        &mut self,
        frame: FrameToken,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<Box<dyn crate::backend::PresentGpuWork>> {
        let mut state = self.shared.write();
        surface::prepare_present_work(&mut state, frame, submit_tv)
    }

    fn finish_present(
        &mut self,
        finish: crate::backend::PresentFinishState,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<crate::timeline::TimelineValue> {
        let mut state = self.shared.write();
        surface::finish_present(&mut state, &finish, submit_tv)
    }
}

impl GpuBackendMut for MetalBackend {
    #[cfg(test)]
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn backend_type(&self) -> BackendType {
        BackendType::Metal
    }

    fn validation(&self) -> crate::validation_env::Validation {
        let state = self.shared.read();
        state.validation
    }

    fn enumerate_adapters(&self) -> Vec<AdapterInfo> {
        let state = self.shared.read();
        device::enumerate(&state.adapters)
    }

    fn adapter_capabilities(&self, adapter_id: u32) -> crate::runtime::RuntimeCapabilities {
        let state = self.shared.read();
        device::adapter_capabilities(&state.adapters, adapter_id)
    }

    fn create_device(&mut self, adapter_id: u32) -> Result<DeviceHandle> {
        let mut state = self.shared.write();
        device::create(&mut state, adapter_id)
    }

    fn destroy_device(&mut self, device: DeviceHandle) {
        // Detach contexts under the write guard, then wait for their GPU
        // work with no guard held so other contexts keep recording.
        let destroy_work: Vec<_> = {
            let mut state = self.shared.write();
            let ctxs: Vec<_> = state
                .contexts
                .map
                .iter()
                .filter(|(_, sc_arc)| sc_arc.lock_unpoisoned().device == device)
                .map(|(id, _)| *id)
                .collect();
            let mut work = Vec::new();
            for ctx in ctxs {
                if let Some(detached) = context::detach_for_destroy(&mut state, ctx) {
                    work.push(detached);
                }
            }
            drop(state);
            work
        };
        for work in destroy_work {
            crate::backend::run_context_destroy(Box::new(work));
        }
        let mut state = self.shared.write();
        if let Some(slang) = state.slang_compiler.as_ref() {
            slang.flush_disk_cache();
        }
        device::destroy(&mut state, device);
        drop(state);
    }

    fn device_wait_idle(&mut self, device: DeviceHandle) -> Result<()> {
        let state = self.shared.write();
        wait_device_idle(&state, device)
    }

    fn create_context(&mut self, device: DeviceHandle) -> Result<ContextHandle> {
        let mut state = self.shared.write();
        context::create(&mut state, device)
    }

    fn detach_context_for_destroy(
        &mut self,
        ctx: ContextHandle,
    ) -> Option<Box<dyn crate::backend::ContextDestroyHandle>> {
        let mut state = self.shared.write();
        context::detach_for_destroy(&mut state, ctx)
            .map(|work| Box::new(work) as Box<dyn crate::backend::ContextDestroyHandle>)
    }

    fn clone_context_deletion_flush(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn crate::backend::ContextDeferredDeletionFlush>> {
        let state = self.shared.read();
        let sc = std::sync::Arc::clone(state.contexts.map.get(&ctx)?);
        let device_handle = {
            let sc_guard = sc.lock_unpoisoned();
            sc_guard.device
        };
        Some(std::sync::Arc::new(MetalContextDeferredDeletionFlush {
            sc,
            ld: std::sync::Arc::clone(state.devices.logical.get(&device_handle)?),
        }))
    }

    fn clone_context_gpu_progress(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn crate::backend::ContextGpuProgress>> {
        let state = self.shared.read();
        let sc = std::sync::Arc::clone(state.contexts.map.get(&ctx)?);
        drop(state);
        Some(std::sync::Arc::new(MetalContextGpuProgress { sc }))
    }

    fn clone_context_gpu_timing(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<crate::context::GpuTimingAccumulator> {
        let state = self.shared.read();
        state
            .contexts
            .map
            .get(&ctx)
            .map_or_default(|sc| std::sync::Arc::clone(&sc.lock_unpoisoned().gpu_timing))
    }

    fn clone_context_reclamation_scope(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<dyn crate::backend::ContextReclamationScope> {
        let state = self.shared.read();
        let sc = state.contexts.map.get(&ctx).map(std::sync::Arc::clone);
        drop(state);
        match sc {
            Some(sc) => std::sync::Arc::new(MetalContextReclamationScope { sc }),
            None => std::sync::Arc::new(crate::backend::NoOpReclamationScope),
        }
    }

    fn context_device(&self, ctx: ContextHandle) -> Result<DeviceHandle> {
        let state = self.shared.read();
        context::context_device(&state, ctx)
    }

    fn is_device_valid(&self, device: DeviceHandle) -> bool {
        let state = self.shared.read();
        device::is_valid(&state, device)
    }

    fn is_device_lost(&self, _device: DeviceHandle) -> bool {
        let state = self.shared.read();
        state.device_lost.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn create_buffer(
        &mut self,
        device: DeviceHandle,
        size: u64,
        access: BufferKind,
        element_stride: Option<u32>,
        flags: crate::types::BufferFlags,
    ) -> Result<BufferHandle> {
        let mut state = self.shared.write();
        buffer::create(&mut state, device, size, access, element_stride, flags)
    }

    fn destroy_buffer(&mut self, buffer: BufferHandle) {
        let mut state = self.shared.write();
        buffer::destroy(&mut state, buffer);
    }

    fn write_buffer(&mut self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        let state = self.shared.write();
        buffer::write(&state, buffer, offset, data)
    }

    fn buffer_bindless_index(&self, buffer: BufferHandle) -> Option<u32> {
        let state = self.shared.read();
        buffer::bindless_index(&state, buffer)
    }

    fn buffer_bindless_srv_index(&self, buffer: BufferHandle) -> Option<u32> {
        let state = self.shared.read();
        buffer::bindless_index(&state, buffer)
    }

    fn alloc_readback_buffer(&mut self, device: DeviceHandle, size: u64) -> Result<BufferHandle> {
        let mut state = self.shared.write();
        buffer::alloc_readback_buffer(&mut state, device, size)
    }

    fn read_readback_buffer(&self, buffer: BufferHandle, output: &mut [u8]) -> Result<()> {
        let state = self.shared.read();
        buffer::read_readback_buffer(&state, buffer, output)
    }

    fn free_readback_buffer(&mut self, buffer: BufferHandle) {
        let mut state = self.shared.write();
        buffer::destroy(&mut state, buffer);
    }

    fn query_texture_copy_footprint(
        &self,
        _device: DeviceHandle,
        width: u32,
        height: u32,
        format: crate::types::TextureFormat,
    ) -> Result<crate::backend::TextureCopyFootprint> {
        Ok(buffer::query_texture_copy_footprint(width, height, format))
    }

    fn alloc_texture_readback_staging(
        &mut self,
        device: DeviceHandle,
        layout: crate::backend::TextureCopyFootprint,
    ) -> Result<BufferHandle> {
        let mut state = self.shared.write();
        buffer::alloc_texture_readback_staging(&mut state, device, layout)
    }

    fn read_texture_readback_staging(
        &self,
        buffer: BufferHandle,
        layout: crate::backend::TextureCopyFootprint,
        output: &mut [u8],
    ) -> Result<()> {
        let state = self.shared.read();
        buffer::read_texture_readback_staging(&state, buffer, layout, output)
    }

    fn create_shader_with_paths(
        &mut self,
        device: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
    ) -> Result<ShaderHandle> {
        self.create_shader_with_checks(
            device,
            slang_source,
            search_paths,
            defines,
            optimization_level,
            vec![],
        )
    }

    fn create_shader_with_checks(
        &mut self,
        device: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
        layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    ) -> Result<ShaderHandle> {
        let mut guard = self.shared.write();
        // Reborrow so disjoint field borrows below split like `&mut MetalState`.
        let state = &mut *guard;
        let result = shader::create(
            &state.devices.logical,
            &mut state.resources.shaders,
            &mut state.resources.next_shader_handle,
            crate::backend::shared::ShaderDesc::new(
                device,
                slang_source,
                search_paths,
                defines,
                optimization_level,
            )
            .with_layout_checks(layout_checks),
        );
        drop(guard);
        result
    }

    fn destroy_shader(&mut self, shader: ShaderHandle) {
        let mut guard = self.shared.write();
        let state = &mut *guard;
        shader::destroy(&state.devices.logical, &mut state.resources.shaders, shader);
        drop(guard);
    }

    fn create_pipeline(
        &mut self,
        device_handle: DeviceHandle,
        vertex_shader: ShaderHandle,
        fragment_shader: ShaderHandle,
        raster: &crate::backend::shared::PipelineDesc<'_>,
    ) -> Result<PipelineHandle> {
        let mut state = self.shared.write();
        let desc = crate::backend::shared::GraphicsPipelineCreateDesc {
            device_handle,
            vertex_shader,
            fragment_shader,
            raster,
        };
        pipeline::create_with_depth(&mut state, &desc)
    }

    fn destroy_pipeline(&mut self, pipeline: PipelineHandle) {
        let mut state = self.shared.write();
        pipeline::destroy(&mut state, pipeline);
    }

    fn set_shader_stage_slot_remap(
        &mut self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
        remap: std::collections::HashMap<String, u32>,
    ) {
        let mut shared = self.shared.write();
        if let Some(s) = shared.resources.shaders.get_mut(&shader) {
            s.stage_slot_remaps.insert(stage, remap);
        }
    }

    fn compile_shader_stage(
        &mut self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Result<()> {
        let mut shared = self.shared.write();
        shader::ensure_stage_compiled(&mut shared, shader, stage)
    }

    fn shader_stage_interface(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Option<crate::slang::graphics_link::StageInterface> {
        let shared = self.shared.read();
        let stage_interfaces = shared
            .resources
            .shaders
            .get(&shader)?
            .reflection
            .as_ref()?
            .stage_interfaces
            .clone();
        drop(shared);
        let want = match stage {
            crate::slang::SlangStage::Vertex => "vertex",
            crate::slang::SlangStage::Fragment => "fragment",
            crate::slang::SlangStage::Mesh => "mesh",
            crate::slang::SlangStage::Amplification => "amplification",
            _ => return None,
        };
        stage_interfaces.iter().find(|s| s.stage == want).cloned()
    }

    fn apply_graphics_resource_contract(
        &mut self,
        pipeline: PipelineHandle,
        contract: &crate::slang::graphics_link::PipelineResourceContract,
    ) {
        let mut state = self.shared.write();
        if let Some(ps) = state.resources.pipelines.get_mut(&pipeline) {
            ps.push_constant_categories = contract.categories();
            if ps.binding_element_strides.len() != contract.resources.len() {
                ps.binding_element_strides = vec![None; contract.resources.len()];
            }
        }
    }

    fn create_mesh_pipeline(
        &mut self,
        device: DeviceHandle,
        desc: crate::backend::GpuMeshPipelineDesc,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        depth_stencil: Option<&crate::types::DepthStencilState>,
        debug_name: Option<&str>,
    ) -> Result<PipelineHandle> {
        let mut state = self.shared.write();
        let shader_debug_name =
            debug_name.map_or_else(|| format!("mesh_pipeline#{}", desc.mesh), str::to_owned);
        pipeline::create_mesh(
            &mut state,
            device,
            desc,
            raster,
            depth_stencil,
            shader_debug_name,
        )
    }

    fn create_render_target_with_depth(
        &mut self,
        device: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle> {
        let mut state = self.shared.write();
        render_target::create_with_depth(&mut state, device, spec)
    }

    fn render_target_texture(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle> {
        let state = self.shared.read();
        let index = usize::try_from(index).ok()?;
        state
            .resources
            .render_targets
            .get(&target)?
            .colors
            .get(index)
            .copied()
    }

    fn destroy_render_target(&mut self, target: RenderTargetHandle) {
        let mut state = self.shared.write();
        render_target::destroy(&mut state, target);
    }

    fn render_to_target(
        &mut self,
        device: DeviceHandle,
        target: RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        commands: &[RenderCommand],
    ) -> Result<()> {
        let state = self.shared.write();
        render_target::render_to(&state, device, target, colors, commands)
    }

    fn import_external_texture(
        &mut self,
        device: DeviceHandle,
        desc: &crate::types::ExternalTextureDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        let mut state = self.shared.write();
        texture::import_external(&mut state, device, desc)
    }

    fn create_texture(
        &mut self,
        device: DeviceHandle,
        extent: crate::backend::TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle> {
        let mut state = self.shared.write();
        texture::create(&mut state, device, extent, format, access, flags)
    }

    fn write_texture_region(
        &mut self,
        texture: TextureHandle,
        region: crate::backend::TextureRegion,
        data: &[u8],
    ) -> Result<()> {
        let mut state = self.shared.write();
        texture::write_region(&mut state, texture, region, data)
    }

    fn destroy_texture(&mut self, texture: TextureHandle) {
        let mut state = self.shared.write();
        texture::destroy(&mut state, texture);
    }

    fn texture_bindless_index(&self, texture: TextureHandle, mip_level: u32) -> Option<u32> {
        let state = self.shared.read();
        texture::bindless_index(&state, texture, mip_level)
    }

    fn texture_bindless_sampled_index(&self, texture: TextureHandle) -> Option<u32> {
        let state = self.shared.read();
        texture::bindless_sampled_index(&state, texture)
    }

    fn create_sampler(
        &mut self,
        device: DeviceHandle,
        desc: &SamplerDesc,
    ) -> Result<SamplerHandle> {
        let mut state = self.shared.write();
        sampler::create(&mut state, device, desc)
    }

    fn destroy_sampler(&mut self, sampler: SamplerHandle) {
        let mut state = self.shared.write();
        sampler::destroy(&mut state, sampler);
    }

    fn sampler_bindless_index(&self, sampler: SamplerHandle) -> Option<u32> {
        let state = self.shared.read();
        sampler::bindless_index(&state, sampler)
    }

    fn create_acceleration_structure(
        &mut self,
        device: DeviceHandle,
        desc: &crate::backend::GpuAccelCreate,
    ) -> Result<AccelerationStructureHandle> {
        let mut state = self.shared.write();
        accel::create(&mut state, device, desc)
    }

    fn destroy_acceleration_structure(&mut self, accel: AccelerationStructureHandle) {
        let mut state = self.shared.write();
        accel::destroy(&mut state, accel);
    }

    fn accel_bindless_index(&self, accel: AccelerationStructureHandle) -> Option<u32> {
        let state = self.shared.read();
        accel::bindless_index(&state, accel)
    }

    fn create_surface(
        &mut self,
        device: DeviceHandle,
        window: &dyn raw_window_handle::HasWindowHandle,
        display: &dyn raw_window_handle::HasDisplayHandle,
        config: &crate::types::SurfaceConfig,
    ) -> Result<SurfaceHandle> {
        let mut state = self.shared.write();
        surface::create(&mut state, device, window, display, config)
    }

    fn destroy_surface(&mut self, surface: SurfaceHandle) {
        let mut state = self.shared.write();
        surface::destroy(&mut state, surface);
    }

    fn begin_frame(
        &mut self,
        surface: SurfaceHandle,
        ctx: ContextHandle,
    ) -> Result<(FrameToken, TextureHandle)> {
        let mut state = self.shared.write();
        let (image, present_slot) = surface::acquire(&mut state, surface, ctx)?;
        let frame_slot = u32::try_from(image)?;
        let tex = surface::frame_texture(&state, surface)
            .context("begin_frame: surface frame texture unavailable")?;
        drop(state);
        Ok((
            FrameToken {
                surface,
                image,
                context: ctx,
                frame_slot,
                present_slot,
            },
            tex,
        ))
    }

    fn surface_resize(&mut self, surface: SurfaceHandle, width: u32, height: u32) -> Result<()> {
        let mut state = self.shared.write();
        surface::resize(&mut state, surface, width, height)
    }

    fn surface_size(&self, surface: SurfaceHandle) -> (u32, u32) {
        let state = self.shared.read();
        surface::size(&state, surface)
    }

    fn surface_format(&self, surface: SurfaceHandle) -> TextureFormat {
        let state = self.shared.read();
        surface::format(&state, surface)
    }

    fn surface_capabilities(
        &self,
        surface: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities> {
        let state = self.shared.read();
        surface::capabilities(&state, surface)
    }

    fn surface_set_present_mode(
        &mut self,
        surface: SurfaceHandle,
        mode: crate::types::PresentMode,
    ) -> Result<()> {
        let mut state = self.shared.write();
        surface::set_present_mode(&mut state, surface, mode)
    }

    fn create_compute_pipeline(
        &mut self,
        device: DeviceHandle,
        compute_shader: ShaderHandle,
        debug_name: Option<&str>,
    ) -> Result<ComputePipelineHandle> {
        let mut state = self.shared.write();
        compute::create(&mut state, device, compute_shader, debug_name)
    }

    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue {
        gpu_progress_of(&self.shared.read(), ctx)
    }

    fn poll_signals(
        &mut self,
        ctx: ContextHandle,
        _progress: crate::timeline::TimelineValue,
    ) -> Vec<crate::signal::QueuedSignal> {
        let mut state = self.shared.write();
        let Ok(device) = context::context_device(&state, ctx) else {
            return Vec::new();
        };
        let sc_arc = match state.contexts.map.get(&ctx) {
            Some(sc) => sc.clone(),
            None => return Vec::new(),
        };
        let sc = sc_arc.lock_unpoisoned();
        let returns: Vec<(SurfaceHandle, u32)> =
            std::mem::take(&mut *sc.pending_swapchain_returns.lock_unpoisoned());
        drop(sc);
        for (surface_handle, _image_index) in returns {
            if let Some(surf) = state.resources.surfaces.get_mut(&surface_handle)
                && surf.device_handle == device
            {
                surf.pending_acquire_count = surf.pending_acquire_count.saturating_sub(1);
            }
        }
        let sc2 = sc_arc.lock_unpoisoned();
        crate::signal::drain_all_queued_signals(&sc2.signal_queue)
    }

    fn submit_standalone(
        &mut self,
        ctx: ContextHandle,
        commands: &[GpuCommand],
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        let state = self.shared.read();
        compute::submit(&state, ctx, commands, sync)
    }

    fn submit_graph(
        &mut self,
        ctx: ContextHandle,
        commands: &[GraphCommand],
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        let state = self.shared.read();
        compute::submit_graph(&state, ctx, commands, sync)
    }

    fn submit_frame(&mut self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue> {
        let mut state = self.shared.write();
        surface::submit_frame(&mut state, frame)
    }

    fn destroy_compute_pipeline(&mut self, pipeline: ComputePipelineHandle) {
        let mut state = self.shared.write();
        compute::destroy(&mut state, pipeline);
    }

    fn available_bindless_slots(
        &self,
        device: DeviceHandle,
        category: crate::types::ResourceCategory,
    ) -> u32 {
        let state = self.shared.read();
        state
            .devices
            .logical
            .get(&device)
            .map_or(0, |ld| ld.resource_registry.available_slots(category))
    }

    fn max_bindless_slots_per_category(
        &self,
        _device: DeviceHandle,
        _category: crate::types::ResourceCategory,
    ) -> u32 {
        types::MAX_RESOURCES_PER_CATEGORY
    }

    fn reset_buffer_heaps(&mut self, device: DeviceHandle) {
        let state = self.shared.write();
        if let Err(e) = wait_all_in_flight(&state) {
            tracing::warn!("reset_buffer_heaps skipped: could not confirm GPU idle ({e})");
            return;
        }
        drain_all_pending_slots(&state);
        if let Some(logical_device) = state.devices.logical.get(&device) {
            logical_device
                .heap_allocator
                .lock_unpoisoned()
                .reset_for_frame();
        }
    }

    fn ensure_buffer_heap_capacity(&mut self, device: DeviceHandle, min_capacity: u64) {
        let state = self.shared.write();
        if let Some(logical_device) = state.devices.logical.get(&device) {
            logical_device
                .heap_allocator
                .lock_unpoisoned()
                .ensure_primary_capacity(min_capacity);
        }
    }

    fn compact_overflow_heaps(&mut self, device: DeviceHandle) {
        let state = self.shared.write();
        if let Some(logical_device) = state.devices.logical.get(&device) {
            logical_device
                .heap_allocator
                .lock_unpoisoned()
                .compact_overflow();
            logical_device
                .texture_heap
                .lock_unpoisoned()
                .compact_overflow();
        }
    }

    fn release_idle_shader_compiler(&mut self) {
        let mut state = self.shared.write();
        state.slang_compiler = None;
        drop(state);
        tracing::info!("Released Metal Slang compiler session (freed host-side compiler memory)");
    }

    fn deferred_deletion_pending_count(&self, ctx: ContextHandle) -> usize {
        let state = self.shared.read();
        state.contexts.map.get(&ctx).map_or(0, |sc_arc| {
            sc_arc.lock_unpoisoned().deletion_queue.pending_len()
        })
    }

    fn device_deferred_deletion_pending_count(&self, device: DeviceHandle) -> usize {
        let state = self.shared.read();
        state
            .devices
            .logical
            .get(&device)
            .map_or(0, |d| d.deletion_queue.lock_unpoisoned().pending_len())
    }

    fn buffer_heap_stats(&self, device: DeviceHandle) -> Option<super::BufferHeapStats> {
        let state = self.shared.read();
        state.devices.logical.get(&device).map(|ld| {
            let ha = ld.heap_allocator.lock_unpoisoned();
            super::BufferHeapStats {
                buffer_count: ha.buffer_count(),
                overflow_count: ha.overflow_count(),
                high_water_bytes: ha.high_water_mark(),
                primary_heap_bytes: ha.primary_size(),
            }
        })
    }

    fn texture_heap_stats(&self, device: DeviceHandle) -> Option<super::TextureHeapStats> {
        let state = self.shared.read();
        state.devices.logical.get(&device).map(|ld| {
            let th = ld.texture_heap.lock_unpoisoned();
            super::TextureHeapStats {
                texture_count: th.texture_count(),
                overflow_count: th.overflow_count(),
            }
        })
    }

    fn in_flight_command_buffer_count(&self, ctx: ContextHandle) -> usize {
        let state = self.shared.read();
        state.contexts.map.get(&ctx).map_or(0, |sc_arc| {
            sc_arc.lock_unpoisoned().in_flight_command_buffers.len()
        })
    }
}

impl crate::backend::GpuBackendSubmitSession for MetalBackend {
    fn clone_context_submit_session(
        &self,
        ctx: ContextHandle,
        _backend: std::sync::Arc<std::sync::Mutex<Box<dyn crate::backend::GpuBackendMut>>>,
    ) -> anyhow::Result<std::sync::Arc<dyn crate::backend::ContextSubmitSession>> {
        // Lock-free session over the shared tables; the global backend
        // handle is not retained, so recording never reacquires it.
        let session = submit_session::MetalSubmitSession::clone_from_shared(&self.shared, ctx)?;
        Ok(session as std::sync::Arc<dyn crate::backend::ContextSubmitSession>)
    }
}

/// Wait for `value` on a context whose command buffer `cb` signals it.
///
/// `waitUntilCompleted` returns about 100 µs after the GPU finishes on M1, while
/// `event` is observed signaled about 50 µs after. So when the context's last wait
/// predicts this one, the waiter blocks on `waiter` (woken by the completion handler,
/// so an early finish costs no more than `waitUntilCompleted`) until shortly before
/// the predicted completion, then polls `event` with `wfe`, which idles the core
/// between event-stream ticks about 1 µs apart. A wait that outlasts its prediction
/// falls back to `waitUntilCompleted`.
struct MetalCommandBufferBlockingWait {
    cb: mtl::CommandBufferWait,
    event: mtl::SharedEvent,
    waiter: types::TimelineWaiter,
    value: crate::timeline::TimelineValue,
    estimate_ns: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl MetalCommandBufferBlockingWait {
    /// Shortest predicted wait worth polling for.
    const MIN_PREDICTED: std::time::Duration = std::time::Duration::from_micros(200);
    /// Minimum lead ahead of the predicted completion when polling starts.
    const POLL_LEAD: std::time::Duration = std::time::Duration::from_micros(200);
    /// Cap on pre-completion and post-completion event polling so multi-millisecond
    /// submissions sleep on the condvar instead of burning thread CPU time in `wfe`.
    const MAX_POLL_WINDOW: std::time::Duration = std::time::Duration::from_micros(500);

    /// Block, then poll, toward the predicted completion; `false` if not observed.
    fn poll_predicted(&self, start: std::time::Instant, predicted: std::time::Duration) -> bool {
        use mtl::MTLCommandBufferStatus;
        if predicted < Self::MIN_PREDICTED {
            return false;
        }
        let lead = (predicted / 10).clamp(Self::POLL_LEAD, Self::MAX_POLL_WINDOW);
        let grace = (predicted / 4).clamp(Self::POLL_LEAD, Self::MAX_POLL_WINDOW);
        let poll_from = predicted.saturating_sub(lead);
        let poll_until = predicted + grace;
        if !poll_from.is_zero() && self.waiter.wait_until(self.value, poll_from) {
            return true;
        }
        let mut polls = 0u32;
        while self.event.signaledValue() < self.value {
            polls = polls.wrapping_add(1);
            if polls.is_multiple_of(256)
                && (start.elapsed() >= poll_until
                    || self.cb.status() == MTLCommandBufferStatus::Error)
            {
                return false;
            }
            wait_for_event();
        }
        true
    }
}

#[inline]
fn wait_for_event() {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("wfe", options(nomem, nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::hint::spin_loop();
}

impl crate::backend::TimelineBlockingWait for MetalCommandBufferBlockingWait {
    fn block(self: Box<Self>) -> Result<()> {
        use std::sync::atomic::Ordering;
        let _wz = crate::tracy_zone!("mtl.wait_until.waitUntilCompleted");
        let start = std::time::Instant::now();
        let predicted = std::time::Duration::from_nanos(self.estimate_ns.load(Ordering::Relaxed));
        if !self.poll_predicted(start, predicted) {
            self.cb.wait_until_completed();
        }
        let took = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.estimate_ns.store(took, Ordering::Relaxed);
        Ok(())
    }
}

struct MetalWaiterBlockingWait {
    waiter: types::TimelineWaiter,
    value: crate::timeline::TimelineValue,
    device_lost: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl crate::backend::TimelineBlockingWait for MetalWaiterBlockingWait {
    fn block(self: Box<Self>) -> Result<()> {
        use std::sync::atomic::Ordering;
        let timeout = std::time::Duration::from_secs(300);
        let reached = {
            let _wz = crate::tracy_zone!("mtl.wait_until.condvar_fallback");
            self.waiter.wait_until(self.value, timeout)
        };
        if !reached {
            if self.device_lost.load(Ordering::Relaxed) {
                anyhow::bail!("Metal device lost");
            }
            anyhow::bail!("wait_until exceeded 300s");
        }
        Ok(())
    }
}

struct MetalContextGpuProgress {
    sc: types::SharedMetalSubmissionContext,
}

impl crate::backend::ContextGpuProgress for MetalContextGpuProgress {
    fn gpu_progress(&self) -> crate::timeline::TimelineValue {
        context::context_gpu_progress(&self.sc.lock_unpoisoned())
    }
}

struct MetalContextDeferredDeletionFlush {
    sc: types::SharedMetalSubmissionContext,
    ld: types::SharedLogicalDevice,
}

impl crate::backend::ContextDeferredDeletionFlush for MetalContextDeferredDeletionFlush {
    fn flush(&self) {
        let ctx_signaled = if let Ok(sc) = self.sc.lock() {
            context::context_gpu_progress(&sc)
        } else {
            return;
        };
        let device_retired = self
            .ld
            .retired_floor
            .load(std::sync::atomic::Ordering::Relaxed)
            .max(ctx_signaled);
        if let Ok(mut sc) = self.sc.lock() {
            drain_context_deletion_queue_up_to(&mut sc, ctx_signaled);
        }
        self.ld.process_deletion_queue_up_to(device_retired, None);
    }
}

struct MetalContextReclamationScope {
    sc: types::SharedMetalSubmissionContext,
}

impl crate::backend::ContextReclamationScope for MetalContextReclamationScope {
    fn set_epoch(&self, epoch: Option<crate::timeline::TimelineValue>) {
        if let Ok(mut sc) = self.sc.lock() {
            sc.reclamation_context = epoch.map(|epoch| (std::thread::current().id(), epoch));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mtl::{MTLArgumentEncoder as _, MTLDevice as _, MTLResource as _};

    #[test]
    fn test_metal_backend_creation() {
        let backend = MetalBackend::new();
        assert!(
            backend.is_ok(),
            "Failed to create Metal backend: {:?}",
            backend.err()
        );
        let backend = backend.unwrap();
        assert_eq!(backend.backend_type(), BackendType::Metal);
    }

    #[test]
    fn test_metal_adapters() {
        let backend = MetalBackend::new().unwrap();
        let adapters = backend.enumerate_adapters();
        assert!(!adapters.is_empty(), "No Metal adapters found");
        for adapter in &adapters {
            println!("Adapter: {} ({})", adapter.name, adapter.vendor);
        }
    }

    #[test]
    fn test_metal_device_creation() {
        let mut backend = MetalBackend::new().unwrap();
        let device = backend.create_device(0);
        assert!(
            device.is_ok(),
            "Failed to create Metal device: {:?}",
            device.err()
        );
        let device = device.unwrap();
        assert!(backend.is_device_valid(device));
        backend.destroy_device(device);
        assert!(!backend.is_device_valid(device));
    }

    /// Host-visible buffers stay `contents()`-mapped only on shared heaps.
    fn assert_host_buffer_placement(host_state: &types::BufferState, shared_heaps: bool) {
        if shared_heaps {
            assert_eq!(host_state.buffer.storageMode(), mtl::MTLStorageMode::Shared);
            assert!(!host_state.is_device_allocated);
            assert!(host_state.placement.host_mapped());
        } else {
            assert_eq!(
                host_state.buffer.storageMode(),
                mtl::MTLStorageMode::Private
            );
            assert!(!host_state.is_device_allocated);
            assert!(!host_state.placement.host_mapped());
        }
    }

    /// Issue #330: heap storage follows `supportsFamily(Apple1)`, and host-visible
    /// buffers stay `contents()`-mapped on both paths.
    #[test]
    fn heap_storage_follows_apple_family() {
        use crate::backend::metal_storage::{HeapStorage, TextureStorage};
        use crate::types::{BufferFlags, TextureFlags, TextureFormat, TextureKind};

        let mut backend = MetalBackend::new().unwrap();
        let handle = backend.create_device(0).expect("create Metal device");
        let (unified, apple, mac2, plan, buffer_heap, texture_heap) = {
            let state = backend.shared.read();
            let ld = state.devices.logical.get(&handle).expect("logical device");
            (
                ld.device.hasUnifiedMemory(),
                ld.device.supportsFamily(mtl::MTLGPUFamily::Apple1),
                ld.device.supportsFamily(mtl::MTLGPUFamily::Mac2),
                ld.memory,
                ld.heap_allocator.lock_unpoisoned().heap_storage_mode(),
                ld.texture_heap.lock_unpoisoned().heap_storage_mode(),
            )
        };
        let features = crate::backend::metal_storage::MetalMemoryFeatures {
            has_unified_memory: unified,
            apple_family: apple,
            mac2_family: mac2,
        };
        println!(
            "metal storage: device family={} plan={plan:?} buffer_heap={buffer_heap:?} texture_heap={texture_heap:?}",
            features.family_summary()
        );
        assert_eq!(plan, features.plan());
        let shared_heaps = !plan.discrete;
        let heap_mode = if shared_heaps {
            mtl::MTLStorageMode::Shared
        } else {
            mtl::MTLStorageMode::Private
        };
        assert_eq!(buffer_heap, heap_mode);
        assert_eq!(texture_heap, heap_mode);
        assert_eq!(
            plan.heap,
            if shared_heaps {
                HeapStorage::Shared
            } else {
                HeapStorage::Private
            }
        );

        let host = super::buffer::create(
            &mut backend.shared.write(),
            handle,
            256,
            crate::backend::BufferKind::Scattered,
            None,
            BufferFlags::empty(),
        )
        .expect("host-visible buffer");
        let gpu = super::buffer::create(
            &mut backend.shared.write(),
            handle,
            256,
            crate::backend::BufferKind::Scattered,
            None,
            BufferFlags::GPU_ONLY,
        )
        .expect("gpu-only buffer");
        let tex = super::texture::create(
            &mut backend.shared.write(),
            handle,
            crate::backend::TextureExtent::single_level(4, 4),
            TextureFormat::Rgba8Unorm,
            TextureKind::Interpolated,
            TextureFlags::empty(),
        )
        .expect("texture");

        let state = backend.shared.read();
        assert_host_buffer_placement(state.resources.buffers.get(&host).unwrap(), shared_heaps);

        let gpu_state = state.resources.buffers.get(&gpu).unwrap();
        assert_eq!(gpu_state.buffer.storageMode(), mtl::MTLStorageMode::Private);
        assert_eq!(gpu_state.is_device_allocated, shared_heaps);
        assert!(!gpu_state.placement.host_mapped());

        let tex_state = state.resources.textures.get(&tex).unwrap();
        assert_eq!(tex_state.texture.storageMode(), heap_mode);
        assert!(tex_state.is_heap_allocated);
        assert_eq!(
            plan.texture,
            if shared_heaps {
                TextureStorage::Shared
            } else {
                TextureStorage::Private
            }
        );
        drop(state);

        backend.destroy_device(handle);
    }

    /// Paravirtual Intel CI has no Metal 3 / Tier 2 device. Creating a runtime
    /// must return an error instead of aborting inside `newHeap:`.
    #[test]
    fn creating_device_does_not_abort_when_below_floor() {
        let mut backend = MetalBackend::new().unwrap();
        if !backend.enumerate_adapters().is_empty() {
            return;
        }
        let err = backend.create_device(0);
        assert!(
            err.is_err(),
            "a GPU below the Metal floor must return Err, not abort: {err:?}"
        );
    }

    /// Regression test for issue #162 (secondary concern): the sampler argument
    /// encoder's stride must match the 8-byte-per-slot assumption baked into
    /// `ARGUMENT_BUFFER_SIZE` and the sampler category layout.
    ///
    /// Before the fix, `sampler.rs` hardcoded `GPU_RESOURCE_ID_BYTES = 8` as the
    /// per-slot stride and wrote sampler GPU resource IDs via an unsafe pointer
    /// cast.  If Metal ever returned a different `encoded_length()` for a sampler
    /// argument encoder (e.g. on a future GPU family), the sampler slots would
    /// silently diverge from the buffer/texture slots, corrupting all bindless
    /// sampler reads.
    ///
    /// The fix:
    ///   1. A `sampler_encoder` (`MTLDataType::Sampler`) is created at device
    ///      construction and stored in `LogicalDevice`.
    ///   2. `sampler.rs` derives the stride from `mtl::u64_from_ns(sampler_encoder.encodedLength())`
    ///      and uses `set_argument_buffer` + `set_sampler_state` to write — the
    ///      same pattern as buffer and texture encoding.
    ///   3. Runtime creation asserts `encoded_length() == 8` and panics loudly if
    ///      the assumption is ever violated.
    ///
    /// This test verifies that a freshly-constructed device reports stride 8 for
    /// the sampler encoder, and that the stride exposed by `create_argument_encoders`
    /// matches the per-slot size implied by `ARGUMENT_BUFFER_SIZE`.
    #[test]
    fn test_sampler_encoder_stride() {
        use super::device::create_argument_encoders;
        use super::types::ARGUMENT_BUFFER_SIZE;

        let device = mtl::MTLCreateSystemDefaultDevice().expect("No Metal device available");
        let (buf_enc, tex_enc, si_enc, smp_enc, accel_enc) =
            create_argument_encoders(&device).expect("argument encoder strides");

        assert_eq!(
            mtl::u64_from_ns(smp_enc.encodedLength()),
            8,
            "sampler encoder stride is {}, expected 8",
            mtl::u64_from_ns(smp_enc.encodedLength())
        );
        assert_eq!(
            mtl::u64_from_ns(buf_enc.encodedLength()),
            mtl::u64_from_ns(smp_enc.encodedLength()),
            "buffer and sampler encoder strides differ"
        );
        assert_eq!(
            mtl::u64_from_ns(tex_enc.encodedLength()),
            mtl::u64_from_ns(smp_enc.encodedLength()),
            "texture and sampler encoder strides differ"
        );
        assert_eq!(
            mtl::u64_from_ns(si_enc.encodedLength()),
            mtl::u64_from_ns(smp_enc.encodedLength()),
            "storage-image and sampler encoder strides differ"
        );
        if device.supportsRaytracing() {
            let accel_enc = accel_enc.expect("ray-tracing device must have accel encoder");
            assert_eq!(
                mtl::u64_from_ns(accel_enc.encodedLength()),
                mtl::u64_from_ns(smp_enc.encodedLength()),
                "accel and sampler encoder strides differ"
            );
        }

        assert_eq!(
            ARGUMENT_BUFFER_SIZE % mtl::u64_from_ns(smp_enc.encodedLength()),
            0,
            "ARGUMENT_BUFFER_SIZE={ARGUMENT_BUFFER_SIZE} is not a multiple of \
             sampler stride={}",
            mtl::u64_from_ns(smp_enc.encodedLength())
        );
    }

    #[test]
    fn test_frame_table_reserves_storage_slots_zero_and_one() {
        let mut backend = MetalBackend::new().unwrap();
        let device = backend.create_device(0).unwrap();
        let buffer = backend
            .create_buffer(
                device,
                64,
                BufferKind::Scattered,
                None,
                crate::types::BufferFlags::empty(),
            )
            .unwrap();
        assert_eq!(
            backend.buffer_bindless_index(buffer),
            Some(crate::frame_table::FRAME_TABLE_USER_SLOT_BASE),
            "first user scattered buffer must start at slot 2 (selector+table reserved)"
        );
        backend.destroy_buffer(buffer);
        backend.destroy_device(device);
    }

    #[test]
    fn test_metal_buffer_operations() {
        let mut backend = MetalBackend::new().unwrap();
        let device = backend.create_device(0).unwrap();

        let buffer = backend
            .create_buffer(
                device,
                256,
                BufferKind::Scattered,
                None,
                crate::types::BufferFlags::empty(),
            )
            .unwrap();

        let data = [1u8, 2, 3, 4, 5, 6, 7, 8];
        backend.write_buffer(buffer, 0, &data).unwrap();

        backend.destroy_buffer(buffer);
        backend.destroy_device(device);
    }
}
