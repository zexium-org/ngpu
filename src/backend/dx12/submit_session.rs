//! Lock-free per-context submit session (Phase 5b-iv).
//!
//! Cloned at [`crate::context::Context::new`] under a brief global lock; recording + queue
//! submit never touch the global backend mutex.

use super::compute;
use super::frame_table::ContextFrameTable;
use super::types::{
    Dx12State, SharedBufferTable, SharedComputePipelineTable, SharedContextFrameTable,
    SharedContextMap, SharedLogicalDevice, SharedPipelineTable, SharedRenderTargetTable,
    SharedSamplerTable, SharedShaderTable, SharedSubmissionContext, SharedTextureTable,
};
use super::{ContextHandle, DeviceHandle, GraphCommand, SubmitSync};
use crate::sync::{MutexExt, RwLockExt};
use crate::timeline::TimelineValue;
use anyhow::{Context as _, Result};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;

/// Resource tables + device handles used by compute and render command recording.
pub struct Dx12RecordState<'a> {
    pub ld: &'a SharedLogicalDevice,
    pub devices: &'a HashMap<DeviceHandle, SharedLogicalDevice>,
    pub contexts: &'a SharedContextMap,
    pub frame_table: SharedContextFrameTable,
    pub buffers: &'a SharedBufferTable,
    pub shaders: &'a SharedShaderTable,
    pub pipelines: &'a SharedPipelineTable,
    pub compute_pipelines: &'a SharedComputePipelineTable,
    pub rt_pipelines: &'a super::types::SharedRayTracingPipelineTable,
    pub render_targets: &'a SharedRenderTargetTable,
    pub textures: &'a SharedTextureTable,
    #[expect(dead_code)]
    pub samplers: &'a SharedSamplerTable,
    pub accels: &'a super::types::SharedAccelTable,
    pub validation: crate::validation_env::Validation,
}

/// Cloned handles for one partition submit — no global backend lock required.
pub struct Dx12SubmitScope<'a> {
    /// Submitting context identity (fence lookups use [`Self::ctx_fence`]).
    pub ctx: ContextHandle,
    pub device_handle: DeviceHandle,
    pub sc: super::types::SharedSubmissionContext,
    pub record: Dx12RecordState<'a>,
    pub context_fences: &'a Arc<RwLock<HashMap<ContextHandle, super::types::ContextFenceEntry>>>,
    /// Per-context fence resolved once at scope construction (avoids repeated map lookups).
    pub ctx_fence: ID3D12Fence,
    /// Synthetic context for device-queue epoch stamps (compute style only).
    pub device_owner: Option<ContextHandle>,
}

impl<'a> Dx12SubmitScope<'a> {
    /// Session methods pass a redundant `ctx`; must match the scope's bound context.
    pub(crate) fn assert_ctx(&self, ctx: ContextHandle) {
        debug_assert_eq!(
            self.ctx, ctx,
            "ContextSubmitSession invoked with wrong context handle"
        );
    }

    pub const fn ld(&self) -> &'a SharedLogicalDevice {
        self.record.ld
    }

    pub const fn devices(&self) -> &'a HashMap<DeviceHandle, SharedLogicalDevice> {
        self.record.devices
    }

    pub const fn contexts(&self) -> &'a SharedContextMap {
        self.record.contexts
    }

    pub fn frame_table(&self) -> &ContextFrameTable {
        &self.record.frame_table
    }

    pub const fn buffers(&self) -> &'a SharedBufferTable {
        self.record.buffers
    }

    #[expect(dead_code)]
    pub const fn shaders(&self) -> &'a SharedShaderTable {
        self.record.shaders
    }

    #[expect(dead_code)]
    pub const fn pipelines(&self) -> &'a SharedPipelineTable {
        self.record.pipelines
    }

    pub const fn compute_pipelines(&self) -> &'a SharedComputePipelineTable {
        self.record.compute_pipelines
    }

    pub const fn rt_pipelines(&self) -> &'a super::types::SharedRayTracingPipelineTable {
        self.record.rt_pipelines
    }

    pub const fn render_targets(&self) -> &'a SharedRenderTargetTable {
        self.record.render_targets
    }

    pub const fn textures(&self) -> &'a SharedTextureTable {
        self.record.textures
    }

    #[expect(dead_code)]
    pub const fn samplers(&self) -> &'a SharedSamplerTable {
        self.record.samplers
    }

    pub const fn accels(&self) -> &'a super::types::SharedAccelTable {
        self.record.accels
    }
}

pub fn record_state_from_backend(
    state: &Dx12State,
    ctx: ContextHandle,
    device_handle: DeviceHandle,
) -> Result<Dx12RecordState<'_>> {
    let frame_table = Arc::clone(
        &state
            .contexts
            .map
            .read_unpoisoned()
            .get(&ctx)
            .with_context(|| format!("Invalid context handle {ctx}"))?
            .lock_unpoisoned()
            .frame_table,
    );
    Ok(Dx12RecordState {
        ld: state
            .devices
            .logical
            .get(&device_handle)
            .with_context(|| format!("Invalid device {device_handle}"))?,
        devices: &state.devices.logical,
        contexts: &state.contexts.map,
        frame_table,
        buffers: &state.resources.buffers,
        shaders: &state.resources.shaders,
        pipelines: &state.resources.pipelines,
        compute_pipelines: &state.resources.compute_pipelines,
        rt_pipelines: &state.resources.rt_pipelines,
        render_targets: &state.resources.render_targets,
        textures: &state.resources.textures,
        samplers: &state.resources.samplers,
        accels: &state.resources.accels,
        validation: state.validation,
    })
}

pub fn record_state_for_legacy_render(
    state: &Dx12State,
    device_handle: DeviceHandle,
) -> Result<Dx12RecordState<'_>> {
    let frame_table = super::frame_table::ensure_legacy_frame_table(state, device_handle)?;
    Ok(Dx12RecordState {
        ld: state
            .devices
            .logical
            .get(&device_handle)
            .with_context(|| format!("Invalid device {device_handle}"))?,
        devices: &state.devices.logical,
        contexts: &state.contexts.map,
        frame_table,
        buffers: &state.resources.buffers,
        shaders: &state.resources.shaders,
        pipelines: &state.resources.pipelines,
        compute_pipelines: &state.resources.compute_pipelines,
        rt_pipelines: &state.resources.rt_pipelines,
        render_targets: &state.resources.render_targets,
        textures: &state.resources.textures,
        samplers: &state.resources.samplers,
        accels: &state.resources.accels,
        validation: state.validation,
    })
}

/// Per-context submit session cloned at context creation.
pub struct Dx12SubmitSession {
    ctx: ContextHandle,
    device_handle: DeviceHandle,
    sc: SharedSubmissionContext,
    ld: SharedLogicalDevice,
    devices: Arc<HashMap<DeviceHandle, SharedLogicalDevice>>,
    contexts: SharedContextMap,
    frame_table: SharedContextFrameTable,
    context_fences: Arc<RwLock<HashMap<ContextHandle, super::types::ContextFenceEntry>>>,
    buffers: SharedBufferTable,
    shaders: SharedShaderTable,
    pipelines: SharedPipelineTable,
    compute_pipelines: SharedComputePipelineTable,
    rt_pipelines: super::types::SharedRayTracingPipelineTable,
    render_targets: SharedRenderTargetTable,
    textures: SharedTextureTable,
    samplers: SharedSamplerTable,
    accels: super::types::SharedAccelTable,
    device_owner_handle: Option<ContextHandle>,
    ctx_fence: ID3D12Fence,
    validation: crate::validation_env::Validation,
}

impl Dx12SubmitSession {
    pub fn clone_from_state(state: &Dx12State, ctx: ContextHandle) -> Result<Arc<Self>> {
        let sc = Arc::clone(
            state
                .contexts
                .map
                .read_unpoisoned()
                .get(&ctx)
                .with_context(|| format!("Invalid context handle {ctx}"))?,
        );
        let (device_handle, frame_table) = {
            let sc_guard = sc.lock_unpoisoned();
            (sc_guard.device, Arc::clone(&sc_guard.frame_table))
        };
        let ld = Arc::clone(
            state
                .devices
                .logical
                .get(&device_handle)
                .with_context(|| format!("Invalid device handle {device_handle}"))?,
        );
        let devices: HashMap<DeviceHandle, SharedLogicalDevice> = state
            .devices
            .logical
            .iter()
            .map(|(handle, device)| (*handle, Arc::clone(device)))
            .collect();
        let device_owner_handle = state.devices.owners.get(&device_handle).copied();
        let ctx_fence = state
            .contexts
            .fences
            .read_unpoisoned()
            .get(&ctx)
            .with_context(|| format!("Invalid context handle {ctx}"))?
            .1
            .clone();
        Ok(Arc::new(Self {
            ctx,
            device_handle,
            sc,
            ld,
            devices: Arc::new(devices),
            contexts: Arc::clone(&state.contexts.map),
            frame_table,
            context_fences: Arc::clone(&state.contexts.fences),
            buffers: Arc::clone(&state.resources.buffers),
            shaders: Arc::clone(&state.resources.shaders),
            pipelines: Arc::clone(&state.resources.pipelines),
            compute_pipelines: Arc::clone(&state.resources.compute_pipelines),
            rt_pipelines: Arc::clone(&state.resources.rt_pipelines),
            render_targets: Arc::clone(&state.resources.render_targets),
            textures: Arc::clone(&state.resources.textures),
            samplers: Arc::clone(&state.resources.samplers),
            accels: Arc::clone(&state.resources.accels),
            device_owner_handle,
            ctx_fence,
            validation: state.validation,
        }))
    }

    fn scope(&self) -> Dx12SubmitScope<'_> {
        Dx12SubmitScope {
            ctx: self.ctx,
            device_handle: self.device_handle,
            sc: std::sync::Arc::clone(&self.sc),
            record: Dx12RecordState {
                ld: &self.ld,
                devices: &self.devices,
                contexts: &self.contexts,
                frame_table: Arc::clone(&self.frame_table),
                buffers: &self.buffers,
                shaders: &self.shaders,
                pipelines: &self.pipelines,
                compute_pipelines: &self.compute_pipelines,
                rt_pipelines: &self.rt_pipelines,
                render_targets: &self.render_targets,
                textures: &self.textures,
                samplers: &self.samplers,
                accels: &self.accels,
                validation: self.validation,
            },
            context_fences: &self.context_fences,
            ctx_fence: self.ctx_fence.clone(),
            device_owner: self.device_owner_handle,
        }
    }
}

impl crate::backend::ContextSubmitSession for Dx12SubmitSession {
    fn submit_graph(
        &self,
        ctx: ContextHandle,
        commands: &[GraphCommand],
        sync: Option<&SubmitSync>,
    ) -> Result<TimelineValue> {
        let scope = self.scope();
        scope.assert_ctx(ctx);
        compute::submit_graph_with_scope(&scope, scope.ctx, commands, sync)
    }
}
