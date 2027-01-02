//! Ray-tracing pipelines (`TraceRays` / `DispatchRays`) with an internal SBT.
//!
//! This module stays at `src/` top level, outside `api::pipeline`
//! and `pipeline/`: it depends on neither graphics nor the render
//! pipeline machinery, only on shader modules and the backend, so
//! grouping it with graphics pipelines would invent a dependency
//! that does not exist. Its descriptor is re-exported flat at
//! `api::pipeline::RayTracingPipelineDesc` like every other public type.

use crate::api::brand::RayTracingPipelinesCap;
use crate::backend::{GpuRayTracingPipelineDesc, RayTracingPipelineHandle, SharedBackend};
use crate::error::Result;
use crate::runtime::Runtime;
use crate::shader::{ClosestHitStage, MissStage, RayGenStage, ShaderModule};
use std::sync::Arc;

/// Triangle-hit RT pipeline (raygen/miss/closest-hit), backend SBT.
/// Bind like compute from the raygen signature.
pub struct RayTracingPipeline {
    _device: Runtime,
    backend: SharedBackend,
    pub(crate) handle: RayTracingPipelineHandle,
}

/// Shader modules for [`crate::api::device::Device::create_ray_tracing_pipeline`].
///
/// Contract: triangle hit group only (no any-hit, intersection, or
/// callable shaders); hit attributes are the built-in barycentrics
/// (`float2`, 8 bytes); trace recursion depth is 1, so miss and
/// closest-hit shaders must not call `TraceRay`. The payload struct
/// must be the same type in all three stages; its size is derived
/// from shader reflection, not capped by ngpu — the device limit
/// applies and exceeding it fails pipeline creation.
pub struct RayTracingPipelineDesc<'d, 'a> {
    /// Optional GPU-debugger label.
    pub label: Option<&'a str>,
    /// `[ngpu_raygen]` / `rgen_main` module.
    pub raygen: &'a ShaderModule<'d, RayGenStage>,
    /// `[ngpu_miss]` / `rmiss_main` module.
    pub miss: &'a ShaderModule<'d, MissStage>,
    /// `[ngpu_closesthit]` / `rchit_main` module.
    pub closest_hit: &'a ShaderModule<'d, ClosestHitStage>,
}

impl RayTracingPipeline {
    /// Create an RT pipeline; `cap` proves
    /// [`crate::runtime::RuntimeFeatures::RAY_TRACING_PIPELINES`].
    ///
    /// # Errors
    /// Shader reflection or backend pipeline creation fails.
    pub fn new<'d>(
        device: &Runtime,
        // Capability proven by the token; no feature check here.
        _cap: RayTracingPipelinesCap<'d>,
        desc: &RayTracingPipelineDesc<'d, '_>,
    ) -> Result<Self> {
        let label = desc.label;
        tracing::debug!(?label, "Creating ray tracing pipeline");
        let backend = &device.inner.backend;
        let handle = backend
            .create_ray_tracing_pipeline(
                device.inner.handle,
                GpuRayTracingPipelineDesc {
                    raygen: desc.raygen.handle(),
                    miss: desc.miss.handle(),
                    closest_hit: desc.closest_hit.handle(),
                },
                label,
            )
            .map_err(crate::error::NgpuError::from_backend)?;
        Ok(Self {
            _device: device.clone(),
            backend: Arc::clone(&device.inner.backend),
            handle,
        })
    }
}

impl Drop for RayTracingPipeline {
    fn drop(&mut self) {
        {
            let backend = &self.backend;
            backend.destroy_ray_tracing_pipeline(self.handle);
        }
    }
}
