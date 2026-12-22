//! Ray-tracing pipelines (`TraceRays` / `DispatchRays`) with an internal SBT.

use crate::backend::{GpuRayTracingPipelineDesc, RayTracingPipelineHandle, SharedBackend};
use crate::error::Result;
use crate::runtime::Runtime;
use crate::shader::ShaderModule;
use std::sync::Arc;

/// DX12 payload cap; keep payloads within it for Vulkan portability.
pub const MAX_RAY_PAYLOAD_BYTES: u32 = 128;

/// Triangle-hit RT pipeline (raygen/miss/closest-hit), backend SBT.
/// Bind like compute from the raygen signature. Recursion depth 1.
pub struct RayTracingPipeline {
    _device: Runtime,
    backend: SharedBackend,
    pub(crate) handle: RayTracingPipelineHandle,
}

/// Shader modules for [`crate::api::Device::create_ray_tracing_pipeline`].
pub struct RayTracingPipelineDesc<'a> {
    /// `[ngpu_raygen]` / `rgen_main` module.
    pub raygen: &'a ShaderModule,
    /// `[ngpu_miss]` / `rmiss_main` module.
    pub miss: &'a ShaderModule,
    /// `[ngpu_closesthit]` / `rchit_main` module.
    pub closest_hit: &'a ShaderModule,
}

impl RayTracingPipeline {
    /// Create an RT pipeline when [`crate::runtime::RuntimeFeatures::RAY_TRACING_PIPELINES`] is set.
    ///
    /// # Errors
    /// Operation fails.
    pub fn new(device: &Runtime, desc: &RayTracingPipelineDesc<'_>) -> Result<Self> {
        Self::new_with_label(device, desc, None)
    }

    /// [`Self::new`] with an optional GPU-debugger label.
    ///
    /// # Errors
    /// Operation fails.
    pub fn new_with_label(
        device: &Runtime,
        desc: &RayTracingPipelineDesc<'_>,
        label: Option<&str>,
    ) -> Result<Self> {
        if !(device
            .capabilities()
            .features
            .contains(crate::runtime::RuntimeFeatures::RAY_TRACING_PIPELINES))
        {
            return Err(crate::error::NgpuError::Validation(
                "this adapter does not support ray tracing pipelines \
             (RuntimeFeatures::RAY_TRACING_PIPELINES is clear). \
             hint: use inline RayQuery in a [ngpu_compute] kernel when RAY_QUERY is set \
             (all Metal RT, many iGPUs). Full TraceRays needs Vulkan VK_KHR_ray_tracing_pipeline \
             or DXR. Query device.capabilities().features."
                    .to_string(),
            ));
        }
        tracing::debug!(?label, "Creating ray tracing pipeline");
        let backend = &device.inner.backend;
        let handle = backend
            .create_ray_tracing_pipeline(
                device.inner.handle,
                GpuRayTracingPipelineDesc {
                    raygen: desc.raygen.handle,
                    miss: desc.miss.handle,
                    closest_hit: desc.closest_hit.handle,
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
