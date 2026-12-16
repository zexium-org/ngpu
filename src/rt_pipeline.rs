//! Ray-tracing pipelines (`TraceRays` / `DispatchRays`) with an internal SBT.

use crate::backend::{GpuBackend, GpuRayTracingPipelineDesc, RayTracingPipelineHandle};
use crate::runtime::Runtime;
use crate::shader::ShaderModule;
use crate::sync::MutexExt;
use anyhow::Result;
use std::sync::{Arc, Mutex};

/// DX12 `D3D12_RAYTRACING_SHADER_CONFIG::MaxPayloadSizeInBytes`.
///
/// Vulkan does not impose this cap at pipeline create (the SPIR-V payload type
/// sizes the storage). Keep shader payloads at or below this size so the same
/// Slang source works on both backends.
pub const MAX_RAY_PAYLOAD_BYTES: u32 = 128;

/// Triangle-hit ray-tracing pipeline (one raygen, one miss, one closest-hit).
///
/// The shader-binding table is allocated and filled by the backend. Bind resources
/// on [`crate::api::RayTracingPass::trace_rays`] the same way as a compute node (bindless slots
/// from the **raygen** signature).
///
/// Recursion depth is 1 (`TraceRay` from a hit shader is not supported). DX12
/// payloads must fit in [`MAX_RAY_PAYLOAD_BYTES`]; Vulkan uses the shader-declared
/// payload size.
pub struct RayTracingPipeline {
    _device: Runtime,
    backend: Arc<Mutex<Box<dyn GpuBackend>>>,
    pub(crate) handle: RayTracingPipelineHandle,
}

/// Shader modules for [`RayTracingPipeline::new`].
///
/// All three modules may be the same [`ShaderModule`] when raygen, miss, and
/// closest-hit live in one Slang source.
pub struct RayTracingPipelineDesc<'a> {
    /// `[ngpu_raygen]` / `rgen_main` module.
    pub raygen: &'a ShaderModule,
    /// `[ngpu_miss]` / `rmiss_main` module.
    pub miss: &'a ShaderModule,
    /// `[ngpu_closesthit]` / `rchit_main` module.
    pub closest_hit: &'a ShaderModule,
}

impl RayTracingPipeline {
    /// Create an RT pipeline when [`crate::RuntimeFeatures::RAY_TRACING_PIPELINES`] is set.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn new(device: &Runtime, desc: &RayTracingPipelineDesc<'_>) -> Result<Self> {
        Self::new_with_label(device, desc, None)
    }

    /// [`Self::new`] with an optional GPU-debugger label.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn new_with_label(
        device: &Runtime,
        desc: &RayTracingPipelineDesc<'_>,
        label: Option<&str>,
    ) -> Result<Self> {
        anyhow::ensure!(
            device
                .capabilities()
                .features
                .contains(crate::RuntimeFeatures::RAY_TRACING_PIPELINES),
            "this adapter does not support ray tracing pipelines \
             (RuntimeFeatures::RAY_TRACING_PIPELINES is clear). \
             hint: use inline RayQuery in a [ngpu_compute] kernel when RAY_QUERY is set \
             (all Metal RT, many iGPUs). Full TraceRays needs Vulkan VK_KHR_ray_tracing_pipeline \
             or DXR. Query device.capabilities().features."
        );
        tracing::debug!(?label, "Creating ray tracing pipeline");
        let mut backend = device.inner.backend.lock_unpoisoned();
        let handle = backend.create_ray_tracing_pipeline(
            device.inner.handle,
            GpuRayTracingPipelineDesc {
                raygen: desc.raygen.handle,
                miss: desc.miss.handle,
                closest_hit: desc.closest_hit.handle,
            },
            label,
        )?;
        drop(backend);
        Ok(Self {
            _device: device.clone(),
            backend: Arc::clone(&device.inner.backend),
            handle,
        })
    }
}

impl Drop for RayTracingPipeline {
    fn drop(&mut self) {
        if let Ok(mut backend) = self.backend.lock() {
            backend.destroy_ray_tracing_pipeline(self.handle);
        }
    }
}
