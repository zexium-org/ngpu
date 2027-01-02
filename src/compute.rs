//! Compute pipeline management.

use crate::backend::{ComputePipelineHandle, SharedBackend};
use crate::error::Result;
use crate::runtime::Runtime;
use crate::shader::ShaderModule;
use std::sync::Arc;

/// Native PSO lifetime shared with recorded commands.
pub struct ComputePipelineGpu {
    backend: SharedBackend,
    handle: ComputePipelineHandle,
}

impl Drop for ComputePipelineGpu {
    fn drop(&mut self) {
        tracing::trace!("Destroying compute pipeline");
        {
            let backend = &self.backend;
            backend.destroy_compute_pipeline(self.handle);
        }
    }
}

/// Compute pipeline; recording keeps its GPU lifetime alive.
pub struct ComputePipeline {
    _device: Runtime,
    pub(crate) handle: ComputePipelineHandle,
    /// Owns the backend pipeline; destroys it on last drop.
    _gpu: Arc<ComputePipelineGpu>,
}

impl ComputePipeline {
    /// Create with optional debug label (applied on Metal).
    ///
    /// # Errors
    /// Shader reflection or backend pipeline creation fails.
    pub fn new_with_label(
        device: &Runtime,
        compute_shader: &ShaderModule<'_, impl crate::shader::ShaderStage>,
        label: Option<&str>,
    ) -> Result<Self> {
        tracing::debug!(?label, "Creating compute pipeline");

        let seeded = {
            #[cfg(any(feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
            let _st = crate::shader_timing::scope("compute.slang_unlocked", label.unwrap_or(""));
            compile_compute_stage_unlocked(device, compute_shader)?
        };
        let prepared = if seeded.is_some() {
            None
        } else {
            let job = device
                .inner
                .backend
                .unlocked_compute_prepare(compute_shader.handle());
            job.map(|job| job())
                .transpose()
                .map_err(crate::error::NgpuError::from_backend)?
        };

        let backend = &device.inner.backend;
        if let Some((bytecode, reflection)) = seeded {
            backend
                .seed_compute_stage(compute_shader.handle(), &bytecode, reflection)
                .map_err(crate::error::NgpuError::from_backend)?;
        }
        if let Some(prepared) = prepared {
            backend
                .seed_compute_pipeline(compute_shader.handle(), prepared)
                .map_err(crate::error::NgpuError::from_backend)?;
        }

        let handle = {
            let _tz = crate::tracy_zone!("ngpu.compute_pipeline.create_pso");
            backend
                .create_compute_pipeline(device.inner.handle, compute_shader.handle(), label)
                .map_err(crate::error::NgpuError::from_backend)?
        };

        tracing::debug!("Compute pipeline created");

        Ok(Self {
            _device: device.clone(),
            handle,
            _gpu: Arc::new(ComputePipelineGpu {
                backend: Arc::clone(&device.inner.backend),
                handle,
            }),
        })
    }
}

/// Compile without the backend lock; `None` (no Slang target/session)
/// falls back to compiling under the lock at PSO creation.
fn compile_compute_stage_unlocked(
    device: &Runtime,
    shader: &ShaderModule<'_, impl crate::shader::ShaderStage>,
) -> Result<Option<(Vec<u8>, crate::slang::ShaderReflection)>> {
    let target = {
        let backend = &device.inner.backend;
        backend.compute_shader_target()
    };
    let Some(target) = target else {
        return Ok(None);
    };

    let compiler = if let Some(compiler) = device.inner.slang.get() {
        Arc::clone(compiler)
    } else {
        let created = match crate::slang::SlangCompiler::new() {
            Ok(compiler) => Arc::new(compiler),
            Err(err) => {
                tracing::debug!(
                    ?err,
                    "frontend Slang init failed; compute compile stays under the backend lock"
                );
                return Ok(None);
            }
        };
        let _ = device.inner.slang.set(Arc::clone(&created));
        device.inner.slang.get().cloned().unwrap_or(created)
    };

    let path_refs: Vec<&str> = shader
        .search_paths()
        .iter()
        .map(std::string::String::as_str)
        .collect();
    let mut extra_defines: Vec<(&str, &str)> = shader
        .defines()
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let caps = device.capabilities();
    if caps.features.intersects(
        crate::runtime::RuntimeFeatures::RAY_QUERY
            | crate::runtime::RuntimeFeatures::RAY_TRACING_PIPELINES,
    ) && extra_defines.iter().all(|(k, _)| *k != "NGPU_RAY_QUERY")
    {
        extra_defines.push(("NGPU_RAY_QUERY", "1"));
    }
    let result = compiler.compile_bindless_with_reflection_effective(
        shader.source(),
        shader.effective_source(),
        target,
        &[("cs_main", crate::slang::SlangStage::Compute)],
        &path_refs,
        &extra_defines,
        shader.layout_checks(),
        shader.optimization_level(),
    )?;

    let mut reflection = result.reflection;
    if reflection.push_constant_categories.is_empty() {
        reflection.push_constant_categories =
            crate::slang::virtual_main::extract_push_constant_categories(shader.source());
    }
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    if reflection.push_constant_slot_kinds.is_empty() {
        reflection.push_constant_slot_kinds =
            crate::slang::virtual_main::extract_push_constant_slot_kinds(shader.source());
    }

    Ok(Some((result.shader.data, reflection)))
}
