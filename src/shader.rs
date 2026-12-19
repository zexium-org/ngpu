//! Shader module management.
//!
//! Ngpu provides two ways to work with shaders:
//!
//! 1. **Built-in shaders** (`shader::builtins`) - Complete, self-contained shaders
//!    for common use cases. No imports, no file system access needed.
//!
//! 2. **Shader libraries** - Reusable Slang modules that your shaders can import.
//!    The `ngpu` library is registered by default on every device.
//!
//! # Using Shader Libraries
//!
//! Shaders can import registered libraries:
//!
//! ```slang
//! import ngpu;  // Uses the built-in ngpu library
//!
//! [shader("vertex")]
//! FullscreenVarying vs_main(FullscreenVertex input) {
//!     return vs_fullscreen(input);
//! }
//!
//! [shader("fragment")]
//! float4 fs_main(FullscreenVarying input) : SV_Target {
//!     return float4(rainbow(input.uv.x), 1.0);
//! }
//! ```
//!
//! # Custom Libraries
//!
//! Register your own libraries with [`Runtime::register_library`](crate::api::Runtime::register_library):
//!
//! ```rust,ignore
//! use ngpu::api::ShaderLibrary;
//!
//! device.register_library(ShaderLibrary::from_source("myutils", r#"
//!     module myutils;
//!     public float3 my_effect() { return float3(1, 0, 0); }
//! "#))?;
//!
//! // Now your shaders can use: import myutils;
//! ```

use crate::backend::{ShaderHandle, SharedBackend};
use crate::error::Result;
use crate::runtime::Runtime;
use crate::slang::{GpuType, LayoutCheck, OwnedLayoutCheck};
use crate::types::OptimizationLevel;
use anyhow::Context;
use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

/// Internal compile marker for a kernel whose dispatch boundaries are observable
/// floating-point rounding points.
#[cfg(any(test, all(target_os = "macos", feature = "metal")))]
pub(crate) const PRECISE_MATH_DEFINE: &str = "_NGPU_PRECISE_MATH";

/// Define carrying the device subgroup width, unless the caller already set it.
pub(crate) const SUBGROUP_WIDTH_DEFINE: &str = "NGPU_SUBGROUP_WIDTH";

/// The compile inputs a [`ShaderModule`] was built from.
///
/// Retained by every module so ngpu can compile *variants* of a shader after the fact.
/// Cheap to share: every field is an `Arc`.
pub(crate) struct ShaderProvenance {
    /// Author-facing Slang after optional `GpuType` preamble (before virtual-main rewrite).
    pub(crate) source: Arc<str>,
    /// Library + extra search paths recorded at construction (not re-merged on variants).
    pub(crate) search_paths: Arc<[String]>,
    pub(crate) defines: Arc<[(String, String)]>,
    pub(crate) optimization_level: crate::types::OptimizationLevel,
    pub(crate) layout_checks: Arc<[OwnedLayoutCheck]>,
}

impl ShaderProvenance {
    const fn new(
        source: Arc<str>,
        search_paths: Arc<[String]>,
        defines: Arc<[(String, String)]>,
        optimization_level: crate::types::OptimizationLevel,
        layout_checks: Arc<[OwnedLayoutCheck]>,
    ) -> Self {
        Self {
            source,
            search_paths,
            defines,
            optimization_level,
            layout_checks,
        }
    }

    /// This module's defines with `extra_defines` merged in (matching keys are overridden).
    pub(crate) fn merged_defines(&self, extra_defines: &[(&str, &str)]) -> Vec<(String, String)> {
        let mut merged: Vec<(String, String)> = self.defines.iter().cloned().collect();
        for &(key, value) in extra_defines {
            if let Some(existing) = merged.iter_mut().find(|(k, _)| k == key) {
                existing.1 = value.to_string();
            } else {
                merged.push((key.to_string(), value.to_string()));
            }
        }
        merged
    }
}

/// `defines` plus the facts of `device` that generated kernels test at compile time,
/// unless the caller already set them.
fn with_device_defines(
    device: &Runtime,
    defines: Arc<[(String, String)]>,
) -> Arc<[(String, String)]> {
    let width_define = SUBGROUP_WIDTH_DEFINE;
    let Some(width) = device.capabilities().subgroup_width else {
        return defines;
    };
    if defines.iter().any(|(k, _)| k == width_define) {
        return defines;
    }
    let mut merged = defines.to_vec();
    merged.push((width_define.to_string(), width.to_string()));
    merged.into()
}

/// A compiled shader module.
pub struct ShaderModule {
    device: Runtime,
    backend: SharedBackend,
    pub(crate) handle: ShaderHandle,
    /// Everything needed to compile this module again (or a variant of it).
    provenance: Arc<ShaderProvenance>,
    /// Post-virtual-main source, filled on first compile / [`Self::effective_source`].
    effective_source: OnceLock<Arc<str>>,
}

impl ShaderModule {
    /// Create a shader module from Slang source.
    ///
    /// The source is compiled using Slang and can import any registered
    /// shader libraries (including the built-in `ngpu` library).
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use ngpu::api::ShaderModule;
    ///
    /// let shader = ShaderModule::from_slang(&device, r#"
    ///     import ngpu;
    ///
    ///     [shader("vertex")]
    ///     FullscreenVarying vs_main(FullscreenVertex input) {
    ///         return vs_fullscreen(input);
    ///     }
    ///
    ///     [shader("fragment")]
    ///     float4 fs_main(FullscreenVarying input) : SV_Target {
    ///         return float4(rainbow(input.uv.x), 1.0);
    ///     }
    /// "#)?;
    /// # Ok::<(), ngpu::api::NgpuError>(())
    /// ```
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn from_slang(device: &Runtime, source: &str) -> Result<Self> {
        Self::from_slang_with_options(device, source, &[], &[], OptimizationLevel::default(), &[])
    }

    #[cfg(test)]
    pub(crate) fn from_slang_with_arithmetic(
        device: &Runtime,
        source: &str,
        precise: bool,
    ) -> Result<Self> {
        let defines = precise.then_some((PRECISE_MATH_DEFINE, "1"));
        Self::from_slang_with_options(
            device,
            source,
            &[],
            defines.as_slice(),
            OptimizationLevel::default(),
            &[],
        )
    }

    /// Create a shader module after injecting Slang declarations generated from Rust GPU types.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn from_slang_with_gpu_types(
        device: &Runtime,
        source: &str,
        gpu_types: &[GpuType<'_>],
    ) -> Result<Self> {
        Self::from_slang_with_gpu_types_and_options(
            device,
            source,
            &[],
            &[],
            OptimizationLevel::default(),
            &[],
            gpu_types,
        )
    }

    /// Create a shader module with additional search paths.
    ///
    /// This is useful when your shaders also need to access modules from
    /// additional filesystem directories, beyond the registered libraries.
    ///
    /// Registered libraries are always included automatically.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use ngpu::api::ShaderModule;
    ///
    /// // Shader can import from both registered libraries AND the "my_project" directory
    /// let shader = ShaderModule::from_slang_with_paths(
    ///     &device,
    ///     source,
    ///     &["my_project/shaders"],
    /// )?;
    /// ```
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn from_slang_with_paths(
        device: &Runtime,
        source: &str,
        extra_paths: &[&str],
    ) -> Result<Self> {
        Self::from_slang_with_options(
            device,
            source,
            extra_paths,
            &[],
            OptimizationLevel::default(),
            &[],
        )
    }

    /// Create a shader module with search paths and preprocessor defines.
    ///
    /// Use for shader variants like MSAA (`msaa`, `msaa8`, `msaa16`).
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn from_slang_with_paths_and_defines(
        device: &Runtime,
        source: &str,
        extra_paths: &[&str],
        defines: &[(&str, &str)],
    ) -> Result<Self> {
        Self::from_slang_with_options(
            device,
            source,
            extra_paths,
            defines,
            OptimizationLevel::default(),
            &[],
        )
    }

    /// Create a shader module with full control over compilation options.
    ///
    /// `layout_checks` declares Rust struct layouts to validate against Slang reflection.
    /// Validation only runs when the runtime's [`crate::validation_env::Validation`] enables layout checks
    /// (by default `NGPU_VALIDATE_LAYOUTS` or `NGPU_VALIDATION=layout`); otherwise the
    /// checks are ignored (zero cost). Pass `&[]` when no validation is needed.
    ///
    /// Use `OptimizationLevel::None` to disable compiler optimizations for
    /// shaders that hit driver bugs on software renderers (e.g. lavapipe).
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn from_slang_with_options(
        device: &Runtime,
        source: &str,
        extra_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
        layout_checks: &[LayoutCheck<'_>],
    ) -> Result<Self> {
        Self::from_slang_with_gpu_types_and_options(
            device,
            source,
            extra_paths,
            defines,
            optimization_level,
            layout_checks,
            &[],
        )
    }

    /// Create a shader module with full options and Rust-generated Slang struct declarations.
    ///
    /// Generated types are always reflection-validated. Authored `layout_checks` retain their
    /// existing opt-in validation behavior.
    /// Compile `source` and always validate `gpu_types` without injecting their declarations.
    ///
    /// Use this when the types already exist in `source` or an imported shader library
    /// (for example after [`crate::api::ShaderLibrary::from_source_with_gpu_types`]).
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn validate_existing_gpu_types(
        device: &Runtime,
        source: &str,
        gpu_types: &[GpuType<'_>],
    ) -> Result<()> {
        let mut generated_checks = Vec::with_capacity(gpu_types.len());
        let mut names = std::collections::HashSet::with_capacity(gpu_types.len());
        for gpu_type in gpu_types {
            if !names.insert(gpu_type.type_name) {
                return Err(crate::error::NgpuError::Validation(format!(
                    "duplicate generated GpuType `{}`",
                    gpu_type.type_name
                )));
            }
            generated_checks.push(gpu_type.generate()?.check);
        }
        if generated_checks.is_empty() {
            return Ok(());
        }

        let library_paths = device
            .get_shader_search_paths()
            .context("Failed to prepare shader library paths")
            .map_err(crate::error::NgpuError::from_backend)?;
        let all_paths: Vec<String> = library_paths
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let path_refs: Vec<&str> = all_paths.iter().map(std::string::String::as_str).collect();

        let backend = &device.inner.backend;
        let handle = backend
            .create_shader_with_checks(
                device.inner.handle,
                source,
                &path_refs,
                &[],
                OptimizationLevel::default(),
                generated_checks,
            )
            .map_err(crate::error::NgpuError::from_backend)?;
        backend.destroy_shader(handle);
        Ok(())
    }

    /// # Errors
    /// Returns an error if the operation fails.
    pub fn from_slang_with_gpu_types_and_options(
        device: &Runtime,
        source: &str,
        extra_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
        layout_checks: &[LayoutCheck<'_>],
        gpu_types: &[GpuType<'_>],
    ) -> Result<Self> {
        let mut generated_source = String::new();
        let mut generated_checks = Vec::with_capacity(gpu_types.len());
        let mut names = std::collections::HashSet::with_capacity(gpu_types.len());
        for gpu_type in gpu_types {
            if !names.insert(gpu_type.type_name) {
                return Err(crate::error::NgpuError::Validation(format!(
                    "duplicate generated GpuType `{}`",
                    gpu_type.type_name
                )));
            }
            let generated = gpu_type.generate()?;
            generated_source.push_str(&generated.source);
            generated_source.push('\n');
            generated_checks.push(generated.check);
        }
        let effective_source;
        let source = if generated_source.is_empty() {
            source
        } else {
            generated_source.push_str("#line 1 \"shader.slang\"\n");
            generated_source.push_str(source);
            effective_source = generated_source;
            effective_source.as_str()
        };

        let validate_authored = device
            .validation()
            .contains(crate::validation_env::Validation::LAYOUT)
            && !layout_checks.is_empty();
        let validate = validate_authored || !generated_checks.is_empty();

        tracing::debug!(
            source_len = source.len(),
            extra_paths = extra_paths.len(),
            defines = defines.len(),
            layout_checks = layout_checks.len(),
            generated_types = gpu_types.len(),
            validate,
            ?optimization_level,
            "Compiling shader module"
        );

        let library_paths = device
            .get_shader_search_paths()
            .context("Failed to prepare shader library paths")
            .map_err(crate::error::NgpuError::from_backend)?;

        let all_paths: Vec<String> = library_paths
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .chain(extra_paths.iter().map(std::string::ToString::to_string))
            .collect();

        let owned_defines: Vec<(String, String)> = defines
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        let mut owned_checks = generated_checks;
        if validate_authored {
            owned_checks.extend(
                layout_checks
                    .iter()
                    .map(OwnedLayoutCheck::from_layout_check),
            );
        }

        Self::create_retained(
            device,
            Arc::from(source),
            all_paths.into(),
            owned_defines.into(),
            optimization_level,
            owned_checks.into(),
        )
    }

    /// New module with extra preprocessor defines merged into this module's defines.
    ///
    /// Keys in `extra_defines` override matching keys. Source, search paths (including
    /// registered libraries), optimization level, and layout checks are reused. The
    /// original module is unchanged.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn variant(&self, extra_defines: &[(&str, &str)]) -> Result<Self> {
        Self::from_provenance(&self.device, &self.provenance, extra_defines)
    }

    /// Compile a module from another module's retained inputs plus `extra_defines`.
    ///
    /// This is [`Self::variant`] over borrowed provenance instead of a module.
    pub(crate) fn from_provenance(
        device: &Runtime,
        provenance: &ShaderProvenance,
        extra_defines: &[(&str, &str)],
    ) -> Result<Self> {
        Self::create_retained(
            device,
            Arc::clone(&provenance.source),
            Arc::clone(&provenance.search_paths),
            provenance.merged_defines(extra_defines).into(),
            provenance.optimization_level,
            Arc::clone(&provenance.layout_checks),
        )
    }

    fn create_retained(
        device: &Runtime,
        source: Arc<str>,
        search_paths: Arc<[String]>,
        defines: Arc<[(String, String)]>,
        optimization_level: crate::types::OptimizationLevel,
        layout_checks: Arc<[OwnedLayoutCheck]>,
    ) -> Result<Self> {
        let defines = with_device_defines(device, defines);
        let path_refs: Vec<&str> = search_paths
            .iter()
            .map(std::string::String::as_str)
            .collect();
        let define_refs: Vec<(&str, &str)> = defines
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();

        let backend = &device.inner.backend;
        let handle = if layout_checks.is_empty() {
            backend
                .create_shader_with_paths(
                    device.inner.handle,
                    source.as_ref(),
                    &path_refs,
                    &define_refs,
                    optimization_level,
                )
                .map_err(crate::error::NgpuError::from_backend)?
        } else {
            backend
                .create_shader_with_checks(
                    device.inner.handle,
                    source.as_ref(),
                    &path_refs,
                    &define_refs,
                    optimization_level,
                    layout_checks.to_vec(),
                )
                .map_err(crate::error::NgpuError::from_backend)?
        };

        tracing::debug!("Shader module created");

        Ok(Self {
            device: device.clone(),
            backend: Arc::clone(&device.inner.backend),
            handle,
            provenance: Arc::new(ShaderProvenance::new(
                source,
                search_paths,
                defines,
                optimization_level,
                layout_checks,
            )),
            effective_source: OnceLock::new(),
        })
    }

    pub(crate) fn source(&self) -> &str {
        &self.provenance.source
    }

    pub(crate) fn search_paths(&self) -> &[String] {
        &self.provenance.search_paths
    }

    pub(crate) fn defines(&self) -> &[(String, String)] {
        &self.provenance.defines
    }

    pub(crate) fn optimization_level(&self) -> crate::types::OptimizationLevel {
        self.provenance.optimization_level
    }

    pub(crate) fn layout_checks(&self) -> &[OwnedLayoutCheck] {
        &self.provenance.layout_checks
    }

    /// Post-virtual-main translation unit, computed once per module.
    pub(crate) fn effective_source(&self) -> &str {
        self.effective_source
            .get_or_init(|| {
                match crate::slang::virtual_main::effective_slang_source_for_compile(
                    &self.provenance.source,
                ) {
                    Cow::Borrowed(_) => Arc::clone(&self.provenance.source),
                    Cow::Owned(transformed) => Arc::from(transformed),
                }
            })
            .as_ref()
    }

    #[cfg(test)]
    pub(crate) fn effective_source_arc(&self) -> Arc<str> {
        self.effective_source();
        Arc::clone(self.effective_source.get().expect("initialized above"))
    }
}

impl Drop for ShaderModule {
    fn drop(&mut self) {
        tracing::trace!("Destroying shader module");
        {
            let backend = &self.backend;
            backend.destroy_shader(self.handle);
        }
    }
}

/// Built-in shaders for common use cases.
///
/// All shaders are written in Slang (HLSL-like syntax).
pub mod builtins {
    /// Simple 2D vertex + fragment shader for colored vertices.
    pub const VERTEX_COLOR_2D: &str = r#"
struct VertexInput {
    float2 position : POSITION;
    float4 color : COLOR;
};

struct VertexOutput {
    float4 position : SV_Position;
    float4 color : COLOR;
};

[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
    VertexOutput output;
    output.position = float4(input.position, 0.0, 1.0);
    output.color = input.color;
    return output;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target {
    return input.color;
}
"#;

    /// Simple solid color fragment shader.
    pub const SOLID_COLOR: &str = r#"
struct VertexInput {
    float2 position : POSITION;
};

struct VertexOutput {
    float4 position : SV_Position;
};

cbuffer Uniforms {
    float4 color;
};

[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
    VertexOutput output;
    output.position = float4(input.position, 0.0, 1.0);
    return output;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target {
    return color;
}
"#;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mock::MockBackend;
    use crate::compute::ComputePipeline;

    fn mock_runtime() -> Runtime {
        Runtime::from_backend(Box::new(MockBackend::new())).expect("mock device")
    }

    #[test]
    fn variant_merges_defines_and_keeps_original() {
        let device = mock_runtime();
        let base = ShaderModule::from_slang_with_paths_and_defines(
            &device,
            "void main() {}",
            &[],
            &[("A", "1"), ("B", "2")],
        )
        .expect("shader");
        let variant = base.variant(&[("B", "9"), ("C", "3")]).expect("variant");

        assert_ne!(base.handle, variant.handle);
        assert_eq!(
            base.defines(),
            &[
                ("A".to_string(), "1".to_string()),
                ("B".to_string(), "2".to_string())
            ]
        );
        assert_eq!(
            variant.defines(),
            &[
                ("A".to_string(), "1".to_string()),
                ("B".to_string(), "9".to_string()),
                ("C".to_string(), "3".to_string()),
            ]
        );
        assert_eq!(variant.source(), base.source());
        assert_eq!(variant.search_paths(), base.search_paths());
    }

    #[test]
    fn precise_arithmetic_marker_survives_variants() {
        let device = mock_runtime();
        let precise = ShaderModule::from_slang_with_arithmetic(&device, "void main() {}", true)
            .expect("precise shader");
        let relaxed = ShaderModule::from_slang_with_arithmetic(&device, "void main() {}", false)
            .expect("relaxed shader");
        let marked = |module: &ShaderModule| {
            module
                .defines()
                .iter()
                .any(|(name, _)| name == PRECISE_MATH_DEFINE)
        };
        assert!(marked(&precise));
        assert!(!marked(&relaxed));
        assert!(marked(
            &precise.variant(&[("SPECIALIZED", "1")]).expect("variant")
        ));
    }

    #[test]
    fn modules_carry_the_device_subgroup_width() {
        let width = |defines: &[(String, String)]| {
            defines
                .iter()
                .filter(|(k, _)| k == SUBGROUP_WIDTH_DEFINE)
                .map(|(_, v)| v.clone())
                .collect::<Vec<_>>()
        };
        let base = ShaderModule::from_slang(&mock_runtime(), "void main() {}").expect("shader");
        assert_eq!(width(base.defines()), [] as [std::string::String; 0]);

        let mut backend = MockBackend::new();
        backend.subgroup_width = Some(32);
        let device = Runtime::from_backend(Box::new(backend)).expect("mock device");
        let base = ShaderModule::from_slang(&device, "void main() {}").expect("shader");
        assert_eq!(width(base.defines()), ["32"]);
        let variant = base.variant(&[("A", "1")]).expect("variant");
        assert_eq!(width(variant.defines()), ["32"]);
        let pinned = ShaderModule::from_slang_with_paths_and_defines(
            &device,
            "void main() {}",
            &[],
            &[("NGPU_SUBGROUP_WIDTH", "16")],
        )
        .expect("shader");
        assert_eq!(width(pinned.defines()), ["16"]);
    }

    #[test]
    fn effective_source_is_cached_per_module() {
        let device = mock_runtime();
        let shader = ShaderModule::from_slang(
            &device,
            r"
import ngpu_std;
[ngpu_compute]
[numthreads(1,1,1)]
void cs_main(Scattered<uint> buf, ThreadId id) { buf[0] = 1; }
",
        )
        .expect("shader");
        let first = shader.effective_source_arc();
        let second = shader.effective_source_arc();
        assert!(Arc::ptr_eq(&first, &second));
        assert_ne!(first.as_ref(), shader.source());
    }

    #[test]
    fn compute_pipeline_new_on_mock_does_not_need_slang_target() {
        let device = mock_runtime();
        let shader = ShaderModule::from_slang(&device, "void main() {}").expect("shader");
        assert!(device.inner.backend.compute_shader_target().is_none());
        ComputePipeline::new_with_label(&device, &shader, None).expect("mock compute pipeline");
    }
}
