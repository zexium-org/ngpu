#[cfg(test)]
use super::provenance::PRECISE_MATH_DEFINE;
use super::provenance::{ShaderProvenance, with_device_defines};
use crate::backend::{ShaderHandle, SharedBackend};
use crate::error::Result;
use crate::runtime::Runtime;
use crate::slang::{GpuType, LayoutCheck, OwnedLayoutCheck};
use crate::types::OptimizationLevel;
use anyhow::Context;
use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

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
    /// Compile Slang source; registered libraries are importable.
    ///
    /// # Errors
    /// Operation fails.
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
    /// Operation fails.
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

    /// Compile with extra search paths; registered libraries included.
    ///
    /// # Errors
    /// Operation fails.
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
    /// # Errors
    /// Operation fails.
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

    /// Compile with full options. `layout_checks` run only when validation
    /// enables them. `OptimizationLevel::None` works around driver bugs.
    ///
    /// # Errors
    /// Operation fails.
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

    /// Compile `source`, always validating `gpu_types` without injecting
    /// declarations (types already in source/library).
    ///
    /// # Errors
    /// Operation fails.
    pub fn validate_existing_gpu_types(
        device: &Runtime,
        source: &str,
        gpu_types: &[GpuType<'_>],
    ) -> Result<()> {
        crate::slang::virtual_main::validate_entry_user_words(source)?;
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
    /// Operation fails.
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

    /// Variant with merged defines (extra keys win); original unchanged.
    ///
    /// # Errors
    /// Operation fails.
    pub fn variant(&self, extra_defines: &[(&str, &str)]) -> Result<Self> {
        Self::from_provenance(&self.device, &self.provenance, extra_defines)
    }

    /// Compile a module from another module's retained inputs plus `extra_defines`.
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
        // Every entry kind (compute/render/RT/mesh) shares the fixed
        // `_uw0.._uw7` push-constant user words; reject overflow before any
        // backend compiles a wrapper referencing nonexistent words. This
        // also covers backends that never compile (mock).
        crate::slang::virtual_main::validate_entry_user_words(&source)?;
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
