#[cfg(test)]
use super::provenance::PRECISE_MATH_DEFINE;
use super::provenance::{ShaderProvenance, with_device_defines};
use crate::api::brand::Brand;
use crate::backend::{ShaderHandle, SharedBackend};
use crate::error::Result;
use crate::runtime::Runtime;
use crate::slang::{GpuType, LayoutCheck, OwnedLayoutCheck};
use crate::types::OptimizationLevel;
use anyhow::Context;
use std::borrow::Cow;
use std::marker::PhantomData;
use std::sync::{Arc, OnceLock};

pub struct ShaderModuleInner {
    device: Runtime,
    backend: SharedBackend,
    pub handle: ShaderHandle,
    /// Everything needed to compile this module again (or a variant of it).
    provenance: Arc<ShaderProvenance>,
    /// Post-virtual-main source, filled on first compile / [`Self::effective_source`].
    effective_source: OnceLock<Arc<str>>,
}

/// Shader creation descriptor.
pub struct ShaderDesc<'a> {
    /// Optional debug label for the shader module in backend tooling.
    pub label: Option<&'a str>,
    /// Slang source text of the module.
    pub source: &'a str,
    /// Rust-defined GPU types injected into the source.
    pub gpu_types: &'a [GpuType<'a>],
}

mod stage_sealed {
    pub trait Sealed {}
}

/// Shader stage marker for [`ShaderModule`]. Sealed: the stage set
/// is fixed by the entry-point conventions below.
pub trait ShaderStage: stage_sealed::Sealed {
    /// Attribute marking the entry point, e.g. `ngpu_compute`.
    const ATTRIBUTE: &'static str;
    /// Entry-point function name, e.g. `cs_main`.
    const ENTRY: &'static str;
    /// Stage name for validation messages.
    const NAME: &'static str;

    /// Prove `source` provides this stage. `Unstaged` proves
    /// nothing and always succeeds, so
    /// `Device::create_shader_as::<Unstaged>` is the erased form
    /// of the one shader-creation entry point.
    ///
    /// # Errors
    /// The source declares neither the stage attribute nor its
    /// entry-point name.
    fn prove(source: &str) -> Result<()> {
        if source.contains(Self::ATTRIBUTE) || source.contains(Self::ENTRY) {
            Ok(())
        } else {
            Err(crate::error::NgpuError::Validation(format!(
                "shader module declares no {} entry point ([{}] / {})",
                Self::NAME,
                Self::ATTRIBUTE,
                Self::ENTRY
            )))
        }
    }
}

macro_rules! shader_stage {
    ($name:ident, $attribute:literal, $entry:literal, $label:literal) => {
        #[doc = concat!("Shader stage marker: ", $label, ".")]
        pub struct $name;
        impl stage_sealed::Sealed for $name {}
        impl ShaderStage for $name {
            const ATTRIBUTE: &'static str = $attribute;
            const ENTRY: &'static str = $entry;
            const NAME: &'static str = $label;
        }
    };
}

shader_stage!(ComputeStage, "ngpu_compute", "cs_main", "compute");
shader_stage!(VertexStage, "ngpu_vertex", "vs_main", "vertex");
shader_stage!(FragmentStage, "ngpu_fragment", "fs_main", "fragment");
shader_stage!(MeshStage, "ngpu_mesh", "mesh_main", "mesh");
shader_stage!(
    AmplificationStage,
    "ngpu_amplification",
    "amp_main",
    "amplification"
);
shader_stage!(RayGenStage, "ngpu_raygen", "rgen_main", "ray generation");
shader_stage!(MissStage, "ngpu_miss", "rmiss_main", "miss");
shader_stage!(
    ClosestHitStage,
    "ngpu_closesthit",
    "rchit_main",
    "closest hit"
);

/// Stage not yet proven.
///
/// The module may hold several entry points. Narrow it with [`ShaderModule::stage`] before pipeline creation;
/// pipeline descriptors only accept staged modules, so swapping
/// vertex and fragment modules is a compile error.
pub struct Unstaged;
impl stage_sealed::Sealed for Unstaged {}
impl ShaderStage for Unstaged {
    const ATTRIBUTE: &'static str = "";
    const ENTRY: &'static str = "";
    const NAME: &'static str = "unstaged";
    fn prove(_source: &str) -> Result<()> {
        Ok(())
    }
}

/// Compiled shader module proven to provide stage `S`.
///
/// The proof is baked once, when the module is staged: the source
/// must declare the stage attribute or entry point. Entry-point
/// linking itself remains a runtime check at pipeline creation.
pub struct ShaderModule<'d, S> {
    inner: Arc<ShaderModuleInner>,
    marker: PhantomData<S>,
    _brand: Brand<'d>,
}

impl<'d, S> ShaderModule<'d, S> {
    fn from_inner(inner: ShaderModuleInner) -> Self {
        Self {
            inner: Arc::new(inner),
            marker: PhantomData,
            _brand: Brand::new(),
        }
    }

    /// Variant with merged defines (extra keys win); original unchanged.
    ///
    /// # Errors
    /// Recompilation of the variant fails.
    pub fn variant(&self, extra_defines: &[(&str, &str)]) -> Result<Self> {
        let module = ShaderModule::<'d, Unstaged>::from_provenance(
            &self.inner.device,
            &self.inner.provenance,
            extra_defines,
        )?;
        Ok(Self {
            inner: module.inner,
            marker: PhantomData,
            _brand: Brand::new(),
        })
    }

    /// Erase the stage proof, keeping the compiled module.
    /// Narrow again with [`ShaderModule::stage`].
    #[must_use]
    pub fn erase_stage(self) -> ShaderModule<'d, Unstaged> {
        ShaderModule {
            inner: self.inner,
            marker: PhantomData,
            _brand: Brand::new(),
        }
    }

    pub(crate) fn handle(&self) -> ShaderHandle {
        self.inner.handle
    }

    pub(crate) fn source(&self) -> &str {
        &self.inner.provenance.source
    }

    pub(crate) fn search_paths(&self) -> &[String] {
        &self.inner.provenance.search_paths
    }

    pub(crate) fn defines(&self) -> &[(String, String)] {
        &self.inner.provenance.defines
    }

    pub(crate) fn optimization_level(&self) -> crate::types::OptimizationLevel {
        self.inner.provenance.optimization_level
    }

    pub(crate) fn layout_checks(&self) -> &[OwnedLayoutCheck] {
        &self.inner.provenance.layout_checks
    }

    /// Post-virtual-main translation unit, computed once per module.
    pub(crate) fn effective_source(&self) -> &str {
        self.inner
            .effective_source
            .get_or_init(|| {
                match crate::slang::virtual_main::effective_slang_source_for_compile(
                    &self.inner.provenance.source,
                ) {
                    Cow::Borrowed(_) => Arc::clone(&self.inner.provenance.source),
                    Cow::Owned(transformed) => Arc::from(transformed),
                }
            })
            .as_ref()
    }

    #[cfg(test)]
    pub(crate) fn effective_source_arc(&self) -> Arc<str> {
        self.effective_source();
        Arc::clone(
            self.inner
                .effective_source
                .get()
                .expect("initialized above"),
        )
    }
}

impl<'d> ShaderModule<'d, Unstaged> {
    /// Prove this module provides stage `S`, sharing the compiled
    /// module: one source holding vertex and fragment entries yields
    /// both views without recompiling.
    ///
    /// # Errors
    /// The source declares neither the stage attribute nor its
    /// entry-point name.
    pub fn stage<S: ShaderStage>(&self) -> Result<ShaderModule<'d, S>> {
        S::prove(self.source())?;
        Ok(ShaderModule {
            inner: Arc::clone(&self.inner),
            marker: PhantomData,
            _brand: Brand::new(),
        })
    }
}

impl ShaderModule<'_, Unstaged> {
    /// Compile Slang source; registered libraries are importable.
    ///
    /// # Errors
    /// Compilation fails.
    #[cfg(test)]
    pub(crate) fn from_slang(device: &Runtime, source: &str) -> Result<Self> {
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
    /// Compilation fails.
    pub(crate) fn from_slang_with_gpu_types(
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

    /// Create a shader module with search paths and preprocessor defines.
    ///
    /// # Errors
    /// Compilation fails.
    #[cfg(test)]
    pub(crate) fn from_slang_with_paths_and_defines(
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
    /// Compilation fails.
    #[cfg(test)]
    pub(crate) fn from_slang_with_options(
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
    /// Compilation fails.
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
    /// Compilation fails.
    pub(crate) fn from_slang_with_gpu_types_and_options(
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

        Ok(Self::from_inner(ShaderModuleInner {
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
        }))
    }
}

impl Drop for ShaderModuleInner {
    fn drop(&mut self) {
        tracing::trace!("Destroying shader module");
        {
            let backend = &self.backend;
            backend.destroy_shader(self.handle);
        }
    }
}
