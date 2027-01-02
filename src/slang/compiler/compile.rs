use super::types::entry_point_code_blob;
use super::{
    CompiledShader, CompiledShaderWithReflection, Context, OptimizationLevel, OwnedLayoutCheck,
    Result, ShaderTarget, SlangCompileRequest, SlangCompiler, SlangStage, StructLayout,
    builtin_type_stride, effective_slang_source_for_compile,
};

impl SlangCompiler {
    ///
    /// This performs compilation and extracts reflection information about
    /// all parameters, especially `ParameterBlocks` for bindless rendering.
    ///
    /// When `layout_checks` is non-empty, each struct is reflected from the same compile request
    /// and validated before returning (see [`OwnedLayoutCheck`]).
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    #[expect(clippy::too_many_arguments)] // Slang compile inputs are naturally wide
    pub fn compile_with_reflection(
        &self,
        source: &str,
        target: ShaderTarget,
        entry_points: &[(&str, SlangStage)],
        search_paths: &[&str],
        defines: &[(&str, &str)],
        layout_checks: &[OwnedLayoutCheck],
        optimization_level: OptimizationLevel,
    ) -> Result<CompiledShaderWithReflection> {
        let t0 = std::time::Instant::now();
        let effective = effective_slang_source_for_compile(source);
        crate::shader_timing::record("slang.transform", "", t0.elapsed());
        self.compile_with_reflection_effective(
            source,
            effective.as_ref(),
            target,
            entry_points,
            search_paths,
            defines,
            layout_checks,
            optimization_level,
        )
    }

    /// Like [`Self::compile_bindless_with_reflection_and_defines`], but uses a pre-transformed
    /// translation unit so virtual-main rewrite can be cached on the frontend module.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    #[expect(clippy::too_many_arguments)]
    pub fn compile_bindless_with_reflection_effective(
        &self,
        original_source: &str,
        effective_source: &str,
        target: ShaderTarget,
        entry_points: &[(&str, SlangStage)],
        search_paths: &[&str],
        extra_defines: &[(&str, &str)],
        layout_checks: &[OwnedLayoutCheck],
        optimization_level: OptimizationLevel,
    ) -> Result<CompiledShaderWithReflection> {
        let mut defines = Self::bindless_defines_for_target(target);
        defines.extend_from_slice(extra_defines);
        self.compile_with_reflection_effective(
            original_source,
            effective_source,
            target,
            entry_points,
            search_paths,
            &defines,
            layout_checks,
            optimization_level,
        )
    }

    /// Compile already-rewritten Slang. `original_source` is used for `[ngpu_*]` binding
    /// analysis; `effective_source` is hashed and passed to Slang.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    #[expect(clippy::too_many_arguments)]
    pub fn compile_with_reflection_effective(
        &self,
        original_source: &str,
        effective_source: &str,
        target: ShaderTarget,
        entry_points: &[(&str, SlangStage)],
        search_paths: &[&str],
        defines: &[(&str, &str)],
        layout_checks: &[OwnedLayoutCheck],
        optimization_level: OptimizationLevel,
    ) -> Result<CompiledShaderWithReflection> {
        // Direct compiles bypassing `ShaderModule` get the same explicit
        // user-word overflow error instead of Slang's undefined `_uw8+`.
        super::super::virtual_main::validate_entry_user_words(original_source)?;
        let owned_defines = metal_bindless_define(target, defines);
        let defines: &[(&str, &str)] = owned_defines
            .as_ref()
            .map_or(defines, |owned| owned.as_slice());
        let t1 = std::time::Instant::now();
        let cache_key = crate::shader_cache::compile_cache_key(
            effective_source,
            target,
            entry_points,
            search_paths,
            defines,
            layout_checks,
            optimization_level,
        );
        crate::shader_timing::record("slang.compile_cache_key", "", t1.elapsed());

        {
            let t2 = std::time::Instant::now();
            let disk = self
                .shader_disk_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(hit) = disk.get(cache_key) {
                crate::shader_timing::record("slang.disk_hit", "", t2.elapsed());
                drop(disk);
                return hit
                    .with_context(|| "decode shader disk cache")
                    .map_err(crate::error::NgpuError::from_backend);
            }
            crate::shader_timing::record("slang.disk_miss_lookup", "", t2.elapsed());
        }

        let t_compile = std::time::Instant::now();
        let binding_type_names =
            super::super::virtual_main::extract_binding_element_type_names(original_source);
        let binding_categories =
            super::super::virtual_main::extract_push_constant_categories(original_source);

        let out = self.with_compiled_request(
            effective_source,
            target,
            entry_points,
            search_paths,
            defines,
            optimization_level,
            |slf, request, target_index| {
                let ep_count = entry_points.len().max(1);
                let mut blobs = Vec::with_capacity(ep_count);
                for i in 0..ep_count {
                    blobs.push(entry_point_code_blob(
                        &slf.library,
                        request,
                        i32::try_from(i)?,
                        target_index,
                    )?);
                }
                let data = blobs.remove(0);
                let extra_entry_points = blobs
                    .into_iter()
                    .map(|data| CompiledShader { data, target })
                    .collect();

                let mut reflection = slf.extract_reflection(request);

                if !layout_checks.is_empty() {
                    slf.validate_owned_layout_checks(request, layout_checks)?;
                }

                let strides: Vec<Option<u32>> = binding_type_names
                    .iter()
                    .enumerate()
                    .map(|(i, opt_name)| {
                        let cat = binding_categories.get(i).copied().unwrap_or(None);
                        opt_name.as_deref().and_then(|name| {
                            builtin_type_stride(name)
                                .or_else(|| slf.reflect_binding_element_stride(request, name, cat))
                        })
                    })
                    .collect();
                reflection.binding_element_strides = strides;

                Ok(CompiledShaderWithReflection {
                    shader: CompiledShader { data, target },
                    reflection,
                    extra_entry_points,
                })
            },
        )?;
        crate::shader_timing::record("slang.compile_miss", "", t_compile.elapsed());

        {
            let mut disk = self
                .shader_disk_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Err(e) = disk.insert(cache_key, &out) {
                tracing::warn!(?e, "failed to serialize shader disk cache entry");
            }
        }

        Ok(out)
    }

    pub(super) fn validate_owned_layout_checks(
        &self,
        request: *mut SlangCompileRequest,
        checks: &[OwnedLayoutCheck],
    ) -> Result<()> {
        for owned in checks {
            let layout = self.reflect_named_struct_from_request(request, &owned.type_name)?;
            let field_refs: Vec<(&str, usize, usize)> = owned
                .rust_fields
                .iter()
                .map(|(n, o, s)| (n.as_str(), *o, *s))
                .collect();
            layout.validate(owned.rust_size, &field_refs)?;
        }
        Ok(())
    }

    /// Compile `shader_source` with bindless target defines and return the uniform layout of struct `type_name`.
    ///
    /// `shader_source` must declare a vertex entry point named **`vs_main`** (same convention as typical ngpu shaders).
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn reflect_struct_layout(
        &self,
        shader_source: &str,
        target: ShaderTarget,
        search_paths: &[&str],
        type_name: &str,
    ) -> Result<StructLayout> {
        let defines = Self::bindless_defines_for_target(target);
        let entry_points = &[("vs_main", SlangStage::Vertex)];
        let effective = effective_slang_source_for_compile(shader_source);
        self.with_compiled_request(
            effective.as_ref(),
            target,
            entry_points,
            search_paths,
            &defines,
            OptimizationLevel::Default,
            |slf, request, _target_index| slf.reflect_named_struct_from_request(request, type_name),
        )
    }
}

/// `bindless_resources.slang` has no shader-side capacity
/// fallback: inject the single Rust definition so standalone
/// Metal compiles work. The Metal backend passes the device's
/// effective capacity explicitly and wins (`None` here).
fn metal_bindless_define<'a>(
    target: ShaderTarget,
    defines: &[(&'a str, &'a str)],
) -> Option<Vec<(&'a str, &'a str)>> {
    if target != ShaderTarget::Metal
        || defines
            .iter()
            .any(|(name, _)| *name == "NGPU_MAX_RESOURCES")
    {
        return None;
    }
    let capacity = BINDLESS_CAPACITY_DEFINE
        .get_or_init(|| crate::runtime::DEFAULT_BINDLESS_CAPACITY.get().to_string());
    let mut owned = defines.to_vec();
    owned.push(("NGPU_MAX_RESOURCES", capacity.as_str()));
    Some(owned)
}

/// Process-constant `NGPU_MAX_RESOURCES` define value.
static BINDLESS_CAPACITY_DEFINE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
