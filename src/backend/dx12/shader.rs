//! Shader management logic.

use super::ShaderHandle;
use super::types::{Dx12State, ShaderState};
use crate::sync::RwLockExt;
use anyhow::{Context, Result};

pub(super) fn create_with_checks(
    state: &Dx12State,
    desc: crate::backend::shared::ShaderDesc<'_>,
) -> Result<ShaderHandle> {
    let _ = state
        .devices
        .logical
        .get(&desc.device)
        .context("Invalid device handle")?;

    let handle = state.resources.shaders.write_unpoisoned().alloc_handle();

    let stored_paths: Vec<String> = desc
        .search_paths
        .iter()
        .map(std::string::ToString::to_string)
        .collect();
    let stored_defines: Vec<(String, String)> = desc
        .defines
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();

    state.resources.shaders.write_unpoisoned().entries.insert(
        handle,
        ShaderState {
            device_handle: desc.device,
            slang_source: desc.slang_source.to_string(),
            search_paths: stored_paths,
            defines: stored_defines,
            optimization_level: desc.optimization_level,
            vertex_bytecode: None,
            fragment_bytecode: None,
            compute_bytecode: None,
            extra_bytecode: std::collections::HashMap::new(),
            reflection: None,
            layout_checks: desc.layout_checks,
            stage_slot_remaps: std::collections::HashMap::new(),
            remapped_bytecode: std::collections::HashMap::new(),
        },
    );

    tracing::debug!("Created shader handle {} (compilation deferred)", handle);
    Ok(handle)
}

/// Destroy a shader.
pub(super) fn destroy(state: &Dx12State, shader_handle: ShaderHandle) {
    state
        .resources
        .shaders
        .write_unpoisoned()
        .entries
        .remove(&shader_handle);
}

/// Result of probing the per-shader bytecode caches.
enum CachedStage {
    Hit(Vec<u8>),
    Miss { remap_fp: u64 },
}

/// Inputs copied out of [`ShaderState`] so compilation runs without holding the table lock.
struct CompileInputs {
    source: String,
    search_paths: Vec<String>,
    optimization_level: crate::types::OptimizationLevel,
    defines: Vec<(String, String)>,
    layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
}

/// Compile a shader for a specific stage on demand.
/// Uses Slang to compile directly to DXIL (SM 6.6) for bindless support.
pub(super) fn ensure_stage_compiled(
    state: &Dx12State,
    shader_handle: ShaderHandle,
    shader_stage: crate::slang::SlangStage,
) -> Result<Vec<u8>> {
    let remap_fp = match lookup_cached_stage(state, shader_handle, shader_stage)? {
        CachedStage::Hit(bytecode) => return Ok(bytecode),
        CachedStage::Miss { remap_fp } => remap_fp,
    };

    let entry_point_name = crate::slang::canonical_entry_point(shader_stage)
        .ok_or_else(|| anyhow::anyhow!("Unsupported shader stage: {shader_stage:?}"))?;
    let inputs = snapshot_compile_inputs(state, shader_handle, shader_stage)?;

    let search_path_refs: Vec<&str> = inputs
        .search_paths
        .iter()
        .map(std::string::String::as_str)
        .collect();
    let mut defines: Vec<(&str, &str)> = vec![("__DX12__", "1")];
    defines.extend(inputs.defines.iter().map(|(k, v)| (k.as_str(), v.as_str())));
    if ray_query_define_needed(state, shader_handle, &inputs.defines) {
        defines.push(("NGPU_RAY_QUERY", "1"));
    }

    let compile_result = {
        let _tz = crate::tracy_zone!("ngpu.ensure_stage_compiled.slang_cache");
        let _st = crate::shader_timing::scope("dx12.ensure_stage_compiled.slang", entry_point_name);
        state.slang_compiler.compile_with_reflection(
            &inputs.source,
            crate::slang::ShaderTarget::Dxil,
            &[(entry_point_name, shader_stage)],
            &search_path_refs,
            &defines,
            &inputs.layout_checks,
            inputs.optimization_level,
        )
    };
    let result = compile_result.with_context(|| {
        format!("Failed to compile {entry_point_name} shader to DXIL (bindless)")
    })?;

    let bytecode = result
        .shader
        .as_dxil()
        .context("Invalid DXIL output")?
        .to_vec();
    let reflection = with_virtual_main_fallbacks(result.reflection, &inputs.source);

    tracing::debug!(
        "Compiled {} to DXIL ({} bytes)",
        entry_point_name,
        bytecode.len(),
    );
    dump_dxil(entry_point_name, shader_handle, &bytecode);

    store_compiled_stage(
        state,
        shader_handle,
        shader_stage,
        remap_fp,
        &bytecode,
        !inputs.layout_checks.is_empty(),
        reflection,
    )?;
    Ok(bytecode)
}

/// Returns cached bytecode for `shader_stage`, or the remap fingerprint needed to compile it.
fn lookup_cached_stage(
    state: &Dx12State,
    shader_handle: ShaderHandle,
    shader_stage: crate::slang::SlangStage,
) -> Result<CachedStage> {
    let shaders_read = state.resources.shaders.read_unpoisoned();
    let shader = shaders_read
        .entries
        .get(&shader_handle)
        .context("Invalid shader handle")?;
    let remap_fp = shader
        .stage_slot_remaps
        .get(&shader_stage)
        .map_or(0, crate::slang::graphics_link::slot_remap_fingerprint);
    let cached = if remap_fp == 0 {
        plain_cached_bytecode(shader, shader_stage)?
    } else {
        shader
            .remapped_bytecode
            .get(&(shader_stage as u32, remap_fp))
            .cloned()
    };
    drop(shaders_read);
    Ok(cached.map_or(CachedStage::Miss { remap_fp }, CachedStage::Hit))
}

/// Cached bytecode of a stage compiled without slot remapping.
fn plain_cached_bytecode(
    shader: &ShaderState,
    shader_stage: crate::slang::SlangStage,
) -> Result<Option<Vec<u8>>> {
    use crate::slang::SlangStage as Stage;
    Ok(match shader_stage {
        Stage::Vertex => shader.vertex_bytecode.clone(),
        Stage::Fragment => shader.fragment_bytecode.clone(),
        Stage::Compute => shader.compute_bytecode.clone(),
        Stage::RayGeneration
        | Stage::Intersection
        | Stage::AnyHit
        | Stage::ClosestHit
        | Stage::Miss
        | Stage::Callable
        | Stage::Mesh
        | Stage::Amplification => shader.extra_bytecode.get(&shader_stage).cloned(),
        other => anyhow::bail!("Unsupported shader stage: {other:?}"),
    })
}

/// Copies the compile inputs of `shader_handle`, applying the stage's slot remap to the source.
fn snapshot_compile_inputs(
    state: &Dx12State,
    shader_handle: ShaderHandle,
    shader_stage: crate::slang::SlangStage,
) -> Result<CompileInputs> {
    let shaders_read = state.resources.shaders.read_unpoisoned();
    let shader = shaders_read
        .entries
        .get(&shader_handle)
        .context("Invalid shader handle")?;
    let source = crate::backend::shared::shader_source_with_stage_remap(
        &shader.slang_source,
        shader_stage,
        shader.stage_slot_remaps.get(&shader_stage),
    )
    .into_owned();
    let inputs = CompileInputs {
        source,
        search_paths: shader.search_paths.clone(),
        optimization_level: shader.optimization_level,
        defines: shader.defines.clone(),
        layout_checks: shader.layout_checks.clone(),
    };
    drop(shaders_read);
    Ok(inputs)
}

/// True when `NGPU_RAY_QUERY` is not user-defined and the shader's adapter supports DXR.
fn ray_query_define_needed(
    state: &Dx12State,
    shader_handle: ShaderHandle,
    defines: &[(String, String)],
) -> bool {
    if defines.iter().any(|(k, _)| k.as_str() == "NGPU_RAY_QUERY") {
        return false;
    }
    let shaders_read = state.resources.shaders.read_unpoisoned();
    let supported = shaders_read
        .entries
        .get(&shader_handle)
        .and_then(|shader| state.devices.logical.get(&shader.device_handle))
        .is_some_and(|ld| {
            state
                .adapters
                .iter()
                .find(|a| a.adapter_id == ld.adapter_id)
                .is_some_and(|a| a.gpu.has_dxr())
        });
    drop(shaders_read);
    supported
}

/// Fills empty push-constant metadata from the shader source.
fn with_virtual_main_fallbacks(
    mut reflection: crate::slang::ShaderReflection,
    source: &str,
) -> crate::slang::ShaderReflection {
    if reflection.push_constant_categories.is_empty() {
        reflection.push_constant_categories =
            crate::slang::virtual_main::extract_push_constant_categories(source);
    }
    if reflection.push_constant_slot_kinds.is_empty() {
        reflection.push_constant_slot_kinds =
            crate::slang::virtual_main::extract_push_constant_slot_kinds(source);
    }
    reflection
}

/// Writes the DXIL to `$NGPU_DUMP_SHADERS` when set; failures are ignored (debug aid).
fn dump_dxil(entry_point_name: &str, shader_handle: ShaderHandle, bytecode: &[u8]) {
    use std::io::Write;
    let Ok(dump_dir) = std::env::var("NGPU_DUMP_SHADERS") else {
        return;
    };
    let dir = std::path::Path::new(&dump_dir);
    let _ = std::fs::create_dir_all(dir);
    let path = dir.join(format!("{entry_point_name}_h{shader_handle}_dx12.dxil"));
    if let Ok(mut file) = std::fs::File::create(&path) {
        let _ = file.write_all(bytecode);
        tracing::info!("Dumped DXIL bytecode to {}", path.display());
    }
}

/// Stores freshly compiled bytecode and merges its reflection into the shader entry.
fn store_compiled_stage(
    state: &Dx12State,
    shader_handle: ShaderHandle,
    shader_stage: crate::slang::SlangStage,
    remap_fp: u64,
    bytecode: &[u8],
    had_layout_checks: bool,
    reflection: crate::slang::ShaderReflection,
) -> Result<()> {
    let mut shaders_write = state.resources.shaders.write_unpoisoned();
    let shader = shaders_write
        .entries
        .get_mut(&shader_handle)
        .context("Invalid shader handle")?;
    cache_bytecode(shader, shader_stage, remap_fp, bytecode);
    if had_layout_checks {
        shader.layout_checks.clear();
    }
    match shader.reflection.as_mut() {
        Some(existing) => merge_reflection(existing, reflection),
        None => shader.reflection = Some(reflection),
    }
    drop(shaders_write);
    Ok(())
}

/// Inserts `bytecode` into the cache slot selected by `shader_stage` and `remap_fp`.
fn cache_bytecode(
    shader: &mut ShaderState,
    shader_stage: crate::slang::SlangStage,
    remap_fp: u64,
    bytecode: &[u8],
) {
    use crate::slang::SlangStage as Stage;
    if remap_fp != 0 {
        shader
            .remapped_bytecode
            .insert((shader_stage as u32, remap_fp), bytecode.to_vec());
        return;
    }
    match shader_stage {
        Stage::Vertex => shader.vertex_bytecode = Some(bytecode.to_vec()),
        Stage::Fragment => shader.fragment_bytecode = Some(bytecode.to_vec()),
        Stage::Compute => shader.compute_bytecode = Some(bytecode.to_vec()),
        Stage::RayGeneration
        | Stage::Intersection
        | Stage::AnyHit
        | Stage::ClosestHit
        | Stage::Miss
        | Stage::Callable
        | Stage::Mesh
        | Stage::Amplification => {
            shader
                .extra_bytecode
                .insert(shader_stage, bytecode.to_vec());
        }
        _ => {}
    }
}

/// Adds the entries of `new` that `existing` lacks; fills empty metadata vectors.
fn merge_reflection(
    existing: &mut crate::slang::ShaderReflection,
    new: crate::slang::ShaderReflection,
) {
    for pb in &new.parameter_blocks {
        if !existing.parameter_blocks.iter().any(|p| p.name == pb.name) {
            existing.parameter_blocks.push(pb.clone());
        }
    }
    if existing.push_constant_categories.is_empty() {
        existing.push_constant_categories = new.push_constant_categories;
    }
    if existing.push_constant_slot_kinds.is_empty() {
        existing.push_constant_slot_kinds = new.push_constant_slot_kinds;
    }
    if existing.binding_element_strides.is_empty() {
        existing.binding_element_strides = new.binding_element_strides;
    }
    for iface in new.stage_interfaces {
        if !existing
            .stage_interfaces
            .iter()
            .any(|s| s.entry_name == iface.entry_name && s.stage == iface.stage)
        {
            existing.stage_interfaces.push(iface);
        }
    }
}

/// Install DXIL compiled outside the backend mutex.
pub(super) fn seed_compute_stage(
    state: &Dx12State,
    shader_handle: ShaderHandle,
    bytecode: &[u8],
    new_reflection: crate::slang::ShaderReflection,
) -> Result<()> {
    let mut shaders_write = state.resources.shaders.write_unpoisoned();
    let shader = shaders_write
        .entries
        .get_mut(&shader_handle)
        .context("Invalid shader handle")?;
    if shader.compute_bytecode.is_some() {
        return Ok(());
    }
    shader.compute_bytecode = Some(bytecode.to_vec());
    shader.layout_checks.clear();
    if let Some(ref mut existing) = shader.reflection {
        for pb in &new_reflection.parameter_blocks {
            if !existing.parameter_blocks.iter().any(|p| p.name == pb.name) {
                existing.parameter_blocks.push(pb.clone());
            }
        }
        if existing.push_constant_categories.is_empty() {
            existing.push_constant_categories = new_reflection.push_constant_categories;
        }
        if existing.push_constant_slot_kinds.is_empty() {
            existing.push_constant_slot_kinds = new_reflection.push_constant_slot_kinds;
        }
        if existing.binding_element_strides.is_empty() {
            existing.binding_element_strides = new_reflection.binding_element_strides;
        }
    } else {
        shader.reflection = Some(new_reflection);
    }
    drop(shaders_write);
    tracing::debug!("Seeded compute DXIL ({} bytes)", bytecode.len());
    Ok(())
}
