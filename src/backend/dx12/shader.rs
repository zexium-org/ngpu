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

/// Compile a shader for a specific stage on demand.
/// Uses Slang to compile directly to DXIL (SM 6.6) for bindless support.
pub(super) fn ensure_stage_compiled(
    state: &Dx12State,
    shader_handle: ShaderHandle,
    shader_stage: crate::slang::SlangStage,
) -> Result<Vec<u8>> {
    let remap_fp = {
        let shaders_read = state.resources.shaders.read_unpoisoned();
        let shader = shaders_read
            .entries
            .get(&shader_handle)
            .context("Invalid shader handle")?;
        let remap = shader.stage_slot_remaps.get(&shader_stage);
        let fp = remap.map_or(0, crate::slang::graphics_link::slot_remap_fingerprint);
        if fp != 0 {
            if let Some(bytecode) = shader.remapped_bytecode.get(&(shader_stage as u32, fp)) {
                return Ok(bytecode.clone());
            }
        } else {
            let cached_bytecode = match shader_stage {
                crate::slang::SlangStage::Vertex => shader.vertex_bytecode.clone(),
                crate::slang::SlangStage::Fragment => shader.fragment_bytecode.clone(),
                crate::slang::SlangStage::Compute => shader.compute_bytecode.clone(),
                crate::slang::SlangStage::RayGeneration
                | crate::slang::SlangStage::Intersection
                | crate::slang::SlangStage::AnyHit
                | crate::slang::SlangStage::ClosestHit
                | crate::slang::SlangStage::Miss
                | crate::slang::SlangStage::Callable
                | crate::slang::SlangStage::Mesh
                | crate::slang::SlangStage::Amplification => {
                    shader.extra_bytecode.get(&shader_stage).cloned()
                }
                other => anyhow::bail!("Unsupported shader stage: {other:?}"),
            };
            if let Some(bytecode) = cached_bytecode {
                return Ok(bytecode);
            }
        }
        let owned = fp;
        drop(shaders_read);
        owned
    };

    let entry_point_name = crate::slang::canonical_entry_point(shader_stage)
        .ok_or_else(|| anyhow::anyhow!("Unsupported shader stage: {shader_stage:?}"))?;

    let (slang_source, search_paths, optimization_level, extra_defines, layout_checks_snapshot) = {
        let shaders_read = state.resources.shaders.read_unpoisoned();
        let shader = shaders_read
            .entries
            .get(&shader_handle)
            .context("Invalid shader handle")?;
        let remap = shader.stage_slot_remaps.get(&shader_stage);
        let source = crate::backend::shared::shader_source_with_stage_remap(
            &shader.slang_source,
            shader_stage,
            remap,
        )
        .into_owned();
        let owned = (
            source,
            shader.search_paths.clone(),
            shader.optimization_level,
            shader.defines.clone(),
            shader.layout_checks.clone(),
        );
        drop(shaders_read);
        owned
    };

    let search_path_refs: Vec<&str> = search_paths
        .iter()
        .map(std::string::String::as_str)
        .collect();

    let mut defines: Vec<(&str, &str)> = vec![("__DX12__", "1")];
    for (k, v) in &extra_defines {
        defines.push((k.as_str(), v.as_str()));
    }
    if extra_defines
        .iter()
        .all(|(k, _)| k.as_str() != "NGPU_RAY_QUERY")
        && let Some(shader) = state
            .resources
            .shaders
            .read_unpoisoned()
            .entries
            .get(&shader_handle)
        && let Some(ld) = state.devices.logical.get(&shader.device_handle)
        && state
            .adapters
            .iter()
            .find(|a| a.adapter_id == ld.adapter_id)
            .is_some_and(|a| a.ray_query || a.ray_tracing_pipelines)
    {
        defines.push(("NGPU_RAY_QUERY", "1"));
    }

    let compile_result = {
        let _tz = crate::tracy_zone!("ngpu.ensure_stage_compiled.slang_cache");
        let _st = crate::shader_timing::scope("dx12.ensure_stage_compiled.slang", entry_point_name);
        state.slang_compiler.compile_with_reflection(
            &slang_source,
            crate::slang::ShaderTarget::Dxil,
            &[(entry_point_name, shader_stage)],
            &search_path_refs,
            &defines,
            &layout_checks_snapshot,
            optimization_level,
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
    let new_reflection = {
        let mut r = result.reflection;
        if r.push_constant_categories.is_empty() {
            r.push_constant_categories =
                crate::slang::virtual_main::extract_push_constant_categories(&slang_source);
        }
        if r.push_constant_slot_kinds.is_empty() {
            r.push_constant_slot_kinds =
                crate::slang::virtual_main::extract_push_constant_slot_kinds(&slang_source);
        }
        r
    };

    tracing::debug!(
        "Compiled {} to DXIL ({} bytes)",
        entry_point_name,
        bytecode.len(),
    );

    if let Ok(dump_dir) = std::env::var("NGPU_DUMP_SHADERS") {
        use std::io::Write;
        let dir = std::path::Path::new(&dump_dir);
        let _ = std::fs::create_dir_all(dir);
        let path = dir.join(format!("{entry_point_name}_h{shader_handle}_dx12.dxil"));
        if let Ok(mut file) = std::fs::File::create(&path) {
            let _ = file.write_all(&bytecode);
            tracing::info!("Dumped DXIL bytecode to {}", path.display());
        }
    }

    {
        let mut shaders_write = state.resources.shaders.write_unpoisoned();
        let shader = shaders_write
            .entries
            .get_mut(&shader_handle)
            .context("Invalid shader handle")?;
        if remap_fp != 0 {
            shader
                .remapped_bytecode
                .insert((shader_stage as u32, remap_fp), bytecode.clone());
        } else {
            match shader_stage {
                crate::slang::SlangStage::Vertex => shader.vertex_bytecode = Some(bytecode.clone()),
                crate::slang::SlangStage::Fragment => {
                    shader.fragment_bytecode = Some(bytecode.clone());
                }
                crate::slang::SlangStage::Compute => {
                    shader.compute_bytecode = Some(bytecode.clone());
                }
                crate::slang::SlangStage::RayGeneration
                | crate::slang::SlangStage::Intersection
                | crate::slang::SlangStage::AnyHit
                | crate::slang::SlangStage::ClosestHit
                | crate::slang::SlangStage::Miss
                | crate::slang::SlangStage::Callable
                | crate::slang::SlangStage::Mesh
                | crate::slang::SlangStage::Amplification => {
                    shader.extra_bytecode.insert(shader_stage, bytecode.clone());
                }
                _ => {}
            }
        }

        if !layout_checks_snapshot.is_empty() {
            shader.layout_checks.clear();
        }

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
            for iface in new_reflection.stage_interfaces {
                if !existing
                    .stage_interfaces
                    .iter()
                    .any(|s| s.entry_name == iface.entry_name && s.stage == iface.stage)
                {
                    existing.stage_interfaces.push(iface);
                }
            }
        } else {
            shader.reflection = Some(new_reflection);
        }
        drop(shaders_write);
    }

    Ok(bytecode)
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
