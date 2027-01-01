use super::types::{self, ShaderState, SharedShaderTable};
use super::{DeviceHandle, ShaderHandle};
use crate::backend::vulkan::sys;
use crate::handle_map::HandleMapExt;
use crate::sync::RwLockExt;
use anyhow::{Context, Result};

use std::collections::HashMap;

pub(super) fn create(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    shaders: &SharedShaderTable,
    desc: crate::backend::shared::ShaderDesc<'_>,
) -> Result<ShaderHandle> {
    let _ = devices.get(&desc.device).context("Invalid device handle")?;

    let handle = shaders.write_unpoisoned().alloc_handle();

    shaders.write_unpoisoned().entries.insert(
        handle,
        ShaderState {
            device_handle: desc.device,
            slang_source: desc.slang_source.to_string(),
            search_paths: desc
                .search_paths
                .iter()
                .map(std::string::ToString::to_string)
                .collect(),
            defines: desc
                .defines
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            optimization_level: desc.optimization_level,
            vertex_module: None,
            fragment_module: None,
            compute_module: None,
            extra_modules: HashMap::new(),
            reflection: None,
            layout_checks: desc.layout_checks,
            stage_slot_remaps: HashMap::new(),
            remapped_modules: HashMap::new(),
        },
    );

    tracing::debug!("Created shader handle {} (compilation deferred)", handle);
    Ok(handle)
}

pub(super) fn destroy(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    shaders: &SharedShaderTable,
    shader_handle: ShaderHandle,
) {
    if let Some(shader) = shaders.write_unpoisoned().entries.remove(&shader_handle)
        && let Some(device) = devices.get(&shader.device_handle)
    {
        unsafe {
            if let Some(module) = shader.vertex_module {
                device.device.destroy_shader_module(module);
            }
            if let Some(module) = shader.fragment_module {
                device.device.destroy_shader_module(module);
            }
            if let Some(module) = shader.compute_module {
                device.device.destroy_shader_module(module);
            }
            for module in shader.extra_modules.into_values() {
                device.device.destroy_shader_module(module);
            }
            for module in shader.remapped_modules.into_values() {
                device.device.destroy_shader_module(module);
            }
        }
    }
}

/// `remap_fp != 0` selects the slot-remapped module, `0` the plain stage module.
/// Unsupported stage is `Err`; no cache entry is `Ok(None)`.
fn cached_stage_module(
    shader: &ShaderState,
    stage: crate::slang::SlangStage,
    remap_fp: u64,
) -> Result<Option<sys::ShaderModule>> {
    use crate::slang::SlangStage as S;
    if remap_fp != 0 {
        return Ok(shader
            .remapped_modules
            .get(&(stage as u32, remap_fp))
            .copied());
    }
    Ok(match stage {
        S::Vertex => shader.vertex_module,
        S::Fragment => shader.fragment_module,
        S::Compute => shader.compute_module,
        S::RayGeneration
        | S::Intersection
        | S::AnyHit
        | S::ClosestHit
        | S::Miss
        | S::Callable
        | S::Mesh
        | S::Amplification => shader.extra_modules.get(&stage).copied(),
        other => anyhow::bail!("Unsupported shader stage: {other:?}"),
    })
}

fn store_stage_module(
    shader: &mut ShaderState,
    stage: crate::slang::SlangStage,
    module: sys::ShaderModule,
    remap_fp: u64,
) {
    use crate::slang::SlangStage as S;
    if remap_fp != 0 {
        shader
            .remapped_modules
            .insert((stage as u32, remap_fp), module);
        return;
    }
    match stage {
        S::Vertex => shader.vertex_module = Some(module),
        S::Fragment => shader.fragment_module = Some(module),
        S::Compute => shader.compute_module = Some(module),
        S::RayGeneration
        | S::Intersection
        | S::AnyHit
        | S::ClosestHit
        | S::Miss
        | S::Callable
        | S::Mesh
        | S::Amplification => {
            shader.extra_modules.insert(stage, module);
        }
        _ => {}
    }
}

/// Additively merges into existing reflection (replaces when absent).
fn merge_reflection(shader: &mut ShaderState, new: crate::slang::ShaderReflection) {
    let Some(existing) = shader.reflection.as_mut() else {
        shader.reflection = Some(new);
        return;
    };
    for pb in &new.parameter_blocks {
        if !existing.parameter_blocks.iter().any(|p| p.name == pb.name) {
            existing.parameter_blocks.push(pb.clone());
        }
    }
    if existing.push_constant_categories.is_empty() {
        existing.push_constant_categories = new.push_constant_categories;
    }
    if existing.binding_element_strides.is_empty() {
        existing.binding_element_strides = new.binding_element_strides;
    }
    existing.ray_payload_size = match (existing.ray_payload_size, new.ray_payload_size) {
        (Some(held), Some(size)) => Some(held.max(size)),
        (held, size) => held.or(size),
    };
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

/// Dumps SPIR-V only when `NGPU_DUMP_SHADERS` is set; failures ignored.
fn dump_spirv_if_requested(entry_point_name: &str, shader_handle: ShaderHandle, spirv: &[u32]) {
    use std::io::Write;
    let Ok(dump_dir) = std::env::var("NGPU_DUMP_SHADERS") else {
        return;
    };
    let dir = std::path::Path::new(&dump_dir);
    let _ = std::fs::create_dir_all(dir);
    let path = dir.join(format!("{entry_point_name}_h{shader_handle}_vulkan.spv"));
    if let Ok(mut file) = std::fs::File::create(&path) {
        let _ = file.write_all(bytemuck::cast_slice(spirv));
        tracing::info!("Dumped SPIR-V bytecode to {}", path.display());
    }
}

/// Snapshot taken under the read lock so compilation runs unlocked.
struct ShaderCompileSnapshot {
    source: String,
    search_paths: Vec<String>,
    defines: Vec<(String, String)>,
    device_handle: DeviceHandle,
    optimization_level: crate::types::OptimizationLevel,
    layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
}

fn shader_compile_snapshot(
    shaders: &SharedShaderTable,
    shader_handle: ShaderHandle,
    stage: crate::slang::SlangStage,
) -> Result<ShaderCompileSnapshot> {
    let shaders_read = shaders.read_unpoisoned();
    let shader = shaders_read
        .entries
        .get(&shader_handle)
        .context("Invalid shader handle")?;
    let remap = shader.stage_slot_remaps.get(&stage);
    let source =
        crate::backend::shared::shader_source_with_stage_remap(&shader.slang_source, stage, remap)
            .into_owned();
    let snapshot = ShaderCompileSnapshot {
        source,
        search_paths: shader.search_paths.clone(),
        defines: shader.defines.clone(),
        device_handle: shader.device_handle,
        optimization_level: shader.optimization_level,
        layout_checks: shader.layout_checks.clone(),
    };
    drop(shaders_read);
    Ok(snapshot)
}

pub(super) fn ensure_stage_compiled(
    slang_compiler: &crate::slang::SlangCompiler,
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    shaders: &SharedShaderTable,
    shader_handle: ShaderHandle,
    stage: crate::slang::SlangStage,
) -> Result<sys::ShaderModule> {
    let remap_fp = {
        let shaders_read = shaders.read_unpoisoned();
        let shader = shaders_read
            .entries
            .get(&shader_handle)
            .context("Invalid shader handle")?;
        let remap = shader.stage_slot_remaps.get(&stage);
        let fp = remap.map_or(0, crate::slang::graphics_link::slot_remap_fingerprint);
        if let Some(module) = cached_stage_module(shader, stage, fp)? {
            return Ok(module);
        }
        drop(shaders_read);
        fp
    };

    let entry_point_name = crate::slang::canonical_entry_point(stage)
        .ok_or_else(|| anyhow::anyhow!("Unsupported shader stage: {stage:?}"))?;

    let ShaderCompileSnapshot {
        source: slang_source,
        search_paths,
        defines: extra_defines,
        device_handle,
        optimization_level,
        layout_checks: layout_checks_snapshot,
    } = shader_compile_snapshot(shaders, shader_handle, stage)?;

    let search_path_refs: Vec<&str> = search_paths
        .iter()
        .map(std::string::String::as_str)
        .collect();
    let mut extra_define_refs: Vec<(&str, &str)> = extra_defines
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    push_ray_query_define(devices, device_handle, &mut extra_define_refs);

    let result = slang_compiler
        .compile_bindless_with_reflection_and_defines(
            &slang_source,
            crate::slang::ShaderTarget::Spirv,
            &[(entry_point_name, stage)],
            &search_path_refs,
            &extra_define_refs,
            &layout_checks_snapshot,
            optimization_level,
        )
        .with_context(|| format!("Failed to compile {entry_point_name} shader"))?;

    let spirv_data = result
        .shader
        .as_spirv()
        .context("Invalid SPIR-V output")?
        .to_vec();
    let reflection = {
        let mut r = result.reflection;
        if r.push_constant_categories.is_empty() {
            r.push_constant_categories =
                crate::slang::virtual_main::extract_push_constant_categories(&slang_source);
        }
        r
    };

    let logical_device = devices
        .get(&device_handle)
        .context("Shader's device no longer valid")?;

    let spirv_u32: &[u32] = bytemuck::cast_slice(&spirv_data);
    let module = create_spirv_module(logical_device, spirv_u32)?;

    tracing::debug!(
        "Compiled {} ({} SPIR-V words)",
        entry_point_name,
        spirv_u32.len()
    );

    dump_spirv_if_requested(entry_point_name, shader_handle, spirv_u32);

    if let Err(error) = install_compiled_stage(
        shaders,
        shader_handle,
        (stage, module, remap_fp),
        (!layout_checks_snapshot.is_empty(), reflection),
    ) {
        unsafe { logical_device.device.destroy_shader_module(module) };
        return Err(error);
    }

    Ok(module)
}

/// Adds `NGPU_RAY_QUERY` when ray query or RT pipelines are supported.
fn push_ray_query_define<'a>(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    device_handle: DeviceHandle,
    defines: &mut Vec<(&'a str, &'a str)>,
) {
    let supported = devices
        .get(&device_handle)
        .is_some_and(|ld| ld.rt_mesh.ray_tracing.ray_query || ld.rt_mesh.ray_tracing.pipelines);
    if supported && defines.iter().all(|(k, _)| *k != "NGPU_RAY_QUERY") {
        defines.push(("NGPU_RAY_QUERY", "1"));
    }
}

fn create_spirv_module(
    logical_device: &types::LogicalDevice,
    spirv: &[u32],
) -> Result<sys::ShaderModule> {
    let create_info = sys::vk_struct!(sys::VkShaderModuleCreateInfo {
        codeSize: sys::slice_bytes(spirv),
        pCode: sys::slice_ptr(spirv)
    });
    unsafe { logical_device.device.create_shader_module(&create_info) }
        .context("Failed to create Vulkan shader module")
}

/// `stage_install` is `(stage, module, remap fingerprint)`; `reflection_update`
/// is `(clear stale layout checks, reflection)`.
fn install_compiled_stage(
    shaders: &SharedShaderTable,
    shader_handle: ShaderHandle,
    stage_install: (crate::slang::SlangStage, sys::ShaderModule, u64),
    reflection_update: (bool, crate::slang::ShaderReflection),
) -> Result<()> {
    let (stage, module, remap_fp) = stage_install;
    let (clear_layout_checks, reflection) = reflection_update;
    let mut shaders_write = shaders.write_unpoisoned();
    let shader = shaders_write.entries.require_mut(&shader_handle)?;
    store_stage_module(shader, stage, module, remap_fp);
    if clear_layout_checks {
        shader.layout_checks.clear();
    }
    merge_reflection(shader, reflection);
    drop(shaders_write);
    Ok(())
}

/// Installs SPIR-V compiled outside the backend mutex.
pub(super) fn seed_compute_stage(
    devices: &HashMap<DeviceHandle, types::SharedLogicalDevice>,
    shaders: &SharedShaderTable,
    shader_handle: ShaderHandle,
    bytecode: &[u8],
    reflection: crate::slang::ShaderReflection,
) -> Result<()> {
    let already_seeded = shaders
        .read_unpoisoned()
        .entries
        .get(&shader_handle)
        .map(|shader| shader.compute_module.is_some())
        .context("Invalid shader handle")?;
    if already_seeded {
        return Ok(());
    }

    let device_handle = {
        let shaders_read = shaders.read_unpoisoned();
        shaders_read
            .entries
            .get(&shader_handle)
            .context("Invalid shader handle")?
            .device_handle
    };
    let logical_device = devices
        .get(&device_handle)
        .context("Shader's device no longer valid")?;
    let spirv_u32: &[u32] = bytemuck::cast_slice(bytecode);
    let create_info = sys::vk_struct!(sys::VkShaderModuleCreateInfo {
        codeSize: sys::slice_bytes(spirv_u32),
        pCode: sys::slice_ptr(spirv_u32)
    });
    let module = unsafe { logical_device.device.create_shader_module(&create_info) }
        .context("Failed to create Vulkan shader module")?;

    tracing::debug!("Seeded compute shader ({} SPIR-V words)", spirv_u32.len());

    if let Ok(dump_dir) = std::env::var("NGPU_DUMP_SHADERS") {
        use std::io::Write;
        let dir = std::path::Path::new(&dump_dir);
        let _ = std::fs::create_dir_all(dir);
        let path = dir.join(format!("cs_main_h{shader_handle}_vulkan.spv"));
        if let Ok(mut file) = std::fs::File::create(&path) {
            let spirv_bytes: &[u8] = bytemuck::cast_slice(spirv_u32);
            let _ = file.write_all(spirv_bytes);
            tracing::info!("Dumped SPIR-V bytecode to {}", path.display());
        }
    }

    let mut shaders_write = shaders.write_unpoisoned();
    let Some(shader) = shaders_write.entries.get_mut(&shader_handle) else {
        drop(shaders_write);
        unsafe { logical_device.device.destroy_shader_module(module) };
        anyhow::bail!("Invalid shader handle");
    };
    if shader.compute_module.is_some() {
        unsafe {
            logical_device.device.destroy_shader_module(module);
        }
        return Ok(());
    }
    shader.compute_module = Some(module);
    shader.layout_checks.clear();
    merge_compute_reflection(shader, reflection);
    drop(shaders_write);
    Ok(())
}

fn merge_compute_reflection(shader: &mut ShaderState, reflection: crate::slang::ShaderReflection) {
    if let Some(ref mut existing) = shader.reflection {
        for pb in &reflection.parameter_blocks {
            if !existing.parameter_blocks.iter().any(|p| p.name == pb.name) {
                existing.parameter_blocks.push(pb.clone());
            }
        }
        if existing.push_constant_categories.is_empty() {
            existing.push_constant_categories = reflection.push_constant_categories;
        }
        if existing.binding_element_strides.is_empty() {
            existing.binding_element_strides = reflection.binding_element_strides;
        }
    } else {
        shader.reflection = Some(reflection);
    }
}
