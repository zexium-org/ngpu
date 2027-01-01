use super::super::super::shared::ShaderStageCompileDesc;
use super::super::super::{DeviceHandle, ShaderHandle};
use super::super::mtl;
use super::super::types::{MetalState, ShaderState};
use super::patch::{
    patch_compute_msl, patch_mesh_msl_user_semantics, patch_vertex_msl_entry_point_params,
    patch_vertex_stage_in_pointer,
};
use crate::slang::{ShaderTarget, SlangCompiler, SlangStage};
use anyhow::{Context, Result};
use mtl::Library;
use mtl::MTLDevice as _;
use objc2::runtime::Bool;
use objc2::{msg_send, sel};

fn log_parameter_blocks(reflection: &crate::slang::ShaderReflection, entry_point: &str) {
    if reflection.parameter_blocks.is_empty() {
        return;
    }
    tracing::debug!(
        "Shader {} has {} ParameterBlock(s):",
        entry_point,
        reflection.parameter_blocks.len()
    );
    for pb in &reflection.parameter_blocks {
        tracing::debug!(
            "  - {} at slot {} (size={}, alignment={}, fields={})",
            pb.name,
            pb.binding_slot,
            pb.size,
            pb.alignment,
            pb.fields.len()
        );
        for field in &pb.fields {
            tracing::debug!(
                "    - {}: {:?} at offset {} (size={})",
                field.name,
                field.resource_kind,
                field.offset,
                field.size
            );
        }
    }
}

fn patch_msl_for_stage(stage: SlangStage, entry_point: &str, raw_msl: &str) -> String {
    let log_if_changed = |before: &str, after: &str, what: &str| {
        if before != after {
            tracing::debug!("Applied {what} for {entry_point}");
        }
    };
    let raw_msl = raw_msl.to_string();
    match stage {
        SlangStage::Vertex => {
            let patched = patch_vertex_msl_entry_point_params(&raw_msl);
            log_if_changed(
                &raw_msl,
                &patched,
                "vertex EntryPointParams [[buffer(1)]] patch",
            );
            let patched2 = patch_vertex_stage_in_pointer(&patched);
            log_if_changed(
                &patched,
                &patched2,
                "vertex [[stage_in]] pointer-to-value patch",
            );
            patched2
        }
        SlangStage::Compute => {
            let patched = patch_compute_msl(&raw_msl);
            log_if_changed(
                &raw_msl,
                &patched,
                "compute MSL patches (EntryPointParams / threadgroup copy)",
            );
            patched
        }
        SlangStage::Mesh => {
            let patched = patch_mesh_msl_user_semantics(&raw_msl);
            log_if_changed(&raw_msl, &patched, "mesh [[user]] semantic rename patch");
            patched
        }
        _ => raw_msl,
    }
}

/// Dump to `$NGPU_DUMP_SHADERS` when set; failures ignored.
fn dump_msl_if_requested(entry_point: &str, msl: &str) {
    use std::io::Write;
    use std::sync::atomic::{AtomicU32, Ordering};
    static DUMP_IDX: AtomicU32 = AtomicU32::new(0);
    let Ok(dump_dir) = std::env::var("NGPU_DUMP_SHADERS") else {
        return;
    };
    let idx = DUMP_IDX.fetch_add(1, Ordering::Relaxed);
    let dir = std::path::Path::new(&dump_dir);
    let _ = std::fs::create_dir_all(dir);
    let filename = format!("{idx:03}_{entry_point}.metal");
    if let Ok(mut f) = std::fs::File::create(dir.join(&filename)) {
        let _ = f.write_all(msl.as_bytes());
        tracing::info!("Dumped MSL to {}/{}", dump_dir, filename);
    }
}

/// Precise math, falling back to `fastMathEnabled = NO` on older OSes.
fn enable_precise_math(options: &mtl::CompileOptions) {
    const MTL_MATH_MODE_SAFE: isize = 0;
    const MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST: isize = 0;
    let raw = objc2::rc::Retained::as_ptr(options);
    unsafe {
        let supports_split: Bool =
            msg_send![raw, respondsToSelector: sel!(setMathFloatingPointFunctions:)];
        if supports_split.as_bool() {
            let (): () = msg_send![raw, setMathMode: MTL_MATH_MODE_SAFE];
            let (): () = msg_send![raw, setMathFloatingPointFunctions: MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST];
        } else {
            let (): () = msg_send![raw, setFastMathEnabled: Bool::NO];
        }
    }
}

fn compile_stage_with_reflection(
    slang_compiler: &SlangCompiler,
    device: &mtl::Device,
    desc: &ShaderStageCompileDesc<'_>,
) -> Result<(Library, Option<crate::slang::ShaderReflection>)> {
    let compile_outcome = slang_compiler.compile_bindless_with_reflection_and_defines(
        desc.slang_source,
        ShaderTarget::Metal,
        &[(desc.entry_point, desc.stage)],
        desc.search_paths,
        desc.extra_defines,
        desc.layout_checks,
        desc.optimization_level,
    );

    let result = compile_outcome
        .with_context(|| format!("Failed to compile {} shader stage", desc.entry_point))?;

    log_parameter_blocks(&result.reflection, desc.entry_point);

    let raw_msl = result.shader.as_str().context("Failed to get MSL source")?;
    let precise_math = desc.stage == SlangStage::Compute
        && desc
            .extra_defines
            .iter()
            .any(|(name, _)| *name == crate::shader::PRECISE_MATH_DEFINE);
    let msl_source = patch_msl_for_stage(desc.stage, desc.entry_point, raw_msl);

    tracing::debug!(
        "Compiled MSL {} shader ({} bytes)",
        desc.entry_point,
        msl_source.len()
    );
    dump_msl_if_requested(desc.entry_point, &msl_source);

    let options = mtl::MTLCompileOptions::new();
    if precise_math {
        enable_precise_math(&options);
    }
    let library = device
        .newLibraryWithSource_options_error(
            &mtl::NSString::from_str(&msl_source),
            Some(options.as_ref()),
        )
        .map_err(|e| {
            anyhow::anyhow!(
                "Failed to create Metal library for {}: {}",
                desc.entry_point,
                e
            )
        })?;

    Ok((library, Some(result.reflection)))
}

/// Inputs copied out so compilation need not borrow `MetalState`.
struct CompileScratch {
    device_handle: DeviceHandle,
    slang_source: String,
    search_paths: Vec<String>,
    optimization_level: crate::types::OptimizationLevel,
    defines: Vec<(String, String)>,
    layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    entry_point: &'static str,
}

fn slot_remap_fingerprint_of(shader: &ShaderState, stage: SlangStage) -> u64 {
    shader
        .stage_slot_remaps
        .get(&stage)
        .map_or(0, crate::slang::graphics_link::slot_remap_fingerprint)
}

fn identity_library_missing(shader: &ShaderState, stage: SlangStage) -> Result<bool> {
    Ok(match stage {
        SlangStage::Vertex => shader.vertex_library.is_none(),
        SlangStage::Fragment => shader.fragment_library.is_none(),
        SlangStage::Compute => shader.compute_library.is_none(),
        SlangStage::RayGeneration
        | SlangStage::Intersection
        | SlangStage::AnyHit
        | SlangStage::ClosestHit
        | SlangStage::Miss
        | SlangStage::Callable
        | SlangStage::Mesh
        | SlangStage::Amplification => !shader.extra_libraries.contains_key(&stage),
        other => anyhow::bail!("Unsupported shader stage: {other:?}"),
    })
}

/// `None` when the stage library is already cached.
fn compile_scratch(shader: &ShaderState, stage: SlangStage) -> Result<Option<CompileScratch>> {
    let fingerprint = slot_remap_fingerprint_of(shader, stage);
    if fingerprint != 0 {
        if shader
            .remapped_libraries
            .contains_key(&(stage as u32, fingerprint))
        {
            return Ok(None);
        }
    } else if !identity_library_missing(shader, stage)? {
        return Ok(None);
    }
    let entry_point = crate::slang::canonical_entry_point(stage)
        .ok_or_else(|| anyhow::anyhow!("Unsupported shader stage: {stage:?}"))?;
    let slang_source = crate::backend::shared::shader_source_with_stage_remap(
        &shader.slang_source,
        stage,
        shader.stage_slot_remaps.get(&stage),
    )
    .into_owned();
    Ok(Some(CompileScratch {
        device_handle: shader.device_handle,
        slang_source,
        search_paths: shader.search_paths.clone(),
        optimization_level: shader.optimization_level,
        defines: shader.defines.clone(),
        layout_checks: shader.layout_checks.clone(),
        entry_point,
    }))
}

fn compile_scratch_library(
    state: &mut MetalState,
    scratch: &CompileScratch,
    shader_stage: SlangStage,
) -> Result<(Library, Option<crate::slang::ShaderReflection>)> {
    let (supports_raytracing, bindless_capacity) = {
        let ld = state
            .devices
            .logical
            .get(&scratch.device_handle)
            .context("Shader's device no longer valid")?;
        (ld.device.supportsRaytracing(), ld.bindless_capacity)
    };
    let mtl_dev = state
        .devices
        .logical
        .get(&scratch.device_handle)
        .context("Shader's device no longer valid")?
        .device
        .clone();
    let search_path_refs: Vec<&str> = scratch.search_paths.iter().map(String::as_str).collect();
    // The bindless array size must match this device's argument
    // buffer, so the capacity define is backend-owned: a caller
    // define of the same name is replaced, never honoured.
    let bindless_capacity = bindless_capacity.to_string();
    let mut extra_defines: Vec<(&str, &str)> = scratch
        .defines
        .iter()
        .filter(|(k, _)| k.as_str() != "NGPU_MAX_RESOURCES")
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    extra_defines.push(("NGPU_MAX_RESOURCES", &bindless_capacity));
    if supports_raytracing && extra_defines.iter().all(|(k, _)| *k != "NGPU_RAY_QUERY") {
        extra_defines.push(("NGPU_RAY_QUERY", "1"));
    }
    let compile_desc = ShaderStageCompileDesc {
        slang_source: &scratch.slang_source,
        search_paths: &search_path_refs,
        entry_point: scratch.entry_point,
        stage: shader_stage,
        extra_defines: &extra_defines,
        layout_checks: &scratch.layout_checks,
        optimization_level: scratch.optimization_level,
    };
    let compiler = state.slang_compiler_mut_or_init()?;
    compile_stage_with_reflection(compiler, &mtl_dev, &compile_desc)
}

pub(in crate::backend::metal) fn ensure_stage_compiled(
    state: &mut MetalState,
    shader_handle: ShaderHandle,
    shader_stage: SlangStage,
) -> Result<()> {
    let scratch = {
        let shader = state
            .resources
            .shaders
            .get(&shader_handle)
            .context("Invalid shader handle")?;
        compile_scratch(shader, shader_stage)?
    };
    let Some(scratch) = scratch else {
        return Ok(());
    };

    let (library, reflection) = compile_scratch_library(state, &scratch, shader_stage)?;

    let shader = state
        .resources
        .shaders
        .get_mut(&shader_handle)
        .context("Invalid shader handle")?;
    let fingerprint = slot_remap_fingerprint_of(shader, shader_stage);
    if fingerprint != 0 {
        shader
            .remapped_libraries
            .insert((shader_stage as u32, fingerprint), library);
    } else {
        install_metal_stage_library(shader, shader_stage, library);
    }

    if shader.reflection.is_none() {
        shader.reflection = reflection.map(|mut r| {
            if r.push_constant_categories.is_empty() {
                r.push_constant_categories =
                    crate::slang::virtual_main::extract_push_constant_categories(
                        &scratch.slang_source,
                    );
            }
            r
        });
    }
    if !scratch.layout_checks.is_empty() {
        shader.layout_checks.clear();
    }
    Ok(())
}

fn install_metal_stage_library(shader: &mut ShaderState, stage: SlangStage, library: Library) {
    match stage {
        SlangStage::Vertex => shader.vertex_library = Some(library),
        SlangStage::Fragment => shader.fragment_library = Some(library),
        SlangStage::Compute => shader.compute_library = Some(library),
        SlangStage::RayGeneration
        | SlangStage::Intersection
        | SlangStage::AnyHit
        | SlangStage::ClosestHit
        | SlangStage::Miss
        | SlangStage::Callable
        | SlangStage::Mesh
        | SlangStage::Amplification => {
            shader.extra_libraries.insert(stage, library);
        }
        _ => {}
    }
}

pub(in crate::backend::metal) fn stage_library(
    shader: &ShaderState,
    stage: SlangStage,
) -> Option<&Library> {
    let fp = shader
        .stage_slot_remaps
        .get(&stage)
        .map_or(0, crate::slang::graphics_link::slot_remap_fingerprint);
    if fp != 0 {
        return shader.remapped_libraries.get(&(stage as u32, fp));
    }
    match stage {
        SlangStage::Vertex => shader.vertex_library.as_ref(),
        SlangStage::Fragment => shader.fragment_library.as_ref(),
        SlangStage::Compute => shader.compute_library.as_ref(),
        _ => shader.extra_libraries.get(&stage),
    }
}
