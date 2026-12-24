use super::super::shared::{ShaderDesc, ShaderStageCompileDesc};
use super::super::{DeviceHandle, ShaderHandle};
use super::mtl;
use super::types::{MetalState, ShaderState};
use crate::slang::{ShaderTarget, SlangCompiler, SlangStage};
use anyhow::{Context, Result};
use mtl::Library;
use mtl::MTLDevice as _;
use objc2::runtime::Bool;
use objc2::{msg_send, sel};
use std::collections::HashMap;

/// The bindless argument buffer must be `device`, not `constant`: its storage
/// array is declared sampled (array-of-write is unsupported on the Apple
/// Paravirtual device) and cast to read-write at the accessor, and the
/// sampled-to-read_write conversion operator is not `constant`-qualified.
/// Slang inlines the accessor helper, so a thread-space parameter does not
/// help; the handle stays a `constant` lvalue and Metal rejects the cast.
fn patch_bindless_argument_buffer_device(msl: &str) -> String {
    const STRUCT: &str = "NgpuBindlessResources";
    if !msl.contains(STRUCT) {
        return msl.to_string();
    }
    let mut out = String::with_capacity(msl.len());
    let mut rest = msl;
    while let Some(idx) = rest.find(STRUCT) {
        let (head, tail) = rest.split_at(idx);
        out.push_str(head);
        // Struct name plus generated suffix, then ` constant*`.
        let name_len = tail
            .find(|c: char| !c.is_alphanumeric() && c != '_')
            .unwrap_or(tail.len());
        let (name, after) = tail.split_at(name_len);
        out.push_str(name);
        if let Some(after) = after.strip_prefix(" constant*") {
            out.push_str(" device*");
            rest = after;
        } else {
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

/// Fix Slang MSL codegen bugs on Metal: (A) `EntryPointParams_0` emitted without
/// `constant*`/`[[buffer(1)]]` (wave intrinsics + cross-module `[ForceInline]`
/// `groupshared` param) — restore both, pointer member access, deref copy;
/// (B) `threadgroup` array copied per-thread — make it a `threadgroup` reference
/// so cross-thread writes reach shared memory.
pub(super) fn patch_compute_msl(msl: &str) -> String {
    let s = patch_compute_msl_entry_point_params(msl);
    patch_msl_threadgroup_copies(&s)
}

fn patch_compute_msl_entry_point_params(msl: &str) -> String {
    const EP_NEEDLE: &str = "EntryPointParams_0 ";

    if !msl.contains("EntryPointParams_0") || msl.contains("EntryPointParams_0 constant*") {
        return msl.to_string();
    }
    let Some(var_name) = msl.split(EP_NEEDLE).skip(1).find_map(|after| {
        let var_end = after.find(is_not_identifier).unwrap_or(after.len());
        let (var, tail) = after.split_at_checked(var_end)?;
        (!var.is_empty() && tail.starts_with(')')).then_some(var)
    }) else {
        return msl.to_string();
    };

    let old_param = format!("{}{}{}", EP_NEEDLE, var_name, ")");
    let new_param = format!("{EP_NEEDLE}constant* {var_name} [[buffer(1)]])");
    let mut s = msl.replacen(&old_param, &new_param, 1);

    let dot = format!("{var_name}.");
    let arrow = format!("{var_name}->");
    s = s.replace(&dot, &arrow);

    let assign = format!("= {var_name};");
    let deref = format!("= *{var_name};");
    s = s.replace(&assign, &deref);

    s
}

fn is_not_identifier(c: char) -> bool {
    !c.is_alphanumeric() && c != '_'
}

/// Bug B: `thread array<T, int(N)> VAR = *kernelContext_M->FIELD;` (explicit or
/// implicit `thread`) and secondary copies of such a `VAR` become `threadgroup`
/// references.
fn patch_msl_threadgroup_copies(msl: &str) -> String {
    if !msl.contains("= *kernelContext") {
        return msl.to_string();
    }
    let mut tg_ref_vars: std::collections::HashSet<String> = std::collections::HashSet::new();

    let mut result = String::with_capacity(msl.len() + 128);
    for line in msl.lines() {
        let trimmed = line.trim_start();

        let is_p1_explicit =
            trimmed.starts_with("thread array<") && line.contains("= *kernelContext");
        let is_p1_implicit = !trimmed.starts_with("thread")
            && trimmed.starts_with("array<")
            && line.contains("= *kernelContext");
        let is_p2 = trimmed.starts_with("thread array<")
            && !line.contains("= *kernelContext")
            && line
                .split_once(" = ")
                .is_some_and(|(_, rhs)| tg_ref_vars.contains(rhs.trim_end_matches(';').trim()));

        let patched = if is_p1_explicit || is_p1_implicit || is_p2 {
            let s = if is_p1_implicit {
                line.split_once("array<").map_or_else(
                    || line.to_string(),
                    |(indent, rest)| format!("{indent}thread array<{rest}"),
                )
            } else {
                line.to_string()
            };
            let s = s.replacen("thread array<", "threadgroup array<", 1);
            bind_threadgroup_reference(&s, &mut tg_ref_vars)
        } else {
            line.to_string()
        };
        result.push_str(&patched);
        result.push('\n');
    }
    if !msl.ends_with('\n') && result.ends_with('\n') {
        result.pop();
    }
    result
}

/// Rewrite `> VAR =` to `>& VAR =`, recording `VAR`; unchanged if shape absent.
fn bind_threadgroup_reference(
    line: &str,
    references: &mut std::collections::HashSet<String>,
) -> String {
    let (Some(gt), Some(eq)) = (line.rfind("> "), line.find(" = ")) else {
        return line.to_string();
    };
    if gt >= eq {
        return line.to_string();
    }
    let Some((head, tail)) = line.split_at_checked(gt + 1) else {
        return line.to_string();
    };
    let variable = tail
        .strip_prefix(' ')
        .and_then(|after_gt| after_gt.split_once(is_not_identifier))
        .map(|(name, _)| name)
        .filter(|name| !name.is_empty());
    references.extend(variable.map(str::to_string));
    format!("{head}&{tail}")
}

/// Strip `[[stage_in]]` only where the same line has `thread*` (Slang's invalid
/// internal wrapper); the real entry point's value parameter keeps it. A
/// file-global search broke simple vertex shaders.
pub(super) fn patch_vertex_stage_in_pointer(msl: &str) -> String {
    const STAGE_IN: &str = "[[stage_in]]";

    let Some((before, after)) = msl.split_once(STAGE_IN) else {
        return msl.to_string();
    };

    let line_head = before.rsplit('\n').next().unwrap_or(before);
    let line_tail = after.split('\n').next().unwrap_or(after);
    if ![line_head, line_tail]
        .iter()
        .any(|part| part.contains("thread*"))
    {
        return msl.to_string();
    }

    let mut result = String::with_capacity(msl.len());
    result.push_str(before.trim_end());
    result.push_str(after);
    result
}

/// Mesh `[[user(TEXCOORD0)]]` vs fragment `[[user(TEXCOORD)]]`/`_1`: Metal
/// requires exact matches or PSO creation fails.
pub(super) fn patch_mesh_msl_user_semantics(msl: &str) -> String {
    const PREFIX: &str = "[[user(";
    let mut out = String::with_capacity(msl.len() + 8);
    let mut rest = msl;
    while let Some((head, after)) = rest.split_once(PREFIX) {
        out.push_str(head);
        let (ident, tail) = split_prefix(after, char::is_ascii_alphabetic);
        let (digits, tail) = split_prefix(tail, char::is_ascii_digit);
        let Some(next) = tail
            .strip_prefix(")]]")
            .filter(|_| !ident.is_empty() && !digits.is_empty())
        else {
            out.push_str(PREFIX);
            rest = after;
            continue;
        };
        out.push_str(PREFIX);
        out.push_str(ident);
        if digits != "0" {
            out.push('_');
            out.push_str(digits);
        }
        out.push_str(")]]");
        rest = next;
    }
    out.push_str(rest);
    out
}

fn split_prefix(text: &str, accept: fn(&char) -> bool) -> (&str, &str) {
    let end = text.find(|c: char| !accept(&c)).unwrap_or(text.len());
    text.split_at_checked(end).unwrap_or((text, ""))
}

/// Slang leaves vertex `EntryPointParams_0` unexposed (no `[[buffer(1)]]`), so
/// `entryPointParams_0` is garbage. Inject the parameter and wire the field;
/// only when the bug is present.
pub(super) fn patch_vertex_msl_entry_point_params(msl: &str) -> String {
    const ASSIGN_NEEDLE: &str = ")->gNgpu_0 = ";

    const SIG_REPLACEMENT: &str =
        "[[buffer(0)]], EntryPointParams_0 constant* _ngpu_ep [[buffer(1)]])";

    const SIG_NEEDLE: &str = "[[buffer(0)]])";

    if !msl.contains("EntryPointParams_0") {
        return msl.to_string();
    }
    if msl.contains("EntryPointParams_0 constant*") && msl.contains("[[buffer(1)]]") {
        return msl.to_string();
    }

    let Some((head, tail)) = msl.split_once(SIG_NEEDLE) else {
        return msl.to_string();
    };
    let patched = format!("{head}{SIG_REPLACEMENT}{tail}");

    let Some((prefix, after_arrow)) = patched.split_once(ASSIGN_NEEDLE) else {
        return patched;
    };
    let Some((_, kctx_name)) = prefix.rsplit_once("(&") else {
        return patched;
    };
    let Some((assignment_rest, tail)) = after_arrow.split_once(';') else {
        return patched;
    };
    let injection = format!("\n    (&{kctx_name})->entryPointParams_0 = _ngpu_ep;");
    format!("{prefix}{ASSIGN_NEEDLE}{assignment_rest};{injection}{tail}")
}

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

fn patch_msl_for_stage(stage: SlangStage, entry_point: &str, raw_msl: String) -> String {
    let log_if_changed = |before: &str, after: &str, what: &str| {
        if before != after {
            tracing::debug!("Applied {what} for {entry_point}");
        }
    };
    let raw_msl = patch_bindless_argument_buffer_device(&raw_msl);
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

    let raw_msl = result
        .shader
        .as_str()
        .context("Failed to get MSL source")?
        .to_string();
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
    let supports_raytracing = state
        .devices
        .logical
        .get(&scratch.device_handle)
        .context("Shader's device no longer valid")?
        .device
        .supportsRaytracing();
    let mtl_dev = state
        .devices
        .logical
        .get(&scratch.device_handle)
        .context("Shader's device no longer valid")?
        .device
        .clone();
    let search_path_refs: Vec<&str> = scratch.search_paths.iter().map(String::as_str).collect();
    let mut extra_defines: Vec<(&str, &str)> = scratch
        .defines
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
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

pub(super) fn ensure_stage_compiled(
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

pub(super) fn stage_library(shader: &ShaderState, stage: SlangStage) -> Option<&Library> {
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
pub(super) fn create(
    devices: &HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
    shaders: &mut HashMap<ShaderHandle, ShaderState>,
    next_shader_handle: &mut ShaderHandle,
    desc: ShaderDesc<'_>,
) -> Result<ShaderHandle> {
    devices.get(&desc.device).context("Invalid device handle")?;

    let handle = *next_shader_handle;
    *next_shader_handle += 1;

    shaders.insert(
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
            vertex_library: None,
            fragment_library: None,
            compute_library: None,
            extra_libraries: HashMap::new(),
            reflection: None,
            layout_checks: desc.layout_checks,
            stage_slot_remaps: HashMap::new(),
            remapped_libraries: HashMap::new(),
        },
    );

    tracing::debug!("Created shader handle {} (compilation deferred)", handle);
    Ok(handle)
}

pub(super) fn destroy(
    _devices: &HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
    shaders: &mut HashMap<ShaderHandle, ShaderState>,
    shader_handle: ShaderHandle,
) {
    shaders.remove(&shader_handle);
}

#[cfg(test)]
mod tests {
    use super::{
        patch_bindless_argument_buffer_device, patch_compute_msl,
        patch_compute_msl_entry_point_params, patch_mesh_msl_user_semantics,
        patch_msl_threadgroup_copies, patch_vertex_msl_entry_point_params,
        patch_vertex_stage_in_pointer,
    };

    /// Strip wrapper `[[stage_in]]` on `thread*`; keep the entry point's.
    #[test]
    fn stage_in_stripped_from_internal_thread_pointer_fn() {
        let msl = concat!(
            "StaticVarying_0 vs_main_0(",
            "const StaticVertexIn_0 thread* _pt0_0 [[stage_in]], ",
            "KernelContext_0 thread* kernelContext_4)\n",
            "{\n    return _pt0_0;\n}\n",
            "[[vertex]] vs_main_Result_0 vs_main(",
            "vertexInput_0 _S19 [[stage_in]], ",
            "NgpuBindlessResources_default_0 constant* gNgpu_1 [[buffer(0)]], ",
            "EntryPointParams_0 constant* _ngpu_ep [[buffer(1)]])\n",
            "{\n    return _S19;\n}\n",
        );

        let out = patch_vertex_stage_in_pointer(msl);

        assert!(
            out.contains("thread* _pt0_0,"),
            "thread pointer parameter should remain without [[stage_in]]"
        );
        assert!(
            !out.contains("_pt0_0 [[stage_in]]"),
            "[[stage_in]] must be stripped from the thread* pointer parameter"
        );

        assert!(
            out.contains("_S19 [[stage_in]]"),
            "[[stage_in]] on the real vertex entry point must not be touched"
        );
    }

    /// Regression: helper `thread*` without `[[stage_in]]` must not trigger stripping.
    #[test]
    fn stage_in_preserved_when_thread_star_only_in_helper_fn() {
        let msl = concat!(
            "VertexOutput_0 _ngpu_user_vs_main_0(const VertexInput_0 thread* input_0)\n",
            "{\n    return *input_0;\n}\n",
            "[[vertex]] vs_main_Result_0 vs_main(vertexInput_0 _S1 [[stage_in]])\n",
            "{\n    return _S1;\n}\n",
        );

        let out = patch_vertex_stage_in_pointer(msl);

        assert_eq!(
            out, msl,
            "MSL must be unchanged when [[stage_in]] is only on a value-type entry point"
        );
    }

    #[test]
    fn stage_in_noop_when_absent() {
        let msl = "[[kernel]] void cs_main(device uint* buf [[buffer(0)]])\n{\n}\n";
        let out = patch_vertex_stage_in_pointer(msl);
        assert_eq!(
            out, msl,
            "MSL without [[stage_in]] must pass through unchanged"
        );
    }

    #[test]
    fn bindless_argument_buffer_is_device() {
        let msl = concat!(
            "struct KernelContext_0 { NgpuBindlessResources_default_0 constant* gNgpu_0; };\n",
            "[[kernel]] void cs_main(NgpuBindlessResources_default_0 constant* gNgpu_1 [[buffer(0)]], ",
            "EntryPointParams_0 constant* ep [[buffer(1)]]) {}\n",
        );
        let out = patch_bindless_argument_buffer_device(msl);
        assert!(
            !out.contains("NgpuBindlessResources_default_0 constant*"),
            "{out}"
        );
        assert_eq!(
            out.matches("NgpuBindlessResources_default_0 device*")
                .count(),
            2
        );
        assert!(out.contains("EntryPointParams_0 constant*"), "{out}");
        assert_eq!(patch_bindless_argument_buffer_device(&out), out);
    }

    #[test]
    fn mesh_user_semantics_match_fragment_stage_in() {
        let mesh = concat!(
            "struct Varying_0 {\n",
            "    float4 position_0 [[position]];\n",
            "    float dist_0 [[user(TEXCOORD0)]];\n",
            "    float2 tile_uv_0 [[user(TEXCOORD1)]];\n",
            "    uint flag_0 [[user(TEXCOORD2)]];\n",
            "};\n",
        );
        let out = patch_mesh_msl_user_semantics(mesh);
        assert!(out.contains("[[user(TEXCOORD)]]"), "{out}");
        assert!(out.contains("[[user(TEXCOORD_1)]]"), "{out}");
        assert!(out.contains("[[user(TEXCOORD_2)]]"), "{out}");
        assert!(!out.contains("[[user(TEXCOORD0)]]"), "{out}");
        assert!(!out.contains("[[user(TEXCOORD1)]]"), "{out}");
        assert_eq!(patch_mesh_msl_user_semantics(&out), out);
    }

    /// Inject `[[buffer(1)]]` and wire `entryPointParams_0`.
    #[test]
    fn vertex_ep_params_injected_when_buffer1_missing() {
        let msl = concat!(
            "struct EntryPointParams_0 { uint _bw0_0; };\n",
            "struct KernelContext_0 {\n",
            "    NgpuBindlessResources_default_0 constant* gNgpu_0;\n",
            "    EntryPointParams_0 constant* entryPointParams_0;\n",
            "};\n",
            "[[vertex]] vs_main_Result_0 vs_main(",
            "vertexInput_0 _S19 [[stage_in]], ",
            "NgpuBindlessResources_default_0 constant* gNgpu_1 [[buffer(0)]])\n",
            "{\n",
            "    KernelContext_0 kernelContext_5;\n",
            "    (&kernelContext_5)->gNgpu_0 = gNgpu_1;\n",
            "    return _S19;\n",
            "}\n",
        );

        let out = patch_vertex_msl_entry_point_params(msl);

        assert!(
            out.contains("EntryPointParams_0 constant* _ngpu_ep [[buffer(1)]])"),
            "[[buffer(1)]] parameter must be injected into the entry-point signature"
        );
        assert!(
            out.contains("(&kernelContext_5)->entryPointParams_0 = _ngpu_ep;"),
            "entryPointParams_0 field must be wired to _ngpu_ep in the entry-point body"
        );
        assert!(
            out.contains("[[buffer(0)]]"),
            "[[buffer(0)]] binding must remain after the patch"
        );
    }

    #[test]
    fn vertex_ep_params_noop_when_already_correct() {
        let msl = concat!(
            "struct EntryPointParams_0 { uint _bw0_0; };\n",
            "[[vertex]] vs_main_Result_0 vs_main(",
            "vertexInput_0 _S19 [[stage_in]], ",
            "NgpuBindlessResources_default_0 constant* gNgpu_1 [[buffer(0)]], ",
            "EntryPointParams_0 constant* _ngpu_ep [[buffer(1)]])\n",
            "{\n    return _S19;\n}\n",
        );

        let out = patch_vertex_msl_entry_point_params(msl);
        assert_eq!(
            out, msl,
            "MSL with correct [[buffer(1)]] must pass through unchanged"
        );
    }

    #[test]
    fn vertex_ep_params_noop_when_no_entry_point_params() {
        let msl = concat!(
            "[[vertex]] vs_main_Result_0 vs_main(vertexInput_0 _S1 [[stage_in]])\n",
            "{\n    return _S1;\n}\n",
        );

        let out = patch_vertex_msl_entry_point_params(msl);
        assert_eq!(
            out, msl,
            "MSL without EntryPointParams_0 must pass through unchanged"
        );
    }

    /// Fragment stages already emit `[[buffer(1)]]`: no-op.
    #[test]
    fn vertex_ep_params_noop_for_correctly_bound_fragment_shader() {
        let msl = concat!(
            "struct EntryPointParams_0 { uint _bw0_0; };\n",
            "[[fragment]] pixelOutput_0 fs_main(",
            "pixelInput_0 _S11 [[stage_in]], ",
            "NgpuBindlessResources_default_0 constant* gNgpu_1 [[buffer(0)]], ",
            "EntryPointParams_0 constant* entryPointParams_1 [[buffer(1)]])\n",
            "{\n    return _S11;\n}\n",
        );

        let out = patch_vertex_msl_entry_point_params(msl);
        assert_eq!(
            out, msl,
            "Fragment shader with correct [[buffer(1)]] must pass through unchanged"
        );
    }

    /// Bug A: fix signature, member access, and struct copy.
    #[test]
    fn compute_ep_params_patched_when_missing_constant_ptr() {
        let msl = concat!(
            "struct EntryPointParams_0 { uint _bw0_0; };\n",
            "[[kernel]] void cs_main(\n",
            "    device uint* buf [[buffer(0)]],\n",
            "    EntryPointParams_0 epVar0)\n",
            "{\n",
            "    uint v = epVar0._bw0_0;\n",
            "    uint w = epVar0._bw0_0;\n",
            "    KernelContext_0 kc2 = epVar0;\n",
            "}\n",
        );

        let out = patch_compute_msl_entry_point_params(msl);

        assert!(
            out.contains("EntryPointParams_0 constant* epVar0 [[buffer(1)]])"),
            "entry-point parameter must be fixed to `constant* epVar0 [[buffer(1)]]`"
        );
        assert!(
            out.contains("epVar0->_bw0_0"),
            "member access must be rewritten from . to ->"
        );
        assert!(
            out.contains("= *epVar0;"),
            "struct-copy assignment must be rewritten to dereference the pointer"
        );
    }

    #[test]
    fn compute_ep_params_noop_when_already_correct() {
        let msl = concat!(
            "struct EntryPointParams_0 { uint _bw0_0; };\n",
            "[[kernel]] void cs_main(\n",
            "    device uint* buf [[buffer(0)]],\n",
            "    EntryPointParams_0 constant* epVar0 [[buffer(1)]])\n",
            "{\n}\n",
        );

        let out = patch_compute_msl_entry_point_params(msl);
        assert_eq!(
            out, msl,
            "MSL with correct constant* must pass through unchanged"
        );
    }

    #[test]
    fn compute_ep_params_noop_when_absent() {
        let msl = concat!(
            "[[kernel]] void cs_main(device uint* buf [[buffer(0)]])\n",
            "{\n    buf[0] = 42;\n}\n",
        );

        let out = patch_compute_msl_entry_point_params(msl);
        assert_eq!(
            out, msl,
            "MSL without EntryPointParams_0 must pass through unchanged"
        );
    }

    /// Pattern 1a: explicit `thread` copy becomes a reference.
    #[test]
    fn threadgroup_copies_explicit_thread_patched() {
        let msl = concat!(
            "[[kernel]] void cs_main()\n",
            "{\n",
            "    thread array<uint, int(64)> scratch = *kernelContext_0->shared_data;\n",
            "    scratch[0] = 1;\n",
            "}\n",
        );

        let out = patch_msl_threadgroup_copies(msl);

        assert!(
            out.contains("threadgroup array<uint, int(64)>& scratch"),
            "explicit thread copy must become a threadgroup reference"
        );
        assert!(
            !out.contains("thread array<uint"),
            "thread address space must be replaced by threadgroup"
        );
    }

    /// Pattern 1b: implicit `thread` copy becomes a reference.
    #[test]
    fn threadgroup_copies_implicit_thread_patched() {
        let msl = concat!(
            "[[kernel]] void cs_main()\n",
            "{\n",
            "    array<uint, int(64)> scratch = *kernelContext_0->shared_data;\n",
            "    scratch[0] = 1;\n",
            "}\n",
        );

        let out = patch_msl_threadgroup_copies(msl);

        assert!(
            out.contains("threadgroup array<uint, int(64)>& scratch"),
            "implicit thread copy must become a threadgroup reference"
        );
    }

    /// Pattern 2: secondary copy of a fixed variable is also patched.
    #[test]
    fn threadgroup_copies_secondary_copy_also_patched() {
        let msl = concat!(
            "[[kernel]] void cs_main()\n",
            "{\n",
            "    thread array<uint, int(64)> scratch = *kernelContext_0->shared_data;\n",
            "    thread array<uint, int(64)> local = scratch;\n",
            "    local[0] = 1;\n",
            "}\n",
        );

        let out = patch_msl_threadgroup_copies(msl);

        assert!(
            out.contains("threadgroup array<uint, int(64)>& scratch"),
            "pattern-1 variable must become a threadgroup reference"
        );
        assert!(
            out.contains("threadgroup array<uint, int(64)>& local"),
            "pattern-2 copy of a tg-ref variable must also become a threadgroup reference"
        );
        assert!(
            !out.contains("thread array<uint"),
            "no thread array copies must remain after patching"
        );
    }

    #[test]
    fn threadgroup_copies_noop_when_no_kernelcontext_copy() {
        let msl = concat!(
            "[[kernel]] void cs_main()\n",
            "{\n",
            "    thread uint x = 0;\n",
            "    x = 1;\n",
            "}\n",
        );

        let out = patch_msl_threadgroup_copies(msl);
        assert_eq!(
            out, msl,
            "MSL without kernelContext copies must pass through unchanged"
        );
    }

    /// Both bugs present: one call fixes both.
    #[test]
    fn patch_compute_msl_fixes_both_bugs() {
        let msl = concat!(
            "struct EntryPointParams_0 { uint _bw0_0; };\n",
            "[[kernel]] void cs_main(\n",
            "    device uint* buf [[buffer(0)]],\n",
            "    EntryPointParams_0 epVar0)\n",
            "{\n",
            "    thread array<uint, int(32)> scratch = *kernelContext_0->shared_data;\n",
            "    buf[0] = epVar0._bw0_0 + scratch[0];\n",
            "}\n",
        );

        let out = patch_compute_msl(msl);

        assert!(
            out.contains("EntryPointParams_0 constant* epVar0 [[buffer(1)]])"),
            "Bug A: entry-point parameter must be fixed to constant*"
        );
        assert!(
            out.contains("epVar0->_bw0_0"),
            "Bug A: member access must be rewritten to ->"
        );

        assert!(
            out.contains("threadgroup array<uint, int(32)>& scratch"),
            "Bug B: thread array copy must become a threadgroup reference"
        );
    }

    #[test]
    fn patch_compute_msl_noop_when_clean() {
        let msl = concat!(
            "[[kernel]] void cs_main(device uint* buf [[buffer(0)]])\n",
            "{\n",
            "    buf[0] = 42;\n",
            "}\n",
        );

        let out = patch_compute_msl(msl);
        assert_eq!(
            out, msl,
            "clean MSL must pass through the orchestrator unchanged"
        );
    }
}
