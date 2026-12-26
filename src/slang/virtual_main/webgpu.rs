use super::cuda_layout::{cuda_texture_element, hlsl_scalar_from_uint_word, resolve_cuda_params};
use super::entry_transform::scalar_specialization_macro;
use super::native::StageRemaps;
use super::types::{EntryDef, Param, ParamItem, ParamKind, SvKind};
use std::collections::HashSet;
use std::fmt::Write as _;

/// Signature parameters, prologue statements and call arguments of one generated entry wrapper.
#[derive(Default)]
pub(super) struct WrapperParts {
    pub(super) signature: Vec<String>,
    pub(super) body: String,
    pub(super) call_args: Vec<String>,
    pub(super) sv_index: u32,
}

impl WrapperParts {
    /// Declares `ty name = init;` in the prologue and passes `name` to the user function.
    pub(super) fn push_typed_local(&mut self, ty: &str, name: &str, init: &str) {
        let _ = writeln!(self.body, "    {ty} {name} = {init};");
        self.call_args.push(name.to_owned());
    }

    pub(super) fn push_local(&mut self, param: &Param, init: &str) {
        self.push_typed_local(&param.ty, &param.name, init);
    }

    /// Adds the `SV_*` parameter `_svN` and the local `param` converted from it.
    pub(super) fn push_system_value(&mut self, param: &Param, sv: SvKind) {
        let arg = format!("_sv{}", self.sv_index);
        self.signature
            .push(format!("{} {} : {}", sv.primitive(), arg, sv.semantic()));
        self.push_local(param, &format!("{}({arg})", param.ty));
        self.sv_index += 1;
    }

    /// Passes the WebGPU resource global `global` to the user function.
    pub(super) fn push_webgpu_resource(&mut self, param: &Param, global: String) {
        let ty = param.ty.trim();
        if matches!(param.kind, ParamKind::Broadcast) {
            self.push_local(param, &global);
        } else if ty.starts_with("DirectSpatial<") {
            self.push_typed_local(ty, &param.name, &format!("{ty}({global})"));
        } else {
            self.call_args.push(global);
        }
    }
}

pub(super) fn write_stage_attribute(out: &mut String, entry: &EntryDef) {
    out.push_str(entry.stage.shader_attr());
    out.push('\n');
}

pub(super) fn write_numthreads_attribute(out: &mut String, entry: &EntryDef) {
    if let Some((x, y, z)) = entry.numthreads {
        let _ = writeln!(out, "[numthreads({x}, {y}, {z})]");
    }
}

/// Writes `ret name(signature)suffix { prologue; [return] user_fn(args); }` for `entry`.
pub(super) fn write_wrapper_function(
    out: &mut String,
    entry: &EntryDef,
    semantic_suffix: &str,
    parts: &WrapperParts,
) {
    let _ = write!(
        out,
        "{} {}({}){semantic_suffix} {{\n{}",
        entry.return_type,
        entry.fn_name,
        parts.signature.join(", "),
        parts.body
    );
    let user_fn = format!("_ngpu_user_{}", entry.fn_name);
    let args = parts.call_args.join(", ");
    if entry.return_type == "void" {
        let _ = writeln!(out, "    {user_fn}({args});");
    } else {
        let _ = writeln!(out, "    return {user_fn}({args});");
    }
    out.push_str("}\n\n");
}

/// Declares the `ConstantBuffer` of eight `uint` words that carries packed WebGPU scalar parameters.
pub(super) fn write_webgpu_user_params(out: &mut String, binding: u32) {
    let _ = write!(
        out,
        "struct _NgpuWgpuUserParams {{\n\
         \tuint _uw0;\n\
         \tuint _uw1;\n\
         \tuint _uw2;\n\
         \tuint _uw3;\n\
         \tuint _uw4;\n\
         \tuint _uw5;\n\
         \tuint _uw6;\n\
         \tuint _uw7;\n\
         }};\n\
         ConstantBuffer<_NgpuWgpuUserParams> _ngpu_wgpu_user : register(b{binding}, space0);\n"
    );
}

/// Most scalar dispatch parameters the WebGPU prototype packs into [`write_webgpu_user_params`].
pub(super) const WEBGPU_MAX_SCALAR_PARAMS: u32 = 8;

pub(super) fn webgpu_compute_resource_decl(
    param: &Param,
    binding: u32,
    name: &str,
) -> Result<String, String> {
    let ty = param.ty.trim();
    let (decl_ty, register) = if ty.starts_with("Scattered<") || ty == "ByteAddress" {
        (ty.to_string(), 'u')
    } else if ty.starts_with("BufRO<") || ty.starts_with("Interpolated<") {
        (ty.to_string(), 't')
    } else if ty.starts_with("DirectSpatial<") {
        let logical = cuda_texture_element(ty, "DirectSpatial<")?;
        let logical_elem = logical.split(',').next().unwrap_or(&logical).trim();
        (format!("RWTexture2D<{logical_elem}>"), 'u')
    } else if ty == "Filter" {
        (ty.to_string(), 's')
    } else if ty == "Accel" {
        ("RaytracingAccelerationStructure".to_string(), 't')
    } else if matches!(param.kind, ParamKind::Broadcast) {
        (format!("ConstantBuffer<{ty}>"), 'b')
    } else {
        return Err(format!("unsupported WebGPU resource parameter type `{ty}`"));
    };
    Ok(format!(
        "{decl_ty} {name} : register({register}{binding}, space0);"
    ))
}

pub(super) fn webgpu_graphics_resource_decl(
    param: &Param,
    binding: u32,
    name: &str,
) -> Result<String, String> {
    let ty = param.ty.trim();
    let (decl_ty, register) = if let Some(elem) = ty
        .strip_prefix("Scattered<")
        .and_then(|rest| rest.strip_suffix('>'))
    {
        (format!("BufRO<{elem}>"), 't')
    } else if ty == "ByteAddress" || ty.starts_with("BufRO<") || ty.starts_with("Interpolated<") {
        (ty.to_string(), 't')
    } else if ty.starts_with("DirectSpatial<") {
        let logical = cuda_texture_element(ty, "DirectSpatial<")?;
        let logical_elem = logical.split(',').next().unwrap_or(&logical).trim();
        (format!("RWTexture2D<{logical_elem}>"), 'u')
    } else if ty == "Filter" {
        (ty.to_string(), 's')
    } else if matches!(param.kind, ParamKind::Broadcast) {
        (format!("ConstantBuffer<{ty}>"), 'b')
    } else {
        return Err(format!("unsupported WebGPU resource parameter type `{ty}`"));
    };
    Ok(format!(
        "{decl_ty} {name} : register({register}{binding}, space0);"
    ))
}

pub(super) fn cuda_resource_param_ty(param: &Param) -> Result<String, String> {
    let ty = param.ty.trim();
    if ty.starts_with("Scattered<")
        || ty == "ByteAddress"
        || ty.starts_with("BufRO<")
        || ty.starts_with("Interpolated<")
        || ty.starts_with("DirectSpatial<")
        || ty == "Filter"
        || ty == "Accel"
    {
        Ok(ty.to_string())
    } else if matches!(param.kind, ParamKind::Broadcast) {
        // One-element read-only buffer; wrapper loads `[0]`.
        Ok(format!("StructuredBuffer<{ty}>"))
    } else {
        Err(format!("unsupported CUDA resource parameter type `{ty}`"))
    }
}

/// One `[ngpu_compute]` entry lowered to WebGPU: resource globals plus the wrapper pieces.
#[derive(Default)]
pub(super) struct WebgpuComputeEntry {
    pub(super) parts: WrapperParts,
    pub(super) resource_decls: String,
    pub(super) scalar_macros: Vec<(String, String)>,
    pub(super) resource_count: u32,
    pub(super) scalar_count: u32,
}

pub(super) fn lower_webgpu_compute_entry(
    entry: &EntryDef,
    defines: &[(&str, &str)],
) -> Result<WebgpuComputeEntry, String> {
    let mut lowered = WebgpuComputeEntry::default();
    for param in resolve_cuda_params(&entry.params, defines) {
        match &param.kind {
            ParamKind::Resource | ParamKind::Broadcast => {
                let binding = lowered.resource_count;
                let global = format!("_ngpu_wgpu_binding_{binding}");
                lowered
                    .resource_decls
                    .push_str(&webgpu_compute_resource_decl(&param, binding, &global)?);
                lowered.resource_decls.push('\n');
                lowered.parts.push_webgpu_resource(&param, global);
                lowered.resource_count += 1;
            }
            ParamKind::SystemValue(sv) => lowered.parts.push_system_value(&param, *sv),
            ParamKind::Scalar => {
                let user = lowered.scalar_count;
                let macro_name = scalar_specialization_macro(&entry.fn_name, user);
                lowered
                    .scalar_macros
                    .push((macro_name.clone(), format!("_ngpu_wgpu_user._uw{user}")));
                let init = hlsl_scalar_from_uint_word(&param.ty, &macro_name)?;
                lowered.parts.push_local(&param, &init);
                lowered.scalar_count += 1;
                if lowered.scalar_count > WEBGPU_MAX_SCALAR_PARAMS {
                    return Err(
                        "WebGPU prototype supports at most 8 scalar dispatch parameters"
                            .to_string(),
                    );
                }
            }
            ParamKind::PassThrough => {
                return Err(format!(
                    "WebGPU compute entry has unsupported pass-through parameter `{}`",
                    param.name
                ));
            }
        }
    }
    Ok(lowered)
}

pub(super) fn write_webgpu_compute_entry(
    generated: &mut String,
    entry: &EntryDef,
    lowered: &WebgpuComputeEntry,
) {
    generated.push_str(&lowered.resource_decls);
    if lowered.scalar_count > 0 {
        write_webgpu_user_params(generated, lowered.resource_count);
    }
    for (macro_name, default_expr) in &lowered.scalar_macros {
        let _ = writeln!(
            generated,
            "#ifndef {macro_name}\n#define {macro_name} {default_expr}\n#endif"
        );
    }
    write_stage_attribute(generated, entry);
    write_numthreads_attribute(generated, entry);
    write_wrapper_function(generated, entry, "", &lowered.parts);
}

/// Accumulates the WebGPU declarations and wrappers of every vertex/fragment entry.
pub(super) struct WebgpuGraphicsLowering<'a> {
    pub(super) remaps: Option<&'a StageRemaps>,
    pub(super) use_remap: bool,
    pub(super) binding: u32,
    pub(super) scalar_count: u32,
    pub(super) emitted_slots: HashSet<u32>,
    pub(super) declarations: String,
    pub(super) wrappers: String,
}

impl<'a> WebgpuGraphicsLowering<'a> {
    pub(super) fn new(remaps: Option<&'a StageRemaps>) -> Self {
        Self {
            remaps,
            use_remap: remaps.is_some_and(|m| m.values().any(|r| !r.is_empty())),
            binding: 0,
            scalar_count: 0,
            emitted_slots: HashSet::new(),
            declarations: String::from(
                "// [generated by ngpu virtual_main WebGPU graphics lowering — do not edit]\n",
            ),
            wrappers: String::new(),
        }
    }

    /// Declares the resource global for `param` once per slot and binds it into `parts`.
    pub(super) fn lower_resource(
        &mut self,
        entry: &EntryDef,
        param: &Param,
        sequential: u32,
        parts: &mut WrapperParts,
    ) -> Result<(), String> {
        let slot = if self.use_remap {
            self.remaps
                .and_then(|m| m.get(&entry.stage))
                .and_then(|m| m.get(&param.name))
                .copied()
                .unwrap_or(sequential)
        } else {
            self.binding
        };
        let global = format!("_ngpu_wgpu_binding_{slot}");
        if self.emitted_slots.insert(slot) {
            self.declarations
                .push_str(&webgpu_graphics_resource_decl(param, slot, &global)?);
            self.declarations.push('\n');
        }
        parts.push_webgpu_resource(param, global);
        self.binding = if self.use_remap {
            self.binding.max(slot + 1)
        } else {
            self.binding + 1
        };
        Ok(())
    }

    pub(super) fn lower_entry(&mut self, entry: &EntryDef) -> Result<(), String> {
        let mut parts = WrapperParts::default();
        let mut sequential = 0u32;
        for item in &entry.params {
            let ParamItem::Single(param) = item else {
                return Err(
                    "conditional parameters are not supported by the WebGPU prototype".to_string(),
                );
            };
            match &param.kind {
                ParamKind::Resource | ParamKind::Broadcast => {
                    self.lower_resource(entry, param, sequential, &mut parts)?;
                    sequential += 1;
                }
                ParamKind::SystemValue(sv) => parts.push_system_value(param, *sv),
                ParamKind::Scalar => {
                    let word = format!("_ngpu_wgpu_user._uw{}", self.scalar_count);
                    let init = hlsl_scalar_from_uint_word(&param.ty, &word)?;
                    parts.push_local(param, &init);
                    self.scalar_count += 1;
                    if self.scalar_count > WEBGPU_MAX_SCALAR_PARAMS {
                        return Err(
                            "WebGPU prototype supports at most 8 scalar dispatch parameters"
                                .to_string(),
                        );
                    }
                }
                ParamKind::PassThrough => {
                    parts.signature.push(format!("{} {}", param.ty, param.name));
                    parts.call_args.push(param.name.clone());
                }
            }
        }

        let semantic_suffix = entry
            .return_semantic
            .as_ref()
            .map_or_default(|semantic| format!(" : {semantic}"));
        write_stage_attribute(&mut self.wrappers, entry);
        write_wrapper_function(&mut self.wrappers, entry, &semantic_suffix, &parts);
        Ok(())
    }

    /// Declarations, the packed scalar buffer (when used) and all wrappers, in source order.
    pub(super) fn finish(mut self) -> String {
        if self.scalar_count > 0 {
            write_webgpu_user_params(&mut self.declarations, self.binding);
        }
        self.declarations + &self.wrappers
    }
}
