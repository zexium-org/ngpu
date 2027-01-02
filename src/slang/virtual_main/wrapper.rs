use super::entry_transform::{is_mesh_io_type, ngpu_callee_name, scalar_specialization_macro};
use super::params::resource_init_expr;
use super::types::{EntryDef, Param, ParamItem, ParamKind, Stage};
use std::collections::HashMap;
use std::fmt::Write as _;

pub(super) fn write_stage_attribute(out: &mut String, entry: &EntryDef) {
    out.push_str(entry.stage.shader_attr());
    out.push('\n');
}

pub(super) fn write_numthreads_attribute(out: &mut String, entry: &EntryDef) {
    if let Some((x, y, z)) = entry.numthreads {
        let _ = writeln!(out, "[numthreads({x}, {y}, {z})]");
    }
}

// ---------------------------------------------------------------------------
// Wrapper builder (accumulates sig / body / call for emit_wrapper)
// ---------------------------------------------------------------------------

/// Mutable index counters shared while emitting a wrapper (`emit_wrapper`).
pub(super) struct WrapperIndices<'a> {
    pub(super) bindless: &'a mut u32,
    pub(super) user: &'a mut u32,
    pub(super) sv: &'a mut u32,
    pub(super) pt: &'a mut u32,
}

/// Accumulates the three parallel output streams needed to build a generated
/// `[shader(...)]` wrapper: the function signature parameter list, the body
/// (init statements), and the argument list for the call to the user function.
///
/// Handles both plain parameters and `#ifdef`/`#else`/`#endif` conditional
/// blocks that may appear inside the parameter list.
pub(super) struct WrapperBuilder {
    pub(super) sig: String,
    pub(super) body: String,
    pub(super) call: String,
    pub(super) sig_sep: bool,
    pub(super) call_sep: bool,
    pub(super) payload_inout: bool,
    /// Local parameter name → pipeline-wide bindless slot. `None` uses sequential slots.
    pub(super) slot_remap: Option<HashMap<String, u32>>,
    /// Entry function name, used to scope the scalar specialization macros.
    pub(super) entry_name: String,
    /// Scalar slots this entry reads, in ascending order.
    pub(super) scalar_slots: Vec<u32>,
}

impl WrapperBuilder {
    pub(super) const fn new() -> Self {
        Self {
            sig: String::new(),
            body: String::new(),
            call: String::new(),
            sig_sep: false,
            call_sep: false,
            payload_inout: false,
            slot_remap: None,
            entry_name: String::new(),
            scalar_slots: Vec::new(),
        }
    }

    pub(super) fn bindless_slot(&self, param_name: &str, sequential: u32) -> u32 {
        self.slot_remap
            .as_ref()
            .and_then(|m| m.get(param_name).copied())
            .unwrap_or(sequential)
    }

    pub(super) fn push_sig(&mut self, s: &str) {
        if self.sig_sep {
            self.sig.push_str(", ");
        }
        self.sig.push_str(s);
        self.sig_sep = true;
    }

    pub(super) fn push_call(&mut self, s: &str) {
        if self.call_sep {
            self.call.push_str(", ");
        }
        self.call.push_str(s);
        self.call_sep = true;
    }

    pub(super) fn push_body_stmt(&mut self, s: &str) {
        if !s.is_empty() {
            self.body.push_str(s);
            self.body.push('\n');
        }
    }

    pub(super) fn process_param(
        &mut self,
        param: &Param,
        bindless_idx: &mut u32,
        user_idx: &mut u32,
        sv_idx: &mut u32,
        pt_idx: &mut u32,
    ) {
        match &param.kind {
            ParamKind::Resource => {
                let k = self.bindless_slot(&param.name, *bindless_idx);
                *bindless_idx += 1;
                let extract = format!("ngpu_frame_table_index(_rs0, {k}u, _rs1, _rs2)");
                let init_expr = resource_init_expr(&param.ty, &extract);
                self.push_body_stmt(&format!("    {} {} = {};", param.ty, param.name, init_expr));
                self.push_call(&param.name);
            }
            ParamKind::SystemValue(sv) => {
                if let Some(helper) = sv.ngpu_intrinsic() {
                    self.push_body_stmt(&format!(
                        "    {} {} = {}({});",
                        param.ty, param.name, param.ty, helper
                    ));
                } else {
                    let gn = format!("_sv{}", *sv_idx);
                    *sv_idx += 1;
                    self.push_sig(&format!("{} {} : {}", sv.primitive(), gn, sv.semantic()));
                    self.push_body_stmt(&format!(
                        "    {} {} = {}({});",
                        param.ty, param.name, param.ty, gn
                    ));
                }
                self.push_call(&param.name);
            }
            ParamKind::Broadcast => {
                let k = self.bindless_slot(&param.name, *bindless_idx);
                *bindless_idx += 1;
                let extract = format!("ngpu_frame_table_index(_rs0, {k}u, _rs1, _rs2)");
                self.push_body_stmt(&format!(
                    "    {} {} = ngpu_broadcast<{}>({});",
                    param.ty, param.name, param.ty, extract
                ));
                self.push_call(&param.name);
            }
            ParamKind::Scalar => {
                let j = *user_idx;
                *user_idx += 1;
                self.scalar_slots.push(j);
                // User params are full u32 words at _uw{j}, read through a macro that
                // defaults to the push-constant word but can be overridden with a
                // literal wire word to bake the value at compile time.
                let word = scalar_specialization_macro(&self.entry_name, j);
                // Use the appropriate HLSL bit-reinterpret intrinsic for the type.
                let init_expr = match param.ty.as_str() {
                    "float" => format!("asfloat({word})"),
                    "int" => format!("asint({word})"),
                    "uint" => word,
                    "bool" => format!("{word} != 0u"),
                    _ => format!("({}){}", param.ty, word),
                };
                self.push_body_stmt(&format!("    {} {} = {};", param.ty, param.name, init_expr));
                self.push_call(&param.name);
            }
            ParamKind::PassThrough => {
                if is_mesh_io_type(&param.ty) {
                    let qual = if param.qualifier.is_empty() {
                        "out"
                    } else {
                        param.qualifier.as_str()
                    };
                    let decl = format!("{}{}", param.name, param.array_suffix);
                    self.push_sig(&format!("{} {} {}", qual, param.ty, decl));
                    self.push_call(&param.name);
                } else {
                    let gn = format!("_pt{}", *pt_idx);
                    *pt_idx += 1;
                    if self.payload_inout {
                        self.push_sig(&format!("inout {} {}", param.ty, gn));
                    } else {
                        self.push_sig(&format!("{} {}", param.ty, gn));
                    }
                    self.push_call(&gn);
                }
            }
        }
    }

    /// Emit a `#ifdef cond … #else … #endif` conditional block.
    ///
    /// Both branches start with the same push/sv/pt indices (they are alternatives).
    /// After the block the shared indices advance to the maximum reached by either branch.
    ///
    /// The generated sig and call blocks include a trailing comma inside each branch
    /// so that the preprocessed result is always a valid comma-separated list, regardless
    /// of which branch the compiler chooses.  The caller's `sig_sep`/`call_sep` flags
    /// are reset to `false` after the block (the trailing comma takes their place).
    pub(super) fn process_conditional(
        &mut self,
        cond: &str,
        then_params: &[Param],
        else_params: &[Param],
        idx: &mut WrapperIndices<'_>,
    ) {
        let start_bindless = *idx.bindless;
        let start_user = *idx.user;
        let start_sv = *idx.sv;
        let start_pt = *idx.pt;

        // Process then-branch with a fresh builder starting at the same indices.
        let mut t_bindless = start_bindless;
        let mut t_user = start_user;
        let mut t_sv = start_sv;
        let mut t_pt = start_pt;
        let mut then_b = Self::new();
        then_b.payload_inout = self.payload_inout;
        then_b.slot_remap = self.slot_remap.clone();
        for p in then_params {
            then_b.process_param(p, &mut t_bindless, &mut t_user, &mut t_sv, &mut t_pt);
        }

        // Process else-branch starting at the same indices.
        let mut e_bindless = start_bindless;
        let mut e_user = start_user;
        let mut e_sv = start_sv;
        let mut e_pt = start_pt;
        let mut else_b = Self::new();
        else_b.payload_inout = self.payload_inout;
        else_b.slot_remap = self.slot_remap.clone();
        for p in else_params {
            else_b.process_param(p, &mut e_bindless, &mut e_user, &mut e_sv, &mut e_pt);
        }

        // Advance shared indices to the maximum reached by either branch.
        *idx.bindless = t_bindless.max(e_bindless);
        *idx.user = t_user.max(e_user);
        *idx.sv = t_sv.max(e_sv);
        *idx.pt = t_pt.max(e_pt);

        // --- Conditional signature block ---
        // Add a leading comma before `#ifdef` if a previous param was emitted.
        if self.sig_sep {
            self.sig.push(',');
        }
        let then_sig_trail = if then_b.sig.is_empty() { "" } else { "," };
        let else_sig_trail = if else_b.sig.is_empty() { "" } else { "," };
        if else_b.sig.is_empty() {
            let _ = write!(
                self.sig,
                "\n#ifdef {}\n    {}{}\n#endif\n",
                cond, then_b.sig, then_sig_trail
            );
        } else {
            let _ = write!(
                self.sig,
                "\n#ifdef {}\n    {}{}\n#else\n    {}{}\n#endif\n",
                cond, then_b.sig, then_sig_trail, else_b.sig, else_sig_trail
            );
        }
        // The trailing comma inside the block replaces the separator for the next param.
        self.sig_sep = false;

        // --- Conditional body block ---
        if !then_b.body.is_empty() || !else_b.body.is_empty() {
            let _ = writeln!(self.body, "#ifdef {cond}");
            self.body.push_str(&then_b.body);
            if !else_b.body.is_empty() {
                self.body.push_str("#else\n");
                self.body.push_str(&else_b.body);
            }
            self.body.push_str("#endif\n");
        }

        // --- Conditional call-args block ---
        if self.call_sep {
            self.call.push(',');
        }
        let then_call_trail = if then_b.call.is_empty() { "" } else { "," };
        let else_call_trail = if else_b.call.is_empty() { "" } else { "," };
        if else_b.call.is_empty() {
            let _ = write!(
                self.call,
                "\n#ifdef {}\n    {}{}\n#endif\n",
                cond, then_b.call, then_call_trail
            );
        } else {
            let _ = write!(
                self.call,
                "\n#ifdef {}\n    {}{}\n#else\n    {}{}\n#endif\n",
                cond, then_b.call, then_call_trail, else_b.call, else_call_trail
            );
        }
        self.call_sep = false;
    }
}

/// Emits the stage, `[numthreads]` and `[outputtopology]` attributes of a wrapper.
pub(super) fn emit_entry_attributes(out: &mut String, entry: &EntryDef) {
    write_stage_attribute(out, entry);
    // Transfer [numthreads] for compute / mesh / amplification.
    write_numthreads_attribute(out, entry);
    if let Some(ref topo) = entry.outputtopology {
        let _ = writeln!(out, "[outputtopology(\"{topo}\")]");
    }
}

/// Push-constant words every wrapper reads: user words `_uw0.._uw7`, the frame-table dispatch base
/// (`_rs0` = `PushLayout.routing[0]`) and the per-context frame-table slots
/// (`_rs1`/`_rs2` = `routing[1]`/`routing[2]`), so push constant offsets are fixed regardless
/// of how many params are used.
pub(super) fn wrapper_word_names() -> Vec<String> {
    (0..crate::backend::shared::MAX_USER_SLOTS)
        .map(|i| format!("_uw{i}"))
        .chain(["_rs0", "_rs1", "_rs2"].map(str::to_owned))
        .collect()
}

/// Adds the fixed push-constant words to the wrapper.
///
/// Slang places ray-tracing entry `uniform` parameters in the SBT shader record, not in
/// push constants. On SPIR-V those stages read the same words from `ngpu_rt_push` instead.
pub(super) fn push_wrapper_words(wb: &mut WrapperBuilder, word_names: &[String], rt_entry: bool) {
    if rt_entry {
        let mut locals = String::from("#ifdef __SPIRV__\n");
        for name in word_names {
            let _ = writeln!(locals, "    uint {name} = ngpu_rt_push.{name};");
        }
        locals.push_str("#endif");
        wb.push_body_stmt(&locals);
    } else {
        for name in word_names {
            wb.push_sig(&format!("uniform uint {name}"));
        }
    }
}

/// Parameter list of the wrapper; ray-tracing entries gate the words behind `__SPIRV__`.
pub(super) fn wrapper_signature(
    wb: &WrapperBuilder,
    word_names: &[String],
    rt_entry: bool,
) -> String {
    if !rt_entry {
        return wb.sig.clone();
    }
    let words = word_names
        .iter()
        .map(|n| format!("uniform uint {n}"))
        .collect::<Vec<_>>()
        .join(", ");
    let sep = if wb.sig.is_empty() { "" } else { "," };
    format!("\n#ifndef __SPIRV__\n{words}{sep}\n#endif\n{}", wb.sig)
}

/// Text emitted ahead of the stage attribute, which has to stay adjacent to the function it decorates.
///
/// Scalar reads go through overridable macros so that a caller-supplied define can
/// bake a known wire word in place of the push-constant read.
pub(super) fn wrapper_prelude(
    entry: &EntryDef,
    wb: &WrapperBuilder,
    word_names: &[String],
    rt_entry: bool,
) -> String {
    let mut prelude = String::new();
    for slot in &wb.scalar_slots {
        let macro_name = scalar_specialization_macro(&entry.fn_name, *slot);
        let _ = writeln!(
            prelude,
            "#ifndef {macro_name}\n#define {macro_name} _uw{slot}\n#endif"
        );
    }
    if rt_entry {
        prelude.push_str(&rt_push_prelude(word_names));
    }
    prelude
}

/// Emit the generated `[shader("...")]` wrapper for one entry point.
pub(super) fn emit_wrapper(entry: &EntryDef, remap: Option<&HashMap<String, u32>>) -> String {
    let mut out = String::new();
    emit_entry_attributes(&mut out, entry);

    let user_fn_name = ngpu_callee_name(entry);

    let mut bindless_idx = 0u32;
    let mut user_idx = 0u32;
    let mut sv_idx = 0u32;
    let mut pt_idx = 0u32;
    let mut wb = WrapperBuilder::new();
    wb.payload_inout = entry.stage.payload_inout();
    wb.slot_remap = remap.cloned();
    wb.entry_name.clone_from(&entry.fn_name);

    let rt_entry = entry.stage == Stage::RayGeneration || entry.stage.payload_inout();
    let word_names = wrapper_word_names();
    push_wrapper_words(&mut wb, &word_names, rt_entry);

    for item in &entry.params {
        match item {
            ParamItem::Single(param) => {
                wb.process_param(
                    param,
                    &mut bindless_idx,
                    &mut user_idx,
                    &mut sv_idx,
                    &mut pt_idx,
                );
            }
            ParamItem::Conditional {
                condition,
                then_params,
                else_params,
            } => {
                let mut idx = WrapperIndices {
                    bindless: &mut bindless_idx,
                    user: &mut user_idx,
                    sv: &mut sv_idx,
                    pt: &mut pt_idx,
                };
                wb.process_conditional(condition, then_params, else_params, &mut idx);
            }
        }
    }

    if matches!(entry.stage, Stage::ClosestHit | Stage::AnyHit) {
        wb.push_sig("BuiltInTriangleIntersectionAttributes _ngpu_hit_attr");
    }

    // --- Function signature ---
    let ret_sem = entry
        .return_semantic
        .as_ref()
        .map_or_else(String::new, |sem| format!(" : {sem}"));
    let sig = wrapper_signature(&wb, &word_names, rt_entry);
    let _ = write!(
        out,
        "{} {}({}){}",
        entry.return_type, entry.fn_name, sig, ret_sem
    );
    out.push_str(" {\n");

    // --- Body init statements ---
    out.push_str(&wb.body);

    // --- Call to user function ---
    let is_void = entry.return_type == "void";
    if is_void {
        let _ = writeln!(out, "    {}({});", user_fn_name, wb.call);
    } else {
        let _ = writeln!(out, "    return {}({});", user_fn_name, wb.call);
    }

    out.push('}');

    out.insert_str(0, &wrapper_prelude(entry, &wb, &word_names, rt_entry));
    out
}

/// Declares the SPIR-V push-constant block that ray-tracing entries read their words from.
///
/// Guarded so several entries of one source share the declaration. Field order matches the
/// leading words of `PushLayout`: user words, then the frame-table routing words.
pub(super) fn rt_push_prelude(word_names: &[String]) -> String {
    let fields: String = word_names
        .iter()
        .map(|n| format!(" uint {n};"))
        .collect::<Vec<_>>()
        .concat();
    format!(
        "#ifdef __SPIRV__\n#ifndef _NGPU_RT_PUSH\n#define _NGPU_RT_PUSH\nstruct NgpuRtPush {{{fields} }};\n[[vk::push_constant]] ConstantBuffer<NgpuRtPush> ngpu_rt_push;\n#endif\n#endif\n"
    )
}
