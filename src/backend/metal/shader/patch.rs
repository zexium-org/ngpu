/// Fix Slang MSL codegen bugs on Metal: (A) `EntryPointParams_0` emitted without
/// `constant*`/`[[buffer(1)]]` (wave intrinsics + cross-module `[ForceInline]`
/// `groupshared` param) — restore both, pointer member access, deref copy;
/// (B) `threadgroup` array copied per-thread — make it a `threadgroup` reference
/// so cross-thread writes reach shared memory.
pub(in crate::backend::metal) fn patch_compute_msl(msl: &str) -> String {
    let s = patch_compute_msl_entry_point_params(msl);
    patch_msl_threadgroup_copies(&s)
}

pub(super) fn patch_compute_msl_entry_point_params(msl: &str) -> String {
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
pub(super) fn patch_msl_threadgroup_copies(msl: &str) -> String {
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
pub(in crate::backend::metal) fn patch_vertex_stage_in_pointer(msl: &str) -> String {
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
pub(in crate::backend::metal) fn patch_mesh_msl_user_semantics(msl: &str) -> String {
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
pub(in crate::backend::metal) fn patch_vertex_msl_entry_point_params(msl: &str) -> String {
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
