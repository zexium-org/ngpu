use super::native::{StageRemaps, transform_virtual_main, transform_virtual_main_with_remaps};
use crate::checked::CheckedSpan;
use std::borrow::Cow;

/// Clone free helpers that take `DirectSpatial<float4>` so packed
/// `DirectSpatial<float4, uint8_t4>` call sites type-check without author changes.
///
/// Skips Ngpu-generated `_ngpu_*` symbols. Each matching function body is duplicated
/// with `DirectSpatial<float4>` → `DirectSpatial<float4, uint8_t4>` in the signature and body
/// parameter types (body uses the same identifiers; only the signature types change).
pub(super) fn inject_direct_spatial_float4_packed_overloads(
    source: &mut String,
    packed: &str,
) -> Result<(), String> {
    const IDENTITY: &str = "DirectSpatial<float4>";
    let packed_ty = packed;

    // Collect unique function spans that need an overload.
    let mut fn_spans: Vec<(usize, usize)> = Vec::new();
    let mut search_from = 0usize;
    while let Some(rel) = source
        .span(search_from..)
        .map_err(|e| e.to_string())?
        .find(IDENTITY)
    {
        let at = search_from + rel;
        // Skip already-packed forms (`DirectSpatial<float4, …>`).
        let after = at + IDENTITY.len();
        if source.as_bytes().get(after) == Some(&b',') {
            search_from = after;
            continue;
        }
        let Some((fn_start, fn_end)) = find_enclosing_function_span(source, at) else {
            search_from = after;
            continue;
        };
        let header = source.span(fn_start..at).map_err(|e| e.to_string())?;
        // Skip Ngpu-generated entry wrappers / renamed user mains.
        if header.contains("_ngpu_") {
            search_from = after;
            continue;
        }
        // Only parameter-list occurrences (roughly: still inside `(`…`)` before `{`).
        if !fn_param_list_contains_offset(source, fn_start, at) {
            search_from = after;
            continue;
        }
        if !fn_spans.iter().any(|&(s, e)| s == fn_start && e == fn_end) {
            fn_spans.push((fn_start, fn_end));
        }
        search_from = after;
    }

    if fn_spans.is_empty() {
        return Ok(());
    }

    // Insert overloads after each original, back-to-front so earlier offsets stay valid.
    fn_spans.sort_by_key(|(s, _)| *s);
    for &(fn_start, fn_end) in fn_spans.iter().rev() {
        let original = source
            .span(fn_start..fn_end)
            .map_err(|e| e.to_string())?
            .to_string();
        if original.contains(packed_ty) {
            continue;
        }
        let overload = original.replace(IDENTITY, packed_ty);
        if overload == original {
            continue;
        }
        let insertion = format!("\n\n// [ngpu] {packed_ty} overload\n{overload}");
        source.insert_str(fn_end, &insertion);
    }
    Ok(())
}

/// Best-effort: walk left from `pos` to a line that looks like a function declarator,
/// then scan braces to the matching close.
fn find_enclosing_function_span(source: &str, pos: usize) -> Option<(usize, usize)> {
    let bytes = source.as_bytes();
    // Walk left to the start of the statement / previous closing brace.
    let mut i = pos;
    while i > 0 {
        // Prefer starting at a newline followed by a type-ish token (not indented comment only).
        if *bytes.get(i - 1)? == b'\n' {
            let line_start = i;
            let line_end = source
                .get(line_start..)?
                .find('\n')
                .map_or(source.len(), |n| line_start + n);
            let line = source.get(line_start..line_end)?.trim_start();
            if line.starts_with("//") || line.starts_with('#') || line.is_empty() {
                i -= 1;
                continue;
            }
            // Function defs typically contain `(` before `{` on this or following lines.
            if let Some(brace_rel) = source.get(line_start..)?.find('{') {
                let brace = line_start + brace_rel;
                if brace > pos {
                    // `{` is after our DirectSpatial — good candidate if `(` is between line_start and brace
                    // and DirectSpatial is between `(` and `)`.
                    if let Some(paren_rel) = source.get(line_start..brace)?.find('(') {
                        let paren = line_start + paren_rel;
                        if paren < pos && pos < brace {
                            let end = match_brace(source, brace)?;
                            return Some((line_start, end));
                        }
                    }
                }
            }
        }
        i -= 1;
        // Bound search: don't walk endlessly through a huge file for one hit.
        if pos - i > 4000 {
            break;
        }
    }
    None
}

pub(super) fn match_brace(source: &str, open_brace: usize) -> Option<usize> {
    let bytes = source.as_bytes();
    if bytes.get(open_brace) != Some(&b'{') {
        return None;
    }
    let mut depth = 0i32;
    let mut i = open_brace;
    while i < bytes.len() {
        match *bytes.get(i)? {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn fn_param_list_contains_offset(source: &str, fn_start: usize, offset: usize) -> bool {
    let bytes = source.as_bytes();
    let Some(paren_rel) = source.get(fn_start..).and_then(|tail| tail.find('(')) else {
        return false;
    };
    let paren = fn_start + paren_rel;
    if offset < paren {
        return false;
    }
    let mut depth = 0i32;
    for (i, &byte) in bytes.iter().enumerate().take(offset + 1).skip(paren) {
        match byte {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return i >= offset;
                }
            }
            b'{' if depth == 1 => return false,
            _ => {}
        }
    }
    depth > 0
}

/// Slang translation-unit source after the optional virtual-main rewrite.
///
/// This matches the compiler gate: [`transform_virtual_main`] runs only when `source`
/// contains `[ngpu_compute]`, `[ngpu_vertex]`, `[ngpu_fragment]`, RT `[ngpu_ray*]`,
/// or mesh `[ngpu_mesh]` / `[ngpu_amplification]` as substrings (the same
/// [`str::contains`] checks previously used before calling Slang).
///
/// Callers that feed Slang directly (disk cache keys, `add_translation_unit_source_string`) should
/// use this so the hashed text matches the compiled text.
#[must_use]
pub fn effective_slang_source_for_compile(source: &str) -> Cow<'_, str> {
    let has_compute = source.contains("[ngpu_compute]");
    #[cfg(feature = "graphics")]
    let has_graphics_stage = source.contains("[ngpu_vertex]") || source.contains("[ngpu_fragment]");
    #[cfg(not(feature = "graphics"))]
    let has_graphics_stage = false;
    let has_rt = source.contains("[ngpu_raygen]")
        || source.contains("[ngpu_miss]")
        || source.contains("[ngpu_closesthit]")
        || source.contains("[ngpu_anyhit]")
        || source.contains("[ngpu_intersection]");
    let has_mesh = source.contains("[ngpu_mesh]") || source.contains("[ngpu_amplification]");
    if has_compute || has_graphics_stage || has_rt || has_mesh {
        Cow::Owned(transform_virtual_main(source))
    } else {
        Cow::Borrowed(source)
    }
}

/// Like [`effective_slang_source_for_compile`], applying per-stage slot remaps.
#[must_use]
pub fn effective_slang_source_for_compile_with_remaps<'a>(
    source: &'a str,
    remaps: Option<&StageRemaps>,
) -> Cow<'a, str> {
    if remaps.is_none() {
        return effective_slang_source_for_compile(source);
    }
    let has_ngpu = source.contains("[ngpu_");
    if has_ngpu {
        Cow::Owned(transform_virtual_main_with_remaps(source, remaps))
    } else {
        Cow::Borrowed(source)
    }
}
