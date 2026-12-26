use super::extract::specialization_macro_stem;
use super::types::{EntryDef, Param, ParamItem, ParamKind, Stage, find_all_entries};
use std::ops::Range;

/// Name of the preprocessor macro that supplies scalar user slot `slot` of `entry_fn_name`.
///
/// The generated wrapper reads every scalar param through this macro, which defaults to
/// the corresponding push-constant word (`_uw{slot}`). Defining it to a `u32` wire-word
/// literal bakes the value into the compiled program, letting the shader compiler
/// constant-fold and dead-strip the paths that value selects. The macro is scoped to the
/// entry point so that sources with several entries specialize independently.
#[must_use]
pub fn scalar_specialization_macro(entry_fn_name: &str, slot: u32) -> String {
    format!(
        "_NGPU_SPEC_{}_UW{slot}",
        specialization_macro_stem(entry_fn_name)
    )
}

/// User function name of the `[ngpu_compute]` entry when `source` declares exactly one.
///
/// Callers that want to define [`scalar_specialization_macro`] for a compute pipeline need
/// the entry the macro is scoped to; with zero or several compute entries there is no
/// single answer and the caller should not specialize.
#[must_use]
pub fn single_compute_entry_name(source: &str) -> Option<String> {
    let mut compute = find_all_entries(source)
        .into_iter()
        .filter(|e| e.stage == Stage::Compute);
    let first = compute.next()?;
    if compute.next().is_some() {
        return None;
    }
    Some(first.fn_name)
}

pub(super) fn ngpu_callee_name(entry: &EntryDef) -> String {
    match entry.stage {
        Stage::Mesh => "ngpu_mesh".into(),
        Stage::Amplification => "ngpu_amplification".into(),
        _ => format!("_ngpu_user_{}", entry.fn_name),
    }
}

// ---------------------------------------------------------------------------
// Source modification
// ---------------------------------------------------------------------------

/// Modify the original source in place (applied in reverse position order).
pub(super) fn apply_entry_transforms(source: &mut String, entry: &EntryDef) {
    // We must apply changes in reverse order of position to keep ranges valid.
    // Collect all (start, end, replacement) tuples and sort descending.
    let mut replacements: Vec<(usize, usize, &str)> = Vec::new();

    // 1. Remove return semantic from user fn (fragment only; goes to generated wrapper).
    if let Some(ref sr) = entry.return_semantic_range {
        replacements.push((sr.start, sr.end, ""));
    }

    // 2. Rename the function name.
    let new_fn_name = ngpu_callee_name(entry);
    replacements.push((
        entry.fn_name_range.start,
        entry.fn_name_range.end,
        // leak is fine — these strings live for the duration of compilation
        Box::leak(new_fn_name.into_boxed_str()),
    ));

    // Removed spans keep their newlines so that, after the `#line 1` directive, user-source
    // line numbers in Slang diagnostics (and Ngpu's bounds analysis) stay accurate.
    let removal = |start: usize, end: usize, keep: &str| -> &'static str {
        let newlines = source
            .get(start..end)
            .map_or(0, |span| span.matches('\n').count());
        let text = match (keep.is_empty(), newlines) {
            (true, _) => "\n".repeat(newlines),
            (false, 0) => format!("{keep} "),
            (false, n) => format!("{keep}{}", "\n".repeat(n)),
        };
        // leak is fine — these strings live for the duration of compilation
        Box::leak(text.into_boxed_str())
    };

    // 3. Remove [numthreads(...)] / [outputtopology] from the helper.
    //    They live on the generated wrapper, not the user function.
    if let Some(ref nr) = entry.numthreads_attr_range {
        // Include any trailing whitespace/newline.
        let end = skip_whitespace_in_source(source, nr.end);
        replacements.push((nr.start, end, removal(nr.start, end, "")));
    }
    if let Some(ref or) = entry.outputtopology_attr_range {
        let end = skip_whitespace_in_source(source, or.end);
        replacements.push((or.start, end, removal(or.start, end, "")));
    }

    // 4. Remove the [ngpu_*] attribute. Mesh/amplification helpers get
    //    [ForceInline] so DXC sees SV_Position writes in the [shader("mesh")]
    //    entry after inlining `ngpu_mesh(...)`.
    {
        let end = skip_whitespace_in_source(source, entry.ngpu_attr_range.end);
        let keep = if matches!(entry.stage, Stage::Mesh | Stage::Amplification) {
            "[ForceInline]"
        } else {
            ""
        };
        replacements.push((
            entry.ngpu_attr_range.start,
            end,
            removal(entry.ngpu_attr_range.start, end, keep),
        ));
    }

    // Sort by start position descending, apply.
    replacements.sort_by_key(|b| std::cmp::Reverse(b.0));
    for (start, end, replacement) in replacements {
        if start < source.len() && end <= source.len() && start <= end {
            source.replace_range(start..end, replacement);
        }
    }
}

/// Match WebGPU graphics wrappers: user `Scattered<T>` params become `BufRO<T>`.
pub(super) fn rewrite_graphics_scattered_as_bufro(source: &mut String, entries: &[&EntryDef]) {
    for entry in entries {
        for item in &entry.params {
            let ParamItem::Single(param) = item else {
                continue;
            };
            let ty = param.ty.trim();
            let Some(elem) = ty
                .strip_prefix("Scattered<")
                .and_then(|rest| rest.strip_suffix('>'))
            else {
                continue;
            };
            let from = format!("Scattered<{elem}> {}", param.name);
            let to = format!("BufRO<{elem}> {}", param.name);
            if let Some(pos) = source.find(&from) {
                source.replace_range(pos..pos + from.len(), &to);
            }
        }
    }
}

/// Advance `pos` past any whitespace in `source`, stopping before non-whitespace.
pub(super) fn skip_whitespace_in_source(source: &str, pos: usize) -> usize {
    let tail = source.as_bytes().iter().skip(pos);
    pos + tail.take_while(|&&b| is_blank(b)).count()
}

pub(super) const fn is_blank(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

// ---------------------------------------------------------------------------
// Scanning helpers
// ---------------------------------------------------------------------------

/// Find `needle` in `source` starting at `from`. Returns the byte offset of
/// the first character of the match.
pub(super) fn find_substr(source: &str, from: usize, needle: &str) -> Option<usize> {
    source.get(from..)?.find(needle).map(|i| from + i)
}

/// Return true if position `pos` in `source` is inside a `//` line comment.
pub fn is_in_line_comment(source: &str, pos: usize) -> bool {
    // Find the start of the line.
    source
        .get(..pos)
        .and_then(|head| head.rsplit('\n').next())
        .is_some_and(|line| line.contains("//"))
}

/// Skip whitespace and `//` line comments in `source` starting at `pos`.
pub(super) fn skip_whitespace_and_comments(source: &str, mut pos: usize) -> usize {
    loop {
        pos = skip_whitespace_in_source(source, pos);
        let rest = source.as_bytes().get(pos..).unwrap_or_default();
        if rest.starts_with(b"//") {
            pos += rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len());
        } else if let Some(body) = rest.strip_prefix(b"/*") {
            // An unterminated comment stops at the last byte.
            let end = body.windows(2).position(|pair| pair == b"*/");
            pos += 2 + end.map_or_else(|| body.len().saturating_sub(1), |i| i + 2);
        } else {
            return pos;
        }
    }
}

/// Scan an identifier (letters, digits, underscores) at `pos` in `source`.
/// Returns `(identifier, new_pos)`.
pub(super) fn scan_identifier(source: &str, pos: usize) -> Option<(String, usize)> {
    let bytes = source.as_bytes();
    let start = pos;
    let mut end = pos;
    while end < bytes.len() && (bytes.get(end)?.is_ascii_alphanumeric() || *bytes.get(end)? == b'_')
    {
        end += 1;
    }
    if end == start {
        None
    } else {
        Some((source.get(start..end)?.to_string(), end))
    }
}

/// Scan the contents of a `[...]` block.  `pos` must point at `[`.
/// Returns `(inner_content, pos_after_closing_bracket)`.
pub(super) fn scan_bracket_block(source: &str, pos: usize) -> Option<(String, usize)> {
    let close = find_matching_close(source, pos, '[', ']')?;
    let inner = source.get(pos + 1..close)?.to_string();
    Some((inner, close + 1))
}

/// Find the matching closing bracket for the open bracket at `open_pos`.
/// Handles nesting of the same pair; ignores other bracket types.
pub(super) fn find_matching_close(
    source: &str,
    open_pos: usize,
    open: char,
    close: char,
) -> Option<usize> {
    let bytes = source.as_bytes();
    if bytes.get(open_pos) != Some(&(open as u8)) {
        return None;
    }
    let mut depth = 0i32;
    for (byte_idx, ch) in source.get(open_pos..)?.char_indices() {
        let abs = open_pos + byte_idx;
        if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return Some(abs);
            }
        }
    }
    None
}

/// Find the start of the attribute group that contains the `[ngpu_*]` at
/// `attr_start`. An attribute group is a sequence of `[...]` blocks separated
/// only by whitespace/comments with no other code in between.
pub(super) fn find_attr_group_start(source: &str, attr_start: usize) -> usize {
    // Walk backward from attr_start.
    let mut pos = attr_start;
    loop {
        // Skip whitespace backward.
        let prev = skip_backward_whitespace(source, pos);
        if prev == pos {
            break;
        }
        // If the character before is `]`, it's another attribute.
        if source.as_bytes().get(prev.saturating_sub(1)) == Some(&b']') {
            // Find the matching `[`.
            let close = prev - 1;
            if let Some(open) = find_matching_open(source, close, '[', ']') {
                pos = open;
                continue;
            }
        }
        break;
    }
    pos
}

/// Walk backward from `pos` past whitespace. Returns new position.
pub(super) fn skip_backward_whitespace(source: &str, pos: usize) -> usize {
    source.as_bytes().get(..pos).map_or(pos, |head| {
        head.iter()
            .rposition(|&b| !is_blank(b))
            .map_or(0, |i| i + 1)
    })
}

/// Find the matching open bracket for the close bracket at `close_pos`.
pub(super) fn find_matching_open(
    source: &str,
    close_pos: usize,
    open: char,
    close: char,
) -> Option<usize> {
    let bytes = source.as_bytes();
    if bytes.get(close_pos) != Some(&(close as u8)) {
        return None;
    }
    let mut depth = 0i32;
    // Iterate backward.
    let prefix = source.get(..=close_pos)?;
    for (byte_idx, ch) in prefix.char_indices().rev() {
        if ch == close {
            depth += 1;
        } else if ch == open {
            depth -= 1;
            if depth == 0 {
                return Some(byte_idx);
            }
        }
    }
    None
}

/// Find a `[numthreads(...)]` attribute in `source[start..end]`.
pub(super) fn find_numthreads_in_range(
    source: &str,
    start: usize,
    end: usize,
) -> Option<((u32, u32, u32), Range<usize>)> {
    let slice = source.get(start..end)?;
    let needle = "numthreads";
    let rel_pos = slice.find(needle)?;
    // Find the opening `[` before this position.
    let bracket_pos = source
        .get(start..start + rel_pos)?
        .rfind('[')
        .map(|i| start + i)?;
    let (inner, close_pos) = scan_bracket_block(source, bracket_pos)?;
    let nt = parse_numthreads(inner.trim())?;
    Some((nt, bracket_pos..close_pos))
}

pub(super) fn is_mesh_io_type(ty: &str) -> bool {
    let ty = ty.trim();
    ty.starts_with("vertices ")
        || ty.starts_with("indices ")
        || ty.starts_with("primitives ")
        || ty.starts_with("payload ")
}

/// Flatten bindless (`Resource` / `Broadcast`) parameters in declaration order.
///
/// Conditional branches contribute the then-branch names (same slot count as the
/// extract helpers, which take `max(then, else)`).
pub fn flatten_bindless_params(params: &[ParamItem]) -> Vec<Param> {
    let mut out = Vec::new();
    for item in params {
        match item {
            ParamItem::Single(p) => {
                if matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast) {
                    out.push(p.clone());
                }
            }
            ParamItem::Conditional {
                then_params,
                else_params,
                ..
            } => {
                let then: Vec<&Param> = then_params
                    .iter()
                    .filter(|p| matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast))
                    .collect();
                let else_p: Vec<&Param> = else_params
                    .iter()
                    .filter(|p| matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast))
                    .collect();
                let max_slots = then.len().max(else_p.len());
                for i in 0..max_slots {
                    if let Some(p) = then.get(i).copied().or_else(|| else_p.get(i).copied()) {
                        out.push(p.clone());
                    }
                }
            }
        }
    }
    out
}

/// Last pass-through struct on vertex/fragment (IA input or interpolated payload).
pub fn stage_input_payload_type(entry: &EntryDef) -> Option<String> {
    entry.params.iter().rev().find_map(|item| match item {
        ParamItem::Single(p) if p.kind == ParamKind::PassThrough && !is_mesh_io_type(&p.ty) => {
            Some(p.ty.clone())
        }
        _ => None,
    })
}

/// Mesh `out vertices T` payload type.
pub fn mesh_vertices_type(entry: &EntryDef) -> Option<String> {
    for item in &entry.params {
        if let ParamItem::Single(p) = item {
            let ty = p.ty.trim();
            if let Some(inner) = ty.strip_prefix("vertices ") {
                return Some(inner.trim().to_string());
            }
        }
    }
    None
}

/// Mesh/amplification `in payload T` / `out payload T`.
pub fn mesh_payload_type(entry: &EntryDef, output: bool) -> Option<String> {
    for item in &entry.params {
        if let ParamItem::Single(p) = item {
            let ty = p.ty.trim();
            if let Some(inner) = ty.strip_prefix("payload ") {
                let is_out = p.qualifier == "out" || p.qualifier == "inout";
                if output == is_out || (!output && (p.qualifier == "in" || p.qualifier.is_empty()))
                {
                    return Some(inner.trim().to_string());
                }
            }
        }
    }
    None
}

/// Find a `[outputtopology("...")]` attribute in `source[start..end]`.
pub(super) fn find_outputtopology_in_range(
    source: &str,
    start: usize,
    end: usize,
) -> Option<(String, Range<usize>)> {
    let slice = source.get(start..end)?;
    let needle = "outputtopology";
    let rel_pos = slice.find(needle)?;
    let bracket_pos = source
        .get(start..start + rel_pos)?
        .rfind('[')
        .map(|i| start + i)?;
    let (inner, close_pos) = scan_bracket_block(source, bracket_pos)?;
    let topo = parse_outputtopology(inner.trim())?;
    Some((topo, bracket_pos..close_pos))
}

/// Parse `outputtopology("triangle")` from the inner content of `[outputtopology(...)]`.
pub(super) fn parse_outputtopology(s: &str) -> Option<String> {
    let rest = s
        .strip_prefix("outputtopology")?
        .trim_start()
        .strip_prefix('(')?
        .trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest.get(..end)?.to_string())
}

/// Parse `numthreads(X, Y, Z)` from the inner content of `[numthreads(...)]`.
pub(super) fn parse_numthreads(s: &str) -> Option<(u32, u32, u32)> {
    super::super::parse_numthreads(s).map(<(u32, u32, u32)>::from)
}
