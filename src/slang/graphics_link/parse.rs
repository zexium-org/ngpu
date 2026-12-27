use super::super::virtual_main::is_in_line_comment;
use super::types::{InterpolationMode, StageIoField};

// ---------------------------------------------------------------------------
// Struct-field parsing (source-level, for tests and same-file payloads)
// ---------------------------------------------------------------------------

#[must_use]
pub fn parse_struct_fields(source: &str, struct_name: &str) -> Option<Vec<StageIoField>> {
    let needle = format!("struct {struct_name}");
    let mut search = 0;
    let brace = loop {
        let pos = source.get(search..)?.find(&needle)? + search;
        if is_in_line_comment(source, pos) {
            search = pos + needle.len();
            continue;
        }
        let after = pos + needle.len();
        let rest = source.get(after..)?.trim_start();
        let rel = rest.find('{')?;
        break after + (source.get(after..)?.len() - rest.len()) + rel;
    };
    let close = find_matching_brace(source, brace)?;
    let body = source.get(brace + 1..close)?;
    Some(parse_field_list(body, struct_name))
}

pub(super) fn find_matching_brace(source: &str, open: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (i, c) in source.get(open..)?.char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open + i);
                }
            }
            _ => {}
        }
    }
    None
}

pub(super) fn parse_field_list(body: &str, struct_name: &str) -> Vec<StageIoField> {
    let mut fields = Vec::new();
    for raw_line in body.split(';') {
        let line = strip_comments(raw_line).trim().to_string();
        if line.is_empty() {
            continue;
        }
        if let Some(field) = parse_one_field(&line, struct_name) {
            fields.push(field);
        }
    }
    fields
}

pub(super) fn strip_comments(s: &str) -> String {
    let mut out = String::new();
    for line in s.lines() {
        out.push_str(line.split_once("//").map_or(line, |(code, _)| code));
        out.push(' ');
    }
    out
}

pub(super) fn parse_one_field(line: &str, struct_name: &str) -> Option<StageIoField> {
    let mut rest = line.trim();
    let mut interpolation = InterpolationMode::Perspective;
    loop {
        if let Some(next) = rest.strip_prefix("nointerpolation") {
            interpolation = InterpolationMode::NoInterpolation;
            rest = next.trim_start();
        } else if let Some(next) = rest.strip_prefix("noperspective") {
            interpolation = InterpolationMode::NoPerspective;
            rest = next.trim_start();
        } else if let Some(next) = rest.strip_prefix("linear") {
            interpolation = InterpolationMode::Linear;
            rest = next.trim_start();
        } else {
            break;
        }
    }
    let (ty, after_ty) = split_ident(rest)?;
    let after_ty = after_ty.trim_start();
    let (name, after_name) = split_ident(after_ty)?;
    let after_name = after_name.trim_start();
    let (semantic, semantic_index) = after_name.strip_prefix(':').map_or_else(
        || (name.to_ascii_uppercase(), 0),
        |sem| parse_semantic(sem.trim()),
    );
    let (scalar_type, vector_size) = parse_value_shape(ty);
    Some(StageIoField {
        field_name: name.to_string(),
        struct_name: struct_name.to_string(),
        semantic,
        semantic_index,
        scalar_type,
        vector_size,
        interpolation,
    })
}

pub(super) fn split_ident(s: &str) -> Option<(&str, &str)> {
    let s = s.trim_start();
    if s.is_empty() {
        return None;
    }
    let mut chars = s.char_indices();
    let (start, c0) = chars.next()?;
    if !c0.is_ascii_alphabetic() && c0 != '_' {
        return None;
    }
    let mut end = start + c0.len_utf8();
    for (i, c) in chars {
        if c.is_ascii_alphanumeric() || c == '_' {
            end = i + c.len_utf8();
        } else {
            break;
        }
    }
    Some((s.get(..end)?, s.get(end..)?))
}

#[must_use]
pub fn parse_semantic(raw: &str) -> (String, u32) {
    let token = raw.split_whitespace().next().unwrap_or(raw);
    let token = token.trim_end_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
    let name = token.trim_end_matches(|c: char| c.is_ascii_digit());
    if name.is_empty() || name.len() == token.len() {
        return (token.to_ascii_uppercase(), 0);
    }
    let index = token
        .get(name.len()..)
        .and_then(|digits| digits.parse().ok());
    (name.to_ascii_uppercase(), index.unwrap_or(0))
}

pub fn parse_value_shape(ty: &str) -> (String, u32) {
    let ty = ty.trim();
    let prefixes = ["float", "uint", "int", "bool", "half", "double"];
    for prefix in prefixes {
        if ty == prefix {
            return (prefix.to_string(), 1);
        }
        if let Some(&[digit @ b'1'..=b'4']) = ty.strip_prefix(prefix).map(str::as_bytes) {
            return (prefix.to_string(), u32::from(digit - b'0'));
        }
    }
    (ty.to_string(), 1)
}

pub(super) fn is_ia_system_value(field: &StageIoField) -> bool {
    matches!(
        field.semantic.as_str(),
        "SV_VERTEXID" | "SV_INSTANCEID" | "SV_ISFRONTFACE" | "SV_PRIMITIVEID"
    )
}

pub(super) fn fields_for_type(sources: &[&str], type_name: &str) -> Vec<StageIoField> {
    if type_name.is_empty() || type_name == "void" {
        return Vec::new();
    }
    for src in sources {
        if let Some(fields) = parse_struct_fields(src, type_name) {
            return fields;
        }
    }
    Vec::new()
}
