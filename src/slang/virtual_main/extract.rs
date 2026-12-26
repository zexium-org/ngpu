use super::types::{Param, ParamItem, ParamKind, Stage, find_all_entries};
use crate::types::ResourceCategory;

pub(super) fn specialization_macro_stem(entry: &str) -> String {
    entry
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() {
                ch.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Extract the inner element type name for each bindless slot from the
/// `[ngpu_*]` entry points in `source`.
///
/// For `Scattered<T>` / `BufRO<T>` → `Some("T")`, for `ByteAddress` →
/// `None`, for broadcasts → `Some(struct_name)`, for textures/samplers/SVs
/// → `None`.  Fragment entries take precedence, matching [`extract_push_constant_categories`].
#[must_use]
pub fn extract_binding_element_type_names(source: &str) -> Vec<Option<String>> {
    fn extract_from_params(params: &[ParamItem]) -> Vec<Option<String>> {
        let mut names: Vec<Option<String>> = Vec::new();
        for item in params {
            match item {
                ParamItem::Single(p) => {
                    if matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast) {
                        names.push(type_name_for_param(p));
                    }
                }
                ParamItem::Conditional {
                    then_params,
                    else_params,
                    ..
                } => {
                    let then_count = then_params
                        .iter()
                        .filter(|p| matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast))
                        .count();
                    let else_count = else_params
                        .iter()
                        .filter(|p| matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast))
                        .count();
                    let max_slots = then_count.max(else_count);
                    for i in 0..max_slots {
                        let then_name = then_params
                            .iter()
                            .filter(|p| {
                                matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast)
                            })
                            .nth(i)
                            .and_then(type_name_for_param);
                        let else_name = else_params
                            .iter()
                            .filter(|p| {
                                matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast)
                            })
                            .nth(i)
                            .and_then(type_name_for_param);
                        if then_name == else_name {
                            names.push(then_name);
                        } else {
                            names.push(None);
                        }
                    }
                }
            }
        }
        names
    }
    fn type_name_for_param(param: &Param) -> Option<String> {
        match &param.kind {
            ParamKind::Resource => {
                fn inner(ty: &str, prefix: &str) -> Option<String> {
                    if ty.starts_with(prefix) && ty.ends_with('>') {
                        Some(ty.get(prefix.len()..ty.len() - 1)?.to_string())
                    } else {
                        None
                    }
                }
                let ty = param.ty.trim();
                inner(ty, "Scattered<")
                    .or_else(|| inner(ty, "BufRO<"))
                    .or_else(|| inner(ty, "Interpolated<"))
                    .or_else(|| inner(ty, "DirectSpatial<"))
            }
            ParamKind::Broadcast => Some(param.ty.clone()),
            _ => None,
        }
    }

    let entries = find_all_entries(source);
    if entries.is_empty() {
        return Vec::new();
    }

    let mut fragment_names: Option<Vec<Option<String>>> = None;
    let mut fallback_names: Option<Vec<Option<String>>> = None;

    for entry in &entries {
        let names = extract_from_params(&entry.params);
        if !names.is_empty() {
            if entry.stage == Stage::Fragment {
                fragment_names = Some(names);
            } else if fallback_names.is_none() || entry.stage.bindless_like_compute() {
                fallback_names = Some(names);
            }
        }
    }

    fragment_names.or(fallback_names).unwrap_or_default()
}

/// Extract per-bindless-slot [`ResourceCategory`] expectations from the
/// `[ngpu_*]` entry points in `source`.
///
/// Returns a vector indexed by bindless slot. Each element is `Some(category)`
/// when the slot's type is unambiguous, or `None` when the source has no
/// `[ngpu_*]` annotations.  Multiple entry points (vertex + fragment) are
/// merged: fragment takes precedence for shared slots.
#[must_use]
pub fn extract_push_constant_categories(
    source: &str,
) -> Vec<Option<crate::types::ResourceCategory>> {
    extract_push_constant_expectations(source, category_for_param)
}

/// Extract per-bindless-slot [`ResourceAccess`](crate::types::ResourceAccess)
/// expectations from the `[ngpu_*]` entry points in `source`.
///
/// `Scattered<T>` expects a UAV (`Write`/`ReadWrite` id), `BufRO<T>` an
/// SRV (`Read` id); binding the other descriptor kind reads zeros on
/// DX12/WARP, so `set_bindings` validates this unconditionally.
/// Merging rules match [`extract_push_constant_categories`].
#[must_use]
pub fn extract_push_constant_accesses(source: &str) -> Vec<Option<crate::types::ResourceAccess>> {
    extract_push_constant_expectations(source, access_for_param)
}

pub(super) fn category_for_param(param: &Param) -> Option<ResourceCategory> {
    match &param.kind {
        ParamKind::Resource => {
            let ty = param.ty.trim();
            if ty.starts_with("Scattered<") || ty.starts_with("BufRO<") || ty == "ByteAddress" {
                Some(ResourceCategory::Scattered)
            } else if ty.starts_with("Interpolated<") {
                Some(ResourceCategory::Texture)
            } else if ty.starts_with("DirectSpatial<") {
                Some(ResourceCategory::StorageImage)
            } else if ty == "Filter" {
                Some(ResourceCategory::Sampler)
            } else if ty == "Accel" {
                Some(ResourceCategory::Accel)
            } else {
                None
            }
        }
        ParamKind::Broadcast => Some(ResourceCategory::Broadcast),
        _ => None,
    }
}

pub(super) fn access_for_param(param: &Param) -> Option<crate::types::ResourceAccess> {
    use crate::types::ResourceAccess;
    match &param.kind {
        ParamKind::Resource => {
            let ty = param.ty.trim();
            if ty.starts_with("Scattered<")
                || ty == "ByteAddress"
                || ty.starts_with("DirectSpatial<")
            {
                Some(ResourceAccess::ReadWrite)
            } else if ty.starts_with("BufRO<")
                || ty.starts_with("Interpolated<")
                || ty == "Filter"
                || ty == "Accel"
            {
                Some(ResourceAccess::Read)
            } else {
                None
            }
        }
        ParamKind::Broadcast => Some(ResourceAccess::Read),
        _ => None,
    }
}

pub(super) fn extract_push_constant_expectations<T: Copy + PartialEq>(
    source: &str,
    map: fn(&Param) -> Option<T>,
) -> Vec<Option<T>> {
    fn extract_from_params<T: Copy + PartialEq>(
        params: &[ParamItem],
        map: fn(&Param) -> Option<T>,
    ) -> Vec<Option<T>> {
        let mut cats: Vec<Option<T>> = Vec::new();
        for item in params {
            match item {
                ParamItem::Single(p) => {
                    if matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast) {
                        cats.push(map(p));
                    }
                }
                ParamItem::Conditional {
                    then_params,
                    else_params,
                    ..
                } => {
                    let then_count = then_params
                        .iter()
                        .filter(|p| matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast))
                        .count();
                    let else_count = else_params
                        .iter()
                        .filter(|p| matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast))
                        .count();
                    let max_slots = then_count.max(else_count);
                    for i in 0..max_slots {
                        let then_cat = then_params
                            .iter()
                            .filter(|p| {
                                matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast)
                            })
                            .nth(i)
                            .and_then(map);
                        let else_cat = else_params
                            .iter()
                            .filter(|p| {
                                matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast)
                            })
                            .nth(i)
                            .and_then(map);
                        if then_cat == else_cat {
                            cats.push(then_cat);
                        } else {
                            cats.push(None);
                        }
                    }
                }
            }
        }
        cats
    }

    let entries = find_all_entries(source);
    if entries.is_empty() {
        return Vec::new();
    }

    // Fragment shader expectations take precedence (resource binding typically lives there).
    let mut fragment_cats: Option<Vec<Option<T>>> = None;
    let mut fallback_cats: Option<Vec<Option<T>>> = None;

    for entry in &entries {
        let cats = extract_from_params(&entry.params, map);
        if !cats.is_empty() {
            if entry.stage == Stage::Fragment {
                fragment_cats = Some(cats);
            } else if fallback_cats.is_none() || entry.stage.bindless_like_compute() {
                fallback_cats = Some(cats);
            }
        }
    }

    fragment_cats.or(fallback_cats).unwrap_or_default()
}

/// Extract per-slot DX12 bindless view expectations (`UAV` vs `SRV`) from `[ngpu_*]` entry points.
///
/// Merging rules match [`extract_push_constant_categories`].
#[cfg(all(feature = "dx12", target_os = "windows"))]
pub fn extract_push_constant_slot_kinds(
    source: &str,
) -> Vec<Option<crate::types::BindlessSlotKind>> {
    use crate::types::BindlessSlotKind;

    fn slot_kind_for_param(param: &Param) -> Option<BindlessSlotKind> {
        match &param.kind {
            ParamKind::Resource => {
                let ty = param.ty.trim();
                if ty.starts_with("Scattered<") || ty == "ByteAddress" {
                    Some(BindlessSlotKind::StorageUav)
                } else if ty.starts_with("BufRO<") || ty == "Accel" {
                    Some(BindlessSlotKind::ReadOnlySrv)
                } else {
                    None
                }
            }
            ParamKind::Broadcast => Some(BindlessSlotKind::UniformCbv),
            _ => None,
        }
    }

    fn extract_from_params(params: &[ParamItem]) -> Vec<Option<BindlessSlotKind>> {
        let mut kinds: Vec<Option<BindlessSlotKind>> = Vec::new();
        for item in params {
            match item {
                ParamItem::Single(p) => {
                    if matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast) {
                        kinds.push(slot_kind_for_param(p));
                    }
                }
                ParamItem::Conditional {
                    then_params,
                    else_params,
                    ..
                } => {
                    let then_count = then_params
                        .iter()
                        .filter(|p| matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast))
                        .count();
                    let else_count = else_params
                        .iter()
                        .filter(|p| matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast))
                        .count();
                    let max_slots = then_count.max(else_count);
                    for i in 0..max_slots {
                        let then_kind = then_params
                            .iter()
                            .filter(|p| {
                                matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast)
                            })
                            .nth(i)
                            .and_then(slot_kind_for_param);
                        let else_kind = else_params
                            .iter()
                            .filter(|p| {
                                matches!(p.kind, ParamKind::Resource | ParamKind::Broadcast)
                            })
                            .nth(i)
                            .and_then(slot_kind_for_param);
                        if then_kind == else_kind {
                            kinds.push(then_kind);
                        } else {
                            kinds.push(None);
                        }
                    }
                }
            }
        }
        kinds
    }

    let entries = find_all_entries(source);
    if entries.is_empty() {
        return Vec::new();
    }

    let mut fragment_kinds: Option<Vec<Option<BindlessSlotKind>>> = None;
    let mut fallback_kinds: Option<Vec<Option<BindlessSlotKind>>> = None;

    for entry in &entries {
        let kinds = extract_from_params(&entry.params);
        if !kinds.is_empty() {
            if entry.stage == Stage::Fragment {
                fragment_kinds = Some(kinds);
            } else if fallback_kinds.is_none() || entry.stage.bindless_like_compute() {
                fallback_kinds = Some(kinds);
            }
        }
    }

    fragment_kinds.or(fallback_kinds).unwrap_or_default()
}
