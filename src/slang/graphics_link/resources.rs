use super::super::virtual_main::{EntryDef, Param, ParamKind, Stage, flatten_bindless_params};
use super::types::{PipelineResource, PipelineResourceContract, SlotRemap};
use crate::backend::shared::MAX_DISPATCH_RESOURCES;
use crate::checked::sat_u32;
use crate::error::Result;
use crate::types::{ResourceAccess, ResourceCategory};
use anyhow::Context;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Source-level payload / resource extraction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(super) struct NamedResource {
    name: String,
    ty: String,
    category: ResourceCategory,
    access: ResourceAccess,
    element_type: Option<String>,
}

pub(super) fn category_and_access(
    param: &Param,
) -> Option<(ResourceCategory, ResourceAccess, Option<String>)> {
    match &param.kind {
        ParamKind::Resource => {
            let ty = param.ty.trim();
            if ty.starts_with("Scattered<") {
                Some((
                    ResourceCategory::Scattered,
                    ResourceAccess::ReadWrite,
                    inner_type(ty, "Scattered<"),
                ))
            } else if ty.starts_with("BufRO<") {
                Some((
                    ResourceCategory::Scattered,
                    ResourceAccess::Read,
                    inner_type(ty, "BufRO<"),
                ))
            } else if ty == "ByteAddress" {
                Some((ResourceCategory::Scattered, ResourceAccess::ReadWrite, None))
            } else if ty.starts_with("Interpolated<") {
                Some((
                    ResourceCategory::Texture,
                    ResourceAccess::Read,
                    inner_type(ty, "Interpolated<"),
                ))
            } else if ty.starts_with("DirectSpatial<") {
                Some((
                    ResourceCategory::StorageImage,
                    ResourceAccess::ReadWrite,
                    inner_type(ty, "DirectSpatial<"),
                ))
            } else if ty == "Filter" {
                Some((ResourceCategory::Sampler, ResourceAccess::Read, None))
            } else if ty == "Accel" {
                Some((ResourceCategory::Accel, ResourceAccess::Read, None))
            } else {
                None
            }
        }
        ParamKind::Broadcast => Some((
            ResourceCategory::Broadcast,
            ResourceAccess::Read,
            Some(param.ty.clone()),
        )),
        _ => None,
    }
}

pub(super) fn inner_type(ty: &str, prefix: &str) -> Option<String> {
    if ty.starts_with(prefix) && ty.ends_with('>') {
        Some(ty.get(prefix.len()..ty.len() - 1)?.to_string())
    } else {
        None
    }
}

pub(super) fn named_resources_of(entry: &EntryDef) -> Vec<NamedResource> {
    flatten_bindless_params(&entry.params)
        .into_iter()
        .filter_map(|p| {
            let (category, access, element_type) = category_and_access(&p)?;
            Some(NamedResource {
                name: p.name,
                ty: p.ty,
                category,
                access,
                element_type,
            })
        })
        .collect()
}

pub(super) fn types_compatible(a: &str, b: &str) -> bool {
    a.trim() == b.trim()
}

pub(super) fn merge_named_resources(
    stages: &[(Stage, &str, Vec<NamedResource>)],
    primary: Stage,
) -> Result<(PipelineResourceContract, HashMap<Stage, SlotRemap>)> {
    let mut by_name: HashMap<String, PipelineResource> = HashMap::new();
    let mut order: Vec<String> = Vec::new();

    let mut ordered_stages: Vec<&(Stage, &str, Vec<NamedResource>)> = stages.iter().collect();
    ordered_stages.sort_by_key(|(stage, _, _)| {
        if *stage == primary {
            0
        } else {
            stage_order(*stage)
        }
    });

    for (stage, label, resources) in &ordered_stages {
        for res in resources {
            if let Some(existing) = by_name.get_mut(&res.name) {
                if existing.category != res.category
                    || !types_compatible(&existing.ty, &res.ty)
                    || existing.access != res.access
                {
                    return Err(crate::error::NgpuError::Validation(format!(
                        "graphics pipeline resource `{}` is declared incompatibly by {} (`{}` {:?}/{:?}) \
                         and {} (`{}` {:?}/{:?}). Shared names must use the same type, category, and access.",
                        res.name,
                        existing.declaring_stages.join("/"),
                        existing.ty,
                        existing.category,
                        existing.access,
                        label,
                        res.ty,
                        res.category,
                        res.access
                    )));
                }
                if !existing.declaring_stages.iter().any(|s| s == label) {
                    existing.declaring_stages.push((*label).to_string());
                }
            } else {
                order.push(res.name.clone());
                by_name.insert(
                    res.name.clone(),
                    PipelineResource {
                        name: res.name.clone(),
                        ty: res.ty.clone(),
                        category: res.category,
                        access: res.access,
                        element_type: res.element_type.clone(),
                        declaring_stages: vec![(*label).to_string()],
                    },
                );
            }
        }
        let _ = stage;
    }

    if order.len() > MAX_DISPATCH_RESOURCES {
        let contributors: Vec<String> = ordered_stages
            .iter()
            .map(|(_, label, res)| format!("{label} ({})", res.len()))
            .collect();
        return Err(crate::error::NgpuError::Validation(format!(
            "graphics pipeline bindless contract has {} unique resources (limit is {MAX_DISPATCH_RESOURCES}). \
             Contributing stages: {}. Split unused resources out of virtual-main, or share names across stages.",
            order.len(),
            contributors.join(", ")
        )));
    }

    let resources: Vec<PipelineResource> = order
        .iter()
        .map(|n| by_name.remove(n).context("resource recorded in order"))
        .collect::<anyhow::Result<_>>()
        .map_err(crate::error::NgpuError::from_backend)?;

    let mut remaps: HashMap<Stage, SlotRemap> = HashMap::new();
    for (stage, _, stage_res) in stages {
        let mut map = SlotRemap::new();
        for res in stage_res {
            let slot = sat_u32(
                resources
                    .iter()
                    .position(|r| r.name == res.name)
                    .context("merged resource present")
                    .map_err(crate::error::NgpuError::from_backend)?,
            );
            map.insert(res.name.clone(), slot);
        }
        remaps.insert(*stage, map);
    }

    Ok((PipelineResourceContract { resources }, remaps))
}

pub(super) const fn stage_order(stage: Stage) -> u8 {
    match stage {
        Stage::Fragment => 1,
        Stage::Vertex | Stage::Mesh => 2,
        Stage::Amplification => 3,
        _ => 9,
    }
}
