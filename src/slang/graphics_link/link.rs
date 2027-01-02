use super::super::virtual_main::{
    EntryDef, Stage, find_all_entries, mesh_payload_type, mesh_vertices_type,
    stage_input_payload_type,
};
use super::parse::{fields_for_type, parse_semantic, parse_value_shape};
use super::payload::{link_payload_fields, validate_vertex_layout};
use super::resources::{merge_named_resources, named_resources_of};
#[cfg(test)]
use super::types::PipelineResourceContract;
use super::types::{
    GraphicsPipelineInterface, InterpolationMode, LinkedMeshPipeline, LinkedRasterPipeline,
    StageInterface, StageIoField,
};
use crate::error::Result;
use crate::types::VertexBufferLayout;
use anyhow::Context;
#[cfg(test)]
use std::collections::HashSet;

// ---------------------------------------------------------------------------
// Public link entry points
// ---------------------------------------------------------------------------

pub(super) fn entry_for_stage(source: &str, stage: Stage) -> Option<EntryDef> {
    find_all_entries(source)
        .into_iter()
        .find(|e| e.stage == stage)
}

pub(super) fn payload_outputs_for(entry: &EntryDef, sources: &[&str]) -> Vec<StageIoField> {
    match entry.stage {
        Stage::Vertex => {
            let ty = entry.return_type.trim();
            fields_for_type(sources, ty)
        }
        Stage::Mesh => mesh_vertices_type(entry).map_or_default(|ty| fields_for_type(sources, &ty)),
        Stage::Amplification => {
            mesh_payload_type(entry, true).map_or_default(|ty| fields_for_type(sources, &ty))
        }
        _ => Vec::new(),
    }
}

pub(super) fn payload_inputs_for(entry: &EntryDef, sources: &[&str]) -> Vec<StageIoField> {
    match entry.stage {
        Stage::Fragment | Stage::Vertex => {
            stage_input_payload_type(entry).map_or_default(|ty| fields_for_type(sources, &ty))
        }
        Stage::Mesh => {
            mesh_payload_type(entry, false).map_or_default(|ty| fields_for_type(sources, &ty))
        }
        _ => Vec::new(),
    }
}

pub(super) fn fragment_outputs_for(entry: &EntryDef) -> Vec<StageIoField> {
    if entry.stage != Stage::Fragment {
        return Vec::new();
    }
    let ty = entry.return_type.trim();
    if ty.is_empty() || ty == "void" {
        return Vec::new();
    }
    let (scalar_type, vector_size) = parse_value_shape(ty);
    let (semantic, semantic_index) = entry
        .return_semantic
        .as_deref()
        .map_or_else(|| ("SV_TARGET".to_string(), 0), parse_semantic);
    vec![StageIoField {
        field_name: "color".into(),
        struct_name: ty.to_string(),
        semantic,
        semantic_index,
        scalar_type,
        vector_size,
        interpolation: InterpolationMode::Perspective,
    }]
}

pub(super) fn link_or_same_type(
    producer_stage: &str,
    consumer_stage: &str,
    producer_ty: Option<&str>,
    consumer_ty: Option<&str>,
    producer_fields: &[StageIoField],
    consumer_fields: &[StageIoField],
) -> Result<Vec<(StageIoField, StageIoField)>> {
    if !producer_fields.is_empty() || !consumer_fields.is_empty() {
        return link_payload_fields(
            producer_stage,
            consumer_stage,
            producer_fields,
            consumer_fields,
        );
    }
    match (producer_ty, consumer_ty) {
        (Some(a), Some(b)) if a == b => Ok(Vec::new()),
        (Some(a), Some(b)) => Err(crate::error::NgpuError::Validation(format!(
            "graphics pipeline payload link failed ({producer_stage} → {consumer_stage}): \
                 producer writes `{a}` but consumer reads `{b}`, and neither type's fields were \
                 visible in the shader source. Define the payload struct once (for example in a \
                 shared module) or give both structs matching semantics / shapes."
        ))),
        (None, Some(b)) => Err(crate::error::NgpuError::Validation(format!(
            "graphics pipeline payload link failed ({producer_stage} → {consumer_stage}): \
             {consumer_stage} expects `{b}` but {producer_stage} has no payload output"
        ))),
        (Some(_) | None, None) => Ok(Vec::new()),
    }
}

/// Link a vertex + fragment pipeline from authored Slang sources.
///
/// # Errors
/// Returns an error if the operation fails.
pub fn link_raster_pipeline(
    vs_source: &str,
    fs_source: &str,
    vertex_layout: Option<&VertexBufferLayout>,
) -> Result<Option<LinkedRasterPipeline>> {
    let vs = entry_for_stage(vs_source, Stage::Vertex);
    let fs = entry_for_stage(fs_source, Stage::Fragment);
    if vs.is_none() && fs.is_none() {
        return Ok(None);
    }
    let vs = vs
        .context("raster pipeline is missing a [ngpu_vertex] entry point")
        .map_err(crate::error::NgpuError::from_backend)?;
    let fs = fs
        .context("raster pipeline is missing a [ngpu_fragment] entry point")
        .map_err(crate::error::NgpuError::from_backend)?;

    let sources = [vs_source, fs_source];
    let vs_out = payload_outputs_for(&vs, &sources);
    let fs_in = payload_inputs_for(&fs, &sources);
    let vs_in = payload_inputs_for(&vs, &sources);
    let fs_out = fragment_outputs_for(&fs);

    let vs_out_ty = Some(vs.return_type.trim());
    let fs_in_ty = stage_input_payload_type(&fs);
    let payload_links = link_or_same_type(
        "vertex",
        "fragment",
        vs_out_ty,
        fs_in_ty.as_deref(),
        &vs_out,
        &fs_in,
    )?;

    if let Some(layout) = vertex_layout {
        validate_vertex_layout(layout, &vs_in)?;
    }

    let stages = [
        (Stage::Fragment, "fragment", named_resources_of(&fs)),
        (Stage::Vertex, "vertex", named_resources_of(&vs)),
    ];
    let (resources, remaps) = merge_named_resources(&stages, Stage::Fragment)?;

    Ok(Some(LinkedRasterPipeline {
        interface: GraphicsPipelineInterface {
            vertex_input: vs_in,
            payload_links,
            fragment_outputs: fs_out,
            resources,
        },
        vs_remap: remaps.get(&Stage::Vertex).cloned().unwrap_or_default(),
        fs_remap: remaps.get(&Stage::Fragment).cloned().unwrap_or_default(),
    }))
}

/// Link a mesh (+ optional amplification) + fragment pipeline from authored sources.
///
/// # Errors
/// Returns an error if the operation fails.
pub fn link_mesh_pipeline(
    mesh_source: &str,
    fs_source: &str,
    amp_source: Option<&str>,
) -> Result<Option<LinkedMeshPipeline>> {
    let mesh = entry_for_stage(mesh_source, Stage::Mesh);
    let fs = entry_for_stage(fs_source, Stage::Fragment);
    if mesh.is_none() && fs.is_none() {
        return Ok(None);
    }
    let mesh = mesh
        .context("mesh pipeline is missing a [ngpu_mesh] entry point")
        .map_err(crate::error::NgpuError::from_backend)?;
    let fs = fs
        .context("mesh pipeline is missing a [ngpu_fragment] entry point")
        .map_err(crate::error::NgpuError::from_backend)?;
    let amp = amp_source.and_then(|src| entry_for_stage(src, Stage::Amplification));

    let mut sources = vec![mesh_source, fs_source];
    if let Some(src) = amp_source {
        sources.push(src);
    }
    let src_refs: Vec<&str> = sources.clone();

    let mesh_out = payload_outputs_for(&mesh, &src_refs);
    let fs_in = payload_inputs_for(&fs, &src_refs);
    let fs_out = fragment_outputs_for(&fs);
    let mesh_out_ty = mesh_vertices_type(&mesh);
    let fs_in_ty = stage_input_payload_type(&fs);
    let payload_links = link_or_same_type(
        "mesh",
        "fragment",
        mesh_out_ty.as_deref(),
        fs_in_ty.as_deref(),
        &mesh_out,
        &fs_in,
    )?;

    if let Some(ref amp_entry) = amp {
        let amp_out = payload_outputs_for(amp_entry, &src_refs);
        let mesh_in = payload_inputs_for(&mesh, &src_refs);
        let amp_ty = mesh_payload_type(amp_entry, true);
        let mesh_ty = mesh_payload_type(&mesh, false);
        link_or_same_type(
            "amplification",
            "mesh",
            amp_ty.as_deref(),
            mesh_ty.as_deref(),
            &amp_out,
            &mesh_in,
        )?;
    }

    let mut stages = vec![
        (Stage::Mesh, "mesh", named_resources_of(&mesh)),
        (Stage::Fragment, "fragment", named_resources_of(&fs)),
    ];
    if let Some(ref amp_entry) = amp {
        stages.push((
            Stage::Amplification,
            "amplification",
            named_resources_of(amp_entry),
        ));
    }
    let (resources, remaps) = merge_named_resources(&stages, Stage::Mesh)?;

    Ok(Some(LinkedMeshPipeline {
        interface: GraphicsPipelineInterface {
            vertex_input: Vec::new(),
            payload_links,
            fragment_outputs: fs_out,
            resources,
        },
        mesh_remap: remaps.get(&Stage::Mesh).cloned().unwrap_or_default(),
        fs_remap: remaps.get(&Stage::Fragment).cloned().unwrap_or_default(),
        amp_remap: remaps
            .get(&Stage::Amplification)
            .cloned()
            .unwrap_or_default(),
    }))
}

/// Refine a source-parsed payload link with compiled Slang reflection.
///
/// # Errors
/// Returns an error if the operation fails.
pub fn refine_payload_link(
    producer_stage: &str,
    consumer_stage: &str,
    producer: &StageInterface,
    consumer: &StageInterface,
) -> Result<Vec<(StageIoField, StageIoField)>> {
    let prod = if producer.payload_outputs.is_empty() {
        &producer.fragment_outputs
    } else {
        &producer.payload_outputs
    };
    let cons = if consumer.payload_inputs.is_empty() {
        &consumer.vertex_inputs
    } else {
        &consumer.payload_inputs
    };
    if prod.is_empty() && cons.is_empty() {
        return Ok(Vec::new());
    }
    link_payload_fields(producer_stage, consumer_stage, prod, cons)
}

/// Names in the merged contract that a pass-level named binding set is missing.
#[cfg(test)]
#[must_use]
pub fn missing_required_bindings<S: std::hash::BuildHasher>(
    contract: &PipelineResourceContract,
    provided: &HashSet<&str, S>,
) -> Vec<String> {
    contract
        .resources
        .iter()
        .filter(|r| !provided.contains(r.name.as_str()))
        .map(|r| r.name.clone())
        .collect()
}
