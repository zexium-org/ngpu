use super::parse::is_ia_system_value;
use super::types::StageIoField;
use crate::error::Result;
use crate::types::{VertexBufferLayout, VertexFormat};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Structural payload linking
// ---------------------------------------------------------------------------

/// # Errors
/// Returns an error if the operation fails.
pub fn link_payload_fields(
    producer_stage: &str,
    consumer_stage: &str,
    producer: &[StageIoField],
    consumer: &[StageIoField],
) -> Result<Vec<(StageIoField, StageIoField)>> {
    if producer.is_empty() && consumer.is_empty() {
        return Ok(Vec::new());
    }
    let mut by_sem: HashMap<(String, u32), &StageIoField> = HashMap::new();
    for field in producer {
        by_sem.entry(field.match_key()).or_insert(field);
    }
    let mut links = Vec::new();
    let mut errors = Vec::new();
    for cons in consumer {
        match by_sem.get(&cons.match_key()) {
            None => errors.push(format!(
                "{consumer_stage} input {} has no matching {producer_stage} output semantic {}{}",
                cons.describe(),
                cons.semantic,
                cons.semantic_index
            )),
            Some(prod) => {
                if !prod.shape_compatible(cons) {
                    let prod_ty = format_shape(prod);
                    let cons_ty = format_shape(cons);
                    errors.push(format!(
                        "{consumer_stage} input {} expected {cons_ty} from {producer_stage} output {}, but found {prod_ty}",
                        cons.describe(),
                        prod.describe()
                    ));
                } else if !prod.interpolation.is_compatible_with(cons.interpolation) {
                    errors.push(format!(
                        "{consumer_stage} input {} interpolation `{}` does not match {producer_stage} output {} (`{}`)",
                        cons.describe(),
                        cons.interpolation.name(),
                        prod.describe(),
                        prod.interpolation.name()
                    ));
                } else {
                    links.push(((*prod).clone(), cons.clone()));
                }
            }
        }
    }
    if !errors.is_empty() {
        return Err(crate::error::NgpuError::Validation(format!(
            "graphics pipeline payload link failed ({producer_stage} → {consumer_stage}):\n  {}",
            errors.join("\n  ")
        )));
    }
    Ok(links)
}

pub(super) fn format_shape(field: &StageIoField) -> String {
    if field.vector_size <= 1 {
        field.scalar_type.clone()
    } else {
        format!("{}{}", field.scalar_type, field.vector_size)
    }
}

// ---------------------------------------------------------------------------
// IA validation
// ---------------------------------------------------------------------------

pub(super) fn vertex_format_compatible(format: VertexFormat, field: &StageIoField) -> bool {
    let scalar = field.scalar_type.as_str();
    match (format, field.vector_size) {
        (VertexFormat::Float32, 1)
        | (VertexFormat::Float32x2, 2)
        | (VertexFormat::Float32x3, 3)
        | (VertexFormat::Float32x4, 4) => scalar == "float",
        (VertexFormat::Uint32, 1) => scalar == "uint",
        (VertexFormat::Sint32, 1) => scalar == "int",
        (VertexFormat::Uint8x4 | VertexFormat::Unorm8x4, 4) => {
            scalar == "float" || scalar == "uint" || scalar == "int"
        }
        _ => false,
    }
}

/// # Errors
/// Returns an error if the operation fails.
pub fn validate_vertex_layout(
    layout: &VertexBufferLayout,
    vertex_inputs: &[StageIoField],
) -> Result<()> {
    let required: Vec<&StageIoField> = vertex_inputs
        .iter()
        .filter(|f| !is_ia_system_value(f))
        .collect();
    if required.is_empty() {
        return Ok(());
    }
    if layout.attributes.is_empty() {
        let names: Vec<String> = required.iter().map(|f| f.describe()).collect();
        return Err(crate::error::NgpuError::Validation(format!(
            "vertex stage expects input attributes [{}] but RenderPipelineDesc.vertex_layout is empty. \
             Provide a VertexBufferLayout (or GpuType::vertex_buffer_layout) that matches those semantics.",
            names.join(", ")
        )));
    }
    let mut attrs: Vec<_> = layout.attributes.iter().collect();
    attrs.sort_by_key(|a| a.location);
    let mut errors = Vec::new();
    for (i, field) in required.iter().enumerate() {
        let Some(attr) = attrs.get(i) else {
            errors.push(format!(
                "vertex input {} has no matching vertex-layout attribute (need location {i})",
                field.describe()
            ));
            continue;
        };
        if !vertex_format_compatible(attr.format, field) {
            errors.push(format!(
                "vertex input {} expected a {}{} layout format, but location {} is {:?}",
                field.describe(),
                field.scalar_type,
                if field.vector_size <= 1 {
                    String::new()
                } else {
                    field.vector_size.to_string()
                },
                attr.location,
                attr.format
            ));
        }
    }
    if !errors.is_empty() {
        return Err(crate::error::NgpuError::Validation(format!(
            "vertex input layout does not match the vertex stage:\n  {}",
            errors.join("\n  ")
        )));
    }
    Ok(())
}
