use super::super::types::{SharedBufferTable, SharedPipelineTable};
use crate::backend::GpuCommand;
use crate::checked::sat_u32;
use crate::frame_table::FRAME_TABLE_TABLE_U32S;
use crate::sync::RwLockExt;
use anyhow::{Context, Result};

pub fn prepare_render_commands(
    validation: crate::validation_env::Validation,
    buffers: &SharedBufferTable,
    pipelines: &SharedPipelineTable,
    commands: &[crate::backend::RenderCommand],
) -> Result<(Vec<u32>, Vec<crate::backend::RenderCommand>, bool)> {
    use crate::backend::RenderCommand;
    use crate::frame_table::FrameTableStaging;

    crate::backend::with_layout_validation(validation, || {
        crate::backend::validate_render_pass_bind_resources(
            commands,
            |h| {
                pipelines.read_unpoisoned().entries.get(&h).map(|p| {
                    (
                        p.binding_element_strides.clone(),
                        p.shader_debug_name.clone(),
                    )
                })
            },
            |h| {
                buffers
                    .read_unpoisoned()
                    .entries
                    .get(&h)
                    .and_then(|b| b.element_stride)
            },
        )
    })?;

    let mut staging = FrameTableStaging::new();
    let lowered = commands
        .iter()
        .map(|cmd| match cmd {
            RenderCommand::BindResources { buffers: handles } => {
                let indices: Vec<u32> = handles
                    .iter()
                    .map(|h| {
                        buffers
                            .read_unpoisoned()
                            .entries
                            .get(h)
                            .and_then(|b| b.bindless_index)
                            .with_context(|| {
                                format!("BindResources: buffer handle {h:?} has no bindless index")
                            })
                    })
                    .collect::<Result<_>>()?;
                let frame_table_base = staging.alloc_dispatch(sat_u32(indices.len()));
                staging.write_dispatch_indices(frame_table_base, &indices);
                Ok(RenderCommand::BindResourcesRaw {
                    indices: Vec::new(),
                    user: Vec::new(),
                    frame_table_base,
                })
            }
            other => {
                let batch = crate::frame_table::lower_render_pass_commands(
                    &mut staging,
                    std::slice::from_ref(other),
                );
                Ok(batch.into_iter().next().unwrap_or_else(|| other.clone()))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    staging.check()?;
    let has_bindings = staging.has_bindings();
    Ok((staging.data, lowered, has_bindings))
}

pub fn merge_staging_for_render_sync(graph: &[u32], render: &[u32]) -> Vec<u32> {
    let len = graph.len().max(render.len()).min(FRAME_TABLE_TABLE_U32S);
    let mut merged = vec![0u32; len];
    for (i, slot) in merged.iter_mut().enumerate().take(len) {
        *slot = graph.get(i).copied().unwrap_or(0);
        if let Some(&value) = render.get(i).filter(|&&v| v != 0) {
            *slot = value;
        }
    }
    merged
}

pub fn extract_staging_from_graph(
    commands: &[crate::backend::GraphCommand],
) -> Option<std::sync::Arc<[u32]>> {
    commands.iter().find_map(|c| match c {
        crate::backend::GraphCommand::Compute(GpuCommand::FrameTableStaging { data }) => {
            Some(std::sync::Arc::clone(data))
        }
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_staging_overlays_render_indices_without_dropping_compute() {
        let graph = vec![7u32];
        let render = vec![0u32, 42];
        let merged = merge_staging_for_render_sync(&graph, &render);
        assert_eq!(merged[0], 7);
        assert_eq!(merged[1], 42);
    }
}
