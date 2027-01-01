use super::super::cast::saturating_u32;
use crate::sync::RwLockExt;
use anyhow::{Context, Result};

pub(in crate::backend::dx12) fn prepare_render_commands(
    record: &super::super::submit_session::Dx12RecordState<'_>,
    commands: &[crate::backend::RenderCommand],
) -> Result<(Vec<u32>, Vec<crate::backend::RenderCommand>, bool)> {
    use crate::backend::RenderCommand;
    use crate::frame_table::FrameTableStaging;

    crate::backend::with_layout_validation(record.validation, || {
        crate::backend::validate_render_pass_bind_resources(
            commands,
            |h| {
                record.pipelines.read_unpoisoned().entries.get(&h).map(|p| {
                    (
                        p.binding_element_strides.clone(),
                        p.shader_debug_name.clone(),
                    )
                })
            },
            |h| {
                record
                    .buffers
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
            RenderCommand::BindResources { buffers } => {
                let indices: Vec<u32> = buffers
                    .iter()
                    .map(|h| {
                        record
                            .buffers
                            .read_unpoisoned()
                            .entries
                            .get(h)
                            .and_then(|b| b.bindless_offset)
                            .with_context(|| {
                                format!("BindResources: buffer handle {h:?} has no bindless offset")
                            })
                    })
                    .collect::<Result<_>>()?;
                let frame_table_base = staging.alloc_dispatch(saturating_u32(indices.len()));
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

#[cfg(test)]
mod tests {
    use crate::frame_table::{FrameTableStaging, RowChoice, RowState, choose_row};

    /// Render staging past the old 32768 row stride lowers in full.
    #[test]
    fn render_staging_past_old_stride_is_not_truncated() {
        let mut staging = FrameTableStaging::new();
        let base = staging.alloc_dispatch(40000);
        staging.write_dispatch_indices(base, &vec![3u32; 40000]);
        assert!(staging.check().is_ok());
        assert_eq!(staging.used_words(), 40000);
    }

    /// All rows in flight adds a row instead of waiting on the fence;
    /// a completed row is reused, and growth never targets an
    /// in-flight row (its descriptor must not move under it).
    #[test]
    fn row_acquisition_never_waits_or_touches_in_flight_rows() {
        let rows = [(65536, RowState::Free(10)), (1024, RowState::Reserved)];
        assert_eq!(choose_row(rows, 40000, 9), RowChoice::Add);
        assert_eq!(choose_row(rows, 40000, 10), RowChoice::Reuse(0));
        assert_eq!(choose_row(rows, 70000, 10), RowChoice::Grow(0));
    }
}
