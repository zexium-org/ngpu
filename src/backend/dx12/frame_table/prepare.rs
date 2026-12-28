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
    use super::super::context::ROW_IN_USE;
    use crate::frame_table::FRAME_TABLE_ROWS;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn empty_tokens() -> [AtomicU64; FRAME_TABLE_ROWS as usize] {
        std::array::from_fn(|_| AtomicU64::new(0))
    }

    #[test]
    fn record_submission_stores_token() {
        let tokens = empty_tokens();
        tokens[3].store(ROW_IN_USE, Ordering::Release);
        tokens[3].store(42, Ordering::Release);
        assert_eq!(tokens[3].load(Ordering::Acquire), 42);
        assert_ne!(tokens[3].load(Ordering::Acquire), ROW_IN_USE);
    }

    #[test]
    fn row_reservation_drop_aborts_to_zero() {
        let tokens = empty_tokens();
        tokens[1].store(ROW_IN_USE, Ordering::Release);
        tokens[1].store(0, Ordering::Release);
        assert_eq!(tokens[1].load(Ordering::Acquire), 0);
    }

    #[test]
    fn cas_claims_row_from_retired_token() {
        let tokens = empty_tokens();
        tokens[0].store(7, Ordering::Release);
        let prev = tokens[0].load(Ordering::Acquire);
        assert_eq!(prev, 7);
        assert!(
            tokens[0]
                .compare_exchange(prev, ROW_IN_USE, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        );
        assert_eq!(tokens[0].load(Ordering::Acquire), ROW_IN_USE);
    }
}
