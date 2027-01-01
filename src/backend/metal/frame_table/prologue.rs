use super::super::mtl;
use super::super::types::LogicalDevice;
use super::context::FrameTableSnapshot;
use crate::backend::GpuCommand;
use crate::checked::sat_u32;
use crate::frame_table::{FRAME_TABLE_USER_SLOT_BASE, FrameTableStaging};
use crate::sync::MutexExt;
use crate::timeline::TimelineValue;
use anyhow::{Context, Result};
use mtl::{MTLBlitCommandEncoder as _, MTLCommandBuffer as _, MTLCommandEncoder as _};

pub(in crate::backend::metal) fn init_device(ld: &LogicalDevice) {
    ld.resource_registry
        .ensure_storage_start(FRAME_TABLE_USER_SLOT_BASE);
}

pub(in crate::backend::metal) fn extract_staging_from_commands(
    commands: &[GpuCommand],
) -> Option<std::sync::Arc<[u32]>> {
    commands.iter().find_map(|c| match c {
        GpuCommand::FrameTableStaging { data } => Some(std::sync::Arc::clone(data)),
        _ => None,
    })
}

pub(in crate::backend::metal) fn extract_staging_from_graph(
    commands: &[crate::backend::GraphCommand],
) -> Option<std::sync::Arc<[u32]>> {
    commands.iter().find_map(|c| match c {
        crate::backend::GraphCommand::Compute(GpuCommand::FrameTableStaging { data }) => {
            Some(std::sync::Arc::clone(data))
        }
        _ => None,
    })
}

pub(in crate::backend::metal) fn prepare_render_commands(
    validation: crate::validation_env::Validation,
    buffers: &std::collections::HashMap<
        super::super::BufferHandle,
        super::super::types::BufferState,
    >,
    pipelines: &std::collections::HashMap<
        super::super::PipelineHandle,
        super::super::types::PipelineState,
    >,
    commands: &[crate::backend::RenderCommand],
) -> Result<(Vec<u32>, Vec<crate::backend::RenderCommand>, bool)> {
    use crate::backend::RenderCommand;

    crate::backend::with_layout_validation(validation, || {
        crate::backend::validate_render_pass_bind_resources(
            commands,
            |h| {
                pipelines.get(&h).map(|p| {
                    (
                        p.binding_element_strides.clone(),
                        p.shader_debug_name.clone(),
                    )
                })
            },
            |h| buffers.get(&h).and_then(|b| b.element_stride),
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
                        buffers.get(h).map(|b| b.arg_buffer_index).with_context(|| {
                            format!("BindResources: buffer handle {h:?} has no arg index")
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

/// Snapshot one segment's frame-table payload into its own immutable
/// staging buffer. The caller must eventually recycle the snapshot with
/// the submission token or release it via [`release_snapshots_for_device`].
pub(in crate::backend::metal) fn run_prologue_for_device(
    ld: &LogicalDevice,
    staging_data: &[u32],
    completed: TimelineValue,
) -> Result<FrameTableSnapshot> {
    ld.frame_table
        .lock_unpoisoned()
        .snapshot(ld, staging_data, completed)
}

/// Park a committed submission's snapshots until `token` completes.
pub(in crate::backend::metal) fn recycle_snapshots_for_device(
    ld: &LogicalDevice,
    snapshots: Vec<FrameTableSnapshot>,
    token: TimelineValue,
) {
    ld.frame_table
        .lock_unpoisoned()
        .recycle_snapshots(snapshots, token);
}

/// Release snapshots of a submission that aborted before commit.
pub(in crate::backend::metal) fn release_snapshots_for_device(
    ld: &LogicalDevice,
    snapshots: Vec<FrameTableSnapshot>,
) {
    ld.frame_table
        .lock_unpoisoned()
        .release_snapshots(snapshots);
}

/// Snapshot the argument buffer's dirty range into its Private GPU
/// copy, in command-buffer order before any encoder that reads it.
/// Only slots encoded since the last staged copy are copied (the
/// range starts full, so the first copy publishes everything);
/// with nothing dirty no blit is recorded at all. All contexts
/// commit to the device's single queue, so a copy staged by an
/// earlier command buffer is ordered before later readers.
/// Frame-table payloads need no copy: each segment's row buffer is
/// encoded at its own argument slot and read directly by the shader.
pub(in crate::backend::metal) fn stage_bindless_uploads(
    ld: &LogicalDevice,
    command_buffer: &mtl::CommandBufferRef,
) -> anyhow::Result<()> {
    let Some((start, end)) = ld.take_argument_dirty() else {
        return Ok(());
    };
    let length = end.saturating_sub(start);
    if length == 0 {
        return Ok(());
    }
    mtl::flush_staging_range(&ld.argument_buffer, start, length);
    let blit = command_buffer
        .blitCommandEncoder()
        .ok_or_else(|| anyhow::anyhow!("blitCommandEncoder returned nil"))?;
    unsafe {
        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
            &ld.argument_buffer,
            mtl::ns_uint(start),
            &ld.argument_device,
            mtl::ns_uint(start),
            mtl::ns_uint(length),
        );
    }
    blit.endEncoding();
    Ok(())
}
