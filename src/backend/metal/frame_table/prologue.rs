use super::super::mtl;
use super::super::types::{ARGUMENT_BUFFER_SIZE, LogicalDevice};
use super::context::row_word_offset;
use crate::backend::GpuCommand;
use crate::checked::{CheckedSpan, sat_u32};
use crate::frame_table::{
    FRAME_TABLE_ROW_STRIDE, FRAME_TABLE_TABLE_BYTES, FRAME_TABLE_TABLE_U32S,
    FRAME_TABLE_USER_SLOT_BASE, FrameTableStaging,
};
use crate::sync::MutexExt;
use crate::timeline::TimelineValue;
use anyhow::{Context, Result};
use mtl::{
    MTLBlitCommandEncoder as _, MTLBuffer as _, MTLCommandBuffer as _, MTLCommandEncoder as _,
};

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

pub(in crate::backend::metal) fn run_prologue_for_device(
    state: &super::super::types::MetalState,
    device_handle: super::super::DeviceHandle,
    ld: &LogicalDevice,
    staging_data: &[u32],
    completed: TimelineValue,
) -> Result<u32> {
    let mut ft = ld.frame_table.lock_unpoisoned();
    ft.run_prologue(staging_data, completed, |tok| {
        const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);
        if !super::super::context::wait_until_device_seq_at_least(
            state,
            device_handle,
            tok,
            TIMEOUT,
        ) {
            anyhow::bail!("frame table prologue timed out waiting for timeline {tok}");
        }
        Ok(())
    })
}

pub(in crate::backend::metal) fn record_submission_for_device(
    ld: &LogicalDevice,
    row: u32,
    token: TimelineValue,
) {
    ld.frame_table
        .lock_unpoisoned()
        .record_submission(row, token);
}

/// Merge staging; render non-zero words win.
pub(in crate::backend::metal) fn merge_staging_for_render_sync(
    graph: &[u32],
    render: &[u32],
) -> Vec<u32> {
    let len = graph.len().max(render.len()).min(FRAME_TABLE_TABLE_U32S);
    (0..len)
        .map(|i| {
            render
                .get(i)
                .copied()
                .filter(|&v| v != 0)
                .or_else(|| graph.get(i).copied())
                .unwrap_or(0)
        })
        .collect()
}

/// Snapshot CPU staging into the Private GPU buffers, in command-buffer
/// order before any encoder that reads them. Host encodes/writes into the
/// Shared staging are not ordered before dispatches on their own.
pub(in crate::backend::metal) fn stage_bindless_uploads(
    ld: &LogicalDevice,
    command_buffer: &mtl::CommandBufferRef,
) {
    let arg_gpu = &ld.argument_device;
    let ft = ld.frame_table.lock_unpoisoned();
    let table_cpu = ft.staging.clone();
    let gpu_table = ft.table.clone();
    drop(ft);
    mtl::flush_staging(&ld.argument_buffer, ARGUMENT_BUFFER_SIZE);
    mtl::flush_staging(&table_cpu, FRAME_TABLE_TABLE_BYTES);
    let Some(blit) = command_buffer.blitCommandEncoder() else {
        return;
    };
    unsafe {
        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
            &ld.argument_buffer,
            0,
            arg_gpu,
            0,
            mtl::ns_uint(ARGUMENT_BUFFER_SIZE),
        );
    }
    unsafe {
        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
            &table_cpu,
            0,
            &gpu_table,
            0,
            mtl::ns_uint(FRAME_TABLE_TABLE_BYTES),
        );
    }
    blit.endEncoding();
}

pub(in crate::backend::metal) fn sync_table_row_to_device(
    ld: &LogicalDevice,
    data: &[u32],
    row: u32,
) -> Result<()> {
    let row_u32s = FRAME_TABLE_ROW_STRIDE as usize;
    let copy_u32s = data.len().min(row_u32s).min(FRAME_TABLE_TABLE_U32S);
    let src = data.span(..copy_u32s)?;

    let dest_ptr = {
        let ft = ld.frame_table.lock_unpoisoned();
        let writable = &ft.staging;
        let table_ptr = writable.contents().cast::<u32>();
        drop(ft);
        let word_offset = row_word_offset(row)?;
        unsafe { table_ptr.add(word_offset) }
    };
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dest_ptr.as_ptr(), copy_u32s);
    }
    Ok(())
}
