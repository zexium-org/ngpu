//! Frame table: selector (arg slot 0) and device table (arg slot 1) encoded once;
//! each submission CPU-writes its ring row, guarded against in-flight reuse.

mod context;
mod prologue;
#[cfg(test)]
mod tests;

pub(super) use context::MetalFrameTable;
pub(super) use prologue::{
    extract_staging_from_commands, extract_staging_from_graph, init_device,
    merge_staging_for_render_sync, prepare_render_commands, record_submission_for_device,
    run_prologue_for_device, stage_bindless_uploads, sync_table_row_to_device,
};
