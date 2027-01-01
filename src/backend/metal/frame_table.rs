//! Frame-table rows: each segment reserves its own row buffer, encoded
//! at its own argument-buffer slot and read directly via `_rs2`; see
//! `crate::frame_table`.

mod context;
mod prologue;
#[cfg(test)]
mod tests;

pub(super) use context::{FrameTableSnapshot, MetalFrameTable};
pub(super) use prologue::{
    extract_staging_from_commands, extract_staging_from_graph, init_device,
    prepare_render_commands, recycle_snapshots_for_device, release_snapshots_for_device,
    run_prologue_for_device, stage_bindless_uploads,
};
