//! Frame table: selector (arg slot 0) and device table (arg slot 1) encoded once;
//! each segment snapshots its payload into its own staging buffer, blit-copied
//! into its ring row in command-buffer order.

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
