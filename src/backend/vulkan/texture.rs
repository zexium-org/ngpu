//! Texture creation, upload, and lifecycle. Split into submodules under
//! 500 lines each; this root re-exports the original surface.

mod compute_upload;
mod create;
mod lifecycle;
mod upload;

pub(super) use compute_upload::{
    ComputeTextureScratch, allocate_compute_texture_staging, copy_buffer_to_texture_flat_bytes,
    record_compute_texture_upload,
};
#[cfg_attr(not(unix), expect(unused_imports))]
pub(super) use create::register_bindless;
pub(super) use create::{Placement, create, create_texture_views};
pub(super) use lifecycle::{bindless_index, bindless_sampled_index, destroy, set_debug_name};
pub(super) use upload::{record_copy_texture_to_readback, write_region};
