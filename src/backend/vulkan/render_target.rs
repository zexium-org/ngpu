//! Render target creation, recording, and lifecycle. Split into submodules
//! under 500 lines each; this root re-exports the original surface.

mod create;
mod destroy;
mod ops;
mod record;
#[cfg(test)]
mod tests;

pub(super) use create::{color_texture, create_with_depth};
pub(super) use destroy::destroy;
pub(super) use record::record_render_pass_to_buffer;
