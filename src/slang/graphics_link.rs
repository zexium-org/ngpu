//! Automatic reflected linking for Ngpu graphics pipelines.
//!
//! A graphics pipeline is a typed connection:
//! vertex input → vertex/mesh stage → interpolated payload → fragment stage.
//! Payloads are shader-owned; Rust never repeats the varying struct.
//!
//! Virtual-main bindless parameters are merged by name into one pipeline-wide
//! resource contract. Each stage may declare only the resources it uses; wrappers
//! remap local names onto the shared push-constant slot order.

mod link;
mod parse;
mod payload;
mod resources;
#[cfg(test)]
mod tests;
mod types;

#[cfg(test)]
pub use link::missing_required_bindings;
pub use link::{link_mesh_pipeline, link_raster_pipeline, refine_payload_link};
pub use parse::parse_semantic;
pub use parse::parse_value_shape;
pub use payload::validate_vertex_layout;
pub use types::{
    LinkedMeshPipeline, LinkedRasterPipeline, SlotRemap, remap_is_identity, slot_remap_fingerprint,
};
// `pub` only so `api` can re-export these at `api::...`; the
// `graphics_link` module itself is `pub(crate)`.
pub use types::{
    GraphicsPipelineInterface, InterpolationMode, PipelineResource, PipelineResourceContract,
    StageInterface, StageIoField,
};
