//! Render pipeline management.

mod link;
mod mesh;
mod render;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub use mesh::MeshPipelineDesc;
#[expect(unused_imports)]
pub use mesh::{MeshPipeline, MeshPipelineBuilder};
#[expect(unused_imports)]
pub use render::{RenderPipeline, RenderPipelineBuilder, RenderPipelineDesc};
