//! Shader modules: built-ins plus registered Slang libraries (`ngpu`
//! library registered by default on every device).

/// Raw `[shader("...")]` built-in sources; the ngpu-entry-point
/// variants are in `api::shaders`, under distinct names.
pub mod builtins;
mod module;
mod provenance;
#[cfg(test)]
mod tests;

pub use module::{
    AmplificationStage, ClosestHitStage, ComputeStage, FragmentStage, MeshStage, MissStage,
    RayGenStage, ShaderDesc, ShaderModule, ShaderStage, Unstaged, VertexStage,
};
#[cfg(any(test, all(target_os = "macos", feature = "metal")))]
#[cfg_attr(
    not(all(target_os = "macos", feature = "metal")),
    expect(unused_imports)
)]
pub use provenance::PRECISE_MATH_DEFINE;
#[expect(unused_imports)]
pub use provenance::SUBGROUP_WIDTH_DEFINE;
#[expect(unused_imports)]
pub use provenance::ShaderProvenance;
