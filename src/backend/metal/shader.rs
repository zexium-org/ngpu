mod compile;
mod lifecycle;
mod patch;
#[cfg(test)]
mod tests;

pub(super) use compile::{ensure_stage_compiled, stage_library};
pub(super) use lifecycle::{create, destroy};
#[expect(unused_imports)]
pub(super) use patch::{
    patch_compute_msl, patch_mesh_msl_user_semantics, patch_vertex_msl_entry_point_params,
    patch_vertex_stage_in_pointer,
};
