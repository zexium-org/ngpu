//! Slang shader compiler integration (crate-internal).
//!
//! Compilation, FFI, dynamic loading, virtual-main lowering, and
//! graphics linking are implementation details: this module and its
//! submodules are `pub(crate)`, so no `api::slang::...` path exists.
//! The only user-facing Slang types are the GPU-layout and reflection
//! types (`GpuType`, `LayoutCheck`, `GraphicsPipelineInterface`, ...),
//! whose canonical and sole public path is `ngpu::api` itself; they
//! are re-exported there from this module.
//!
//! Slang is ngpu's sole shader language, compiled to SPIR-V (Vulkan),
//! DXIL (DX12), and MSL (Metal).

pub mod compiler;
pub mod ffi;
mod gpu_type;
pub mod graphics_link;
pub mod loader;
pub mod virtual_main;

#[cfg(test)]
pub use compiler::CompiledShader;
pub use compiler::{
    CompiledShaderWithReflection, OwnedLayoutCheck, ParameterBlockLayout, ShaderReflection,
    ShaderTarget, SlangCompiler,
};
pub use ffi::SlangStage;
// The canonical public types: `pub` here only so `api` can re-export
// them at `api::...`; this module itself is `pub(crate)`, so these
// names have no `api::slang::...` path.
pub use compiler::{LayoutCheck, StructFieldLayout, StructLayout};
pub use gpu_type::{
    GpuField, GpuFieldKind, GpuFieldType, GpuType, PackedGpuField, PackedGpuLayout,
};
pub use graphics_link::{
    GraphicsPipelineInterface, InterpolationMode, PipelineResource, PipelineResourceContract,
    StageInterface, StageIoField,
};

#[must_use]
pub const fn canonical_entry_point(stage: SlangStage) -> &'static str {
    match stage {
        SlangStage::Vertex => "vs_main",
        SlangStage::Fragment => "fs_main",
        SlangStage::Compute => "cs_main",
        SlangStage::RayGeneration => "rgen_main",
        SlangStage::ClosestHit => "rchit_main",
        SlangStage::Miss => "rmiss_main",
        SlangStage::Mesh => "mesh_main",
        SlangStage::Amplification => "amp_main",
    }
}

pub const fn slang_stage_to_virtual_main(stage: SlangStage) -> virtual_main::Stage {
    match stage {
        SlangStage::Vertex => virtual_main::Stage::Vertex,
        SlangStage::Fragment => virtual_main::Stage::Fragment,
        SlangStage::Compute => virtual_main::Stage::Compute,
        SlangStage::RayGeneration => virtual_main::Stage::RayGeneration,
        SlangStage::ClosestHit => virtual_main::Stage::ClosestHit,
        SlangStage::Miss => virtual_main::Stage::Miss,
        SlangStage::Mesh => virtual_main::Stage::Mesh,
        SlangStage::Amplification => virtual_main::Stage::Amplification,
    }
}

/// Parse `[numthreads(x, y, z)]` from Slang shader source.
///
/// The input may be the full source string or just the inner content of the
/// `[numthreads(...)]` attribute (e.g. `"numthreads(64, 1, 1)"` or `"64, 1, 1"`).
///
/// Returns `None` if the attribute is absent or cannot be parsed;
/// callers must fail rather than invent a workgroup size, since
/// dispatch geometry has to match the shader.
pub fn parse_numthreads(source: &str) -> Option<[u32; 3]> {
    // Locate the `numthreads` keyword anywhere in the input.
    let kw_pos = source.find("numthreads")?;
    let after_kw = source.get(kw_pos + "numthreads".len()..)?.trim_start();
    // Accept both `numthreads(x,y,z)` and bare `x,y,z` (already inside parens).
    let inner = if let Some(stripped) = after_kw.strip_prefix('(') {
        let close = stripped.find(')')?;
        stripped.get(..close)?
    } else {
        // Input was already the content between parens.
        after_kw
    };
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    if parts.len() < 3 {
        return None;
    }
    let x: u32 = parts.first()?.parse().ok()?;
    let y: u32 = parts.get(1)?.parse().ok()?;
    let z: u32 = parts.get(2)?.parse().ok()?;
    Some([x, y, z])
}

#[cfg(test)]
mod canonical_entry_point_tests {
    use super::{SlangStage, canonical_entry_point};

    #[test]
    fn maps_graphics_compute_rt_and_mesh() {
        assert_eq!(canonical_entry_point(SlangStage::Vertex), "vs_main");
        assert_eq!(canonical_entry_point(SlangStage::Fragment), "fs_main");
        assert_eq!(canonical_entry_point(SlangStage::Compute), "cs_main");
        assert_eq!(
            canonical_entry_point(SlangStage::RayGeneration),
            "rgen_main"
        );
        assert_eq!(canonical_entry_point(SlangStage::ClosestHit), "rchit_main");
        assert_eq!(canonical_entry_point(SlangStage::Miss), "rmiss_main");
        assert_eq!(canonical_entry_point(SlangStage::Mesh), "mesh_main");
        assert_eq!(canonical_entry_point(SlangStage::Amplification), "amp_main");
    }
}
