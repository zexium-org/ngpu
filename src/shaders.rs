//! Built-in Slang sources, included from `shaders/` at compile time.
//!
//! These use ngpu entry-point attributes (`[ngpu_vertex]`, ...).
//! The raw `[shader("...")]` variants ([`crate::api::shaders::VERTEX_COLOR_2D`],
//! [`crate::api::shaders::SOLID_COLOR`]) are re-exported here too; names are kept
//! distinct so a source is never ambiguous.

pub use crate::shader::builtins::{SOLID_COLOR, VERTEX_COLOR_2D};

/// Simple 2D vertex + fragment shader for colored vertices, with
/// ngpu entry-point attributes. The raw-attribute variant is
/// [`crate::api::shaders::VERTEX_COLOR_2D`].
pub const VERTEX_COLOR_2D_NGPU_ENTRY: &str = include_str!("../shaders/vertex_color_2d.slang");

/// Simple colored triangle shader (procedural vertices from vertex ID)
pub const TRIANGLE: &str = include_str!("../shaders/triangle.slang");

/// Depth-testing shader: vertex carries (x, y, z) position + RGBA color. Used by depth occlusion tests and the `depth_quads` example.
pub const DEPTH_TEST: &str = include_str!("../shaders/depth_test.slang");

/// Compute shader downsampling one mip level by 2x2 box average.
pub const GENERATE_MIPMAP: &str = include_str!("../shaders/generate_mipmap.slang");

#[cfg(test)]
mod tests {
    #[test]
    fn test_generate_mipmap_has_compute_entry() {
        assert!(super::GENERATE_MIPMAP.contains("[ngpu_compute]"));
        assert!(super::GENERATE_MIPMAP.contains("cs_main"));
    }

    use super::*;

    use crate::types::OptimizationLevel;

    #[test]
    fn test_all_shaders_non_empty() {
        assert!(
            !VERTEX_COLOR_2D_NGPU_ENTRY.is_empty(),
            "VERTEX_COLOR_2D_NGPU_ENTRY shader is empty"
        );
        assert!(!TRIANGLE.is_empty(), "TRIANGLE shader is empty");
    }

    #[test]
    fn test_shaders_have_entry_points() {
        let shaders = [
            ("VERTEX_COLOR_2D_NGPU_ENTRY", VERTEX_COLOR_2D_NGPU_ENTRY),
            ("TRIANGLE", TRIANGLE),
        ];

        for (name, source) in shaders {
            assert!(
                source.contains("[ngpu_vertex]"),
                "{name} missing vertex shader entry point"
            );
            assert!(
                source.contains("[ngpu_fragment]"),
                "{name} missing fragment shader entry point"
            );
        }
    }

    #[test]
    fn test_shaders_have_main_functions() {
        let shaders = [
            ("VERTEX_COLOR_2D_NGPU_ENTRY", VERTEX_COLOR_2D_NGPU_ENTRY),
            ("TRIANGLE", TRIANGLE),
        ];

        for (name, source) in shaders {
            assert!(
                source.contains("vs_main"),
                "{name} missing vs_main function"
            );
            assert!(
                source.contains("fs_main"),
                "{name} missing fs_main function"
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_descriptor_handle_compiles() {
        use crate::slang::{ShaderTarget, SlangCompiler};

        let compiler = SlangCompiler::new().expect("Failed to create Slang compiler");

        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let shader_path = manifest_dir.join("shaders");
        let shader_path_str = shader_path.to_string_lossy();

        let test_shader = std::fs::read_to_string(shader_path.join("test_descriptor_handle.slang"))
            .expect("Failed to read test_descriptor_handle.slang");

        let result = compiler.compile_bindless_with_reflection_and_defines(
            &test_shader,
            ShaderTarget::Spirv,
            &[],
            &[&shader_path_str],
            &[],
            &[],
            OptimizationLevel::Default,
        );
        assert!(
            result.is_ok(),
            "test_descriptor_handle failed to compile for SPIRV: {:?}",
            result.err()
        );

        #[cfg(windows)]
        {
            let result = compiler.compile_bindless_with_reflection_and_defines(
                &test_shader,
                ShaderTarget::Dxil,
                &[],
                &[&shader_path_str],
                &[],
                &[],
                OptimizationLevel::Default,
            );
            assert!(
                result.is_ok(),
                "test_descriptor_handle failed to compile for DXIL: {:?}",
                result.err()
            );
        }

        let result = compiler.compile_bindless_with_reflection_and_defines(
            &test_shader,
            ShaderTarget::Metal,
            &[],
            &[&shader_path_str],
            &[],
            &[],
            OptimizationLevel::Default,
        );
        assert!(
            result.is_ok(),
            "test_descriptor_handle failed to compile for Metal: {:?}",
            result.err()
        );
    }

    /// Unified access functions compile per backend; requires `graphics`.
    #[cfg(feature = "graphics")]
    #[test]
    fn test_access_functions_compiles() {
        use crate::slang::{ShaderTarget, SlangCompiler};

        let compiler = SlangCompiler::new().expect("Failed to create Slang compiler");

        let test_shader = include_str!("../shaders/test_access_functions.slang");
        let shader_path = std::env::current_dir()
            .unwrap()
            .join("shaders")
            .to_string_lossy()
            .to_string();
        let shader_path_str = shader_path.as_str();

        let result = compiler.compile_bindless_with_reflection_and_defines(
            test_shader,
            ShaderTarget::Spirv,
            &[],
            &[shader_path_str],
            &[],
            &[],
            OptimizationLevel::Default,
        );
        assert!(
            result.is_ok(),
            "test_access_functions failed to compile for SPIRV: {:?}",
            result.err()
        );

        #[cfg(windows)]
        {
            let result = compiler.compile_bindless_with_reflection_and_defines(
                test_shader,
                ShaderTarget::Dxil,
                &[],
                &[shader_path_str],
                &[],
                &[],
                OptimizationLevel::Default,
            );
            assert!(
                result.is_ok(),
                "test_access_functions failed to compile for DXIL: {:?}",
                result.err()
            );
        }

        let result = compiler.compile_bindless_with_reflection_and_defines(
            test_shader,
            ShaderTarget::Metal,
            &[],
            &[shader_path_str],
            &[],
            &[],
            OptimizationLevel::Default,
        );
        assert!(
            result.is_ok(),
            "test_access_functions failed to compile for Metal: {:?}",
            result.err()
        );
    }

    /// Manual YCbCr plane sampling and conversion compile per backend.
    #[cfg(feature = "graphics")]
    #[test]
    fn test_ngpu_std_color_compiles() {
        use crate::slang::{ShaderTarget, SlangCompiler};

        let compiler = SlangCompiler::new().expect("Failed to create Slang compiler");
        let test_shader = include_str!("../shaders/test_ngpu_std_color.slang");
        let shader_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("shaders")
            .to_string_lossy()
            .to_string();

        #[cfg(not(windows))]
        let targets = [ShaderTarget::Spirv, ShaderTarget::Metal];
        #[cfg(windows)]
        let targets = [ShaderTarget::Spirv, ShaderTarget::Metal, ShaderTarget::Dxil];
        for target in targets {
            let result = compiler.compile_bindless_with_reflection_and_defines(
                test_shader,
                target,
                &[],
                &[shader_path.as_str()],
                &[],
                &[],
                OptimizationLevel::Default,
            );
            assert!(
                result.is_ok(),
                "test_ngpu_std_color failed to compile for {target:?}: {:?}",
                result.err()
            );
        }
    }

    #[test]
    fn test_ngpu_std_math_compiles() {
        use crate::slang::{ShaderTarget, SlangCompiler, SlangStage};

        let compiler = SlangCompiler::new().expect("Failed to create Slang compiler");

        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let shader_path = manifest_dir.join("shaders");
        let shader_path_str = shader_path.to_string_lossy();

        let test_shader = std::fs::read_to_string(shader_path.join("test_ngpu_std_math.slang"))
            .expect("Failed to read test_ngpu_std_math.slang");

        let entry = &[("cs_main", SlangStage::Compute)];

        let result = compiler.compile_bindless_with_reflection_and_defines(
            &test_shader,
            ShaderTarget::Spirv,
            entry,
            &[&shader_path_str],
            &[],
            &[],
            OptimizationLevel::Default,
        );
        assert!(
            result.is_ok(),
            "test_ngpu_std_math failed to compile for SPIRV: {:?}",
            result.err()
        );

        #[cfg(windows)]
        {
            let result = compiler.compile_bindless_with_reflection_and_defines(
                &test_shader,
                ShaderTarget::Dxil,
                entry,
                &[&shader_path_str],
                &[],
                &[],
                OptimizationLevel::Default,
            );
            assert!(
                result.is_ok(),
                "test_ngpu_std_math failed to compile for DXIL: {:?}",
                result.err()
            );
        }

        #[cfg(target_os = "macos")]
        {
            let result = compiler.compile_bindless_with_reflection_and_defines(
                &test_shader,
                ShaderTarget::Metal,
                entry,
                &[&shader_path_str],
                &[],
                &[],
                OptimizationLevel::Default,
            );
            assert!(
                result.is_ok(),
                "test_ngpu_std_math failed to compile for Metal: {:?}",
                result.err()
            );
        }
    }

    /// Portable `Interlocked<T>` cells, storage and groupshared.
    #[test]
    fn test_ngpu_std_interlocked_compiles() {
        use crate::slang::{ShaderTarget, SlangCompiler, SlangStage};

        let compiler = SlangCompiler::new().expect("Failed to create Slang compiler");

        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let shader_path = manifest_dir.join("shaders");
        let shader_path_str = shader_path.to_string_lossy();

        let test_shader =
            std::fs::read_to_string(shader_path.join("test_ngpu_std_interlocked.slang"))
                .expect("Failed to read test_ngpu_std_interlocked.slang");

        let entry = &[("cs_main", SlangStage::Compute)];

        let compile = |target: ShaderTarget| {
            let result = compiler.compile_bindless_with_reflection_and_defines(
                &test_shader,
                target,
                entry,
                &[&shader_path_str],
                &[],
                &[],
                OptimizationLevel::Default,
            );
            assert!(
                result.is_ok(),
                "test_ngpu_std_interlocked failed to compile for {target:?}: {:?}",
                result.err()
            );
        };

        compile(ShaderTarget::Spirv);
        compile(ShaderTarget::Metal);
        #[cfg(windows)]
        compile(ShaderTarget::Dxil);

        let wgsl_source =
            crate::slang::virtual_main::transform_virtual_main_webgpu_compute(&test_shader, &[])
                .expect("WebGPU virtual-main lowering");
        let wgsl = compiler.compile_bindless_with_reflection_and_defines(
            &wgsl_source,
            ShaderTarget::Wgsl,
            entry,
            &[&shader_path_str],
            &[],
            &[],
            OptimizationLevel::Default,
        );
        assert!(
            wgsl.is_ok(),
            "test_ngpu_std_interlocked failed to compile for Wgsl: {:?}",
            wgsl.err()
        );

        let cuda_source =
            crate::slang::virtual_main::transform_virtual_main_cuda_compute(&test_shader, &[])
                .expect("CUDA virtual-main lowering");
        let cuda = compiler.compile_bindless_with_reflection_and_defines(
            &cuda_source,
            ShaderTarget::CudaSource,
            entry,
            &[&shader_path_str],
            &[],
            &[],
            OptimizationLevel::Default,
        );
        assert!(
            cuda.is_ok(),
            "test_ngpu_std_interlocked failed to compile for CudaSource: {:?}",
            cuda.err()
        );
    }
}
