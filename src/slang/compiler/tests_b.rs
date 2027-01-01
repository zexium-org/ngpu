/// Integration test: feeds a deliberate layout mismatch through the full
/// `compile_with_reflection` path and checks that the error message is
/// actionable (contains the struct name and "offset").
///
/// This is the path an agent hits when `NGPU_VALIDATE_LAYOUTS=1` is set
/// and a [`layout_check!`](crate::layout_check) struct drifts from its Slang counterpart.
#[test]
fn layout_validation_end_to_end_catches_mismatch() {
    use super::{OwnedLayoutCheck, ShaderTarget, SlangCompiler, SlangStage};
    use crate::types::OptimizationLevel;

    let compiler = SlangCompiler::new().expect("Slang compiler unavailable; skipping");

    // A minimal compute shader that declares MyUniforms.
    let source = r#"
        struct MyUniforms { float x; float y; };
        [shader("compute")]
        [numthreads(1, 1, 1)]
        void cs_main() {}
    "#;

    // Correct Rust layout for { float x; float y; } — size=8, y at offset 4.
    // We intentionally claim y is at offset 8, which Slang will disagree with.
    let bad_check = OwnedLayoutCheck {
        type_name: "MyUniforms".into(),
        rust_size: 8,
        rust_fields: vec![
            ("x".into(), 0, 4),
            ("y".into(), 8, 4), // wrong: Slang reflects offset 4
        ],
    };

    let err = compiler
        .compile_with_reflection(
            source,
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[],
            &[],
            &[bad_check],
            OptimizationLevel::None,
        )
        .unwrap_err()
        .to_string();

    assert!(
        err.contains("MyUniforms"),
        "error should name the mismatched struct: {err}"
    );
    assert!(
        err.contains("offset"),
        "error should describe the offset mismatch: {err}"
    );
    assert!(
        err.contains("`y`"),
        "error should name the offending field: {err}"
    );
}

/// Integration test: compiles a `[ngpu_compute]` shader that uses
/// `Scattered<uint>` and a broadcast struct, then verifies that the
/// reflected `binding_element_strides` contain the expected values.
#[test]
fn stride_extraction_end_to_end() {
    use super::{ShaderTarget, SlangCompiler, SlangStage};
    use crate::types::OptimizationLevel;

    let compiler = SlangCompiler::new().expect("Slang compiler unavailable; skipping");

    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("shaders").to_string_lossy().into_owned();

    let source = r"
        import ngpu_std;

        struct Params { float x; float y; };

        [ngpu_compute]
        [numthreads(64, 1, 1)]
        void cs_main(Params cfg, Scattered<uint> data, ThreadId id) {
            data[id.x] = uint(cfg.x);
        }
    ";

    let result = compiler
        .compile_with_reflection(
            source,
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[("__SPIRV__", "1")],
            &[],
            OptimizationLevel::None,
        )
        .expect("compilation failed");

    let strides = &result.reflection.binding_element_strides;
    assert_eq!(strides.len(), 2, "expected 2 binding slots: {strides:?}");

    // Broadcast params use reflect_struct_storage_stride: field extent without
    // std140 tail-padding.  Params { float x; float y } = 2 × 4 = 8 bytes.
    assert_eq!(
        strides[0],
        Some(8),
        "Broadcast Params {{float x; float y}} natural stride should be 8 (not cbuffer 16): {strides:?}"
    );
    assert_eq!(
        strides[1],
        Some(4),
        "Scattered<uint> element stride should be 4: {strides:?}"
    );
}

#[test]
fn stride_extraction_structured_buffer_element_uses_storage_layout() {
    use super::{ShaderTarget, SlangCompiler, SlangStage};
    use crate::types::OptimizationLevel;

    let compiler = SlangCompiler::new().expect("Slang compiler unavailable; skipping");

    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("shaders").to_string_lossy().into_owned();

    let source = r"
        import ngpu_std;

        struct Pair { uint a; uint b; };

        [ngpu_compute]
        [numthreads(64, 1, 1)]
        void cs_main(BufRO<Pair> input, Scattered<Pair> output, ThreadId id) {
            output[id.x] = input[id.x];
        }
    ";

    let result = compiler
        .compile_with_reflection(
            source,
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[("__SPIRV__", "1")],
            &[],
            OptimizationLevel::None,
        )
        .expect("compilation failed");

    let strides = &result.reflection.binding_element_strides;
    assert_eq!(strides.len(), 2, "expected 2 binding slots: {strides:?}");
    assert_eq!(
        strides[0],
        Some(8),
        "BufRO<Pair> element stride should be 8 (not uniform 16): {strides:?}"
    );
    assert_eq!(
        strides[1],
        Some(8),
        "Scattered<Pair> element stride should be 8: {strides:?}"
    );
}

/// Nested `Interlocked<T>` cells are 4 bytes in storage. Slang Default layout
/// pads each wrapper as a uniform struct (~16B), which must not become the
/// structured-buffer element stride (ekrano `PathBbox` 24 / `BumpAllocators` 32).
#[test]
fn stride_extraction_interlocked_struct_uses_four_byte_cells() {
    use super::{ShaderTarget, SlangCompiler, SlangStage};
    use crate::types::OptimizationLevel;

    let compiler = SlangCompiler::new().expect("Slang compiler unavailable; skipping");

    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("shaders").to_string_lossy().into_owned();

    let source = r"
        import ngpu_std;

        struct AtomicPathBbox {
            Interlocked<int> x0;
            Interlocked<int> y0;
            Interlocked<int> x1;
            Interlocked<int> y1;
            uint draw_flags;
            uint trans_ix;
        };

        struct BumpAllocators {
            Interlocked<uint> failed;
            Interlocked<uint> binning;
            Interlocked<uint> ptcl;
            Interlocked<uint> tile;
            Interlocked<uint> seg_counts;
            Interlocked<uint> segments;
            Interlocked<uint> blend;
            Interlocked<uint> lines;
        };

        [ngpu_compute]
        [numthreads(64, 1, 1)]
        void cs_main(Scattered<AtomicPathBbox> path_bboxes, Scattered<BumpAllocators> bump, ThreadId id) {
            InterlockedAdd(bump[0].lines, 1);
            path_bboxes[id.x].draw_flags = 0;
        }
    ";

    let result = compiler
        .compile_with_reflection(
            source,
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[("__SPIRV__", "1")],
            &[],
            OptimizationLevel::None,
        )
        .expect("compilation failed");

    let strides = &result.reflection.binding_element_strides;
    assert_eq!(strides.len(), 2, "expected 2 binding slots: {strides:?}");
    assert_eq!(
        strides[0],
        Some(24),
        "Scattered<AtomicPathBbox> must be 6×4, not uniform-padded: {strides:?}"
    );
    assert_eq!(
        strides[1],
        Some(32),
        "Scattered<BumpAllocators> must be 8×4, not uniform-padded: {strides:?}"
    );
}

/// Nested structs deeper than the old reflection depth cap (24)
/// still get a natural storage stride: the walk is an explicit
/// stack, not recursion with a cutoff that silently fell back to
/// uniform layout.
#[test]
fn stride_extraction_deeply_nested_struct() {
    use super::{ShaderTarget, SlangCompiler, SlangStage};
    use crate::types::OptimizationLevel;

    let compiler = SlangCompiler::new().expect("Slang compiler unavailable; skipping");
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("shaders").to_string_lossy().into_owned();

    // Level0 = { Interlocked<uint> } (4 bytes); each LevelN adds one
    // more Interlocked cell around Level(N-1), so Level31 is 32
    // cells = 128 bytes at nesting depth 32.
    let mut source = String::from("import ngpu_std;\nstruct Level0 { Interlocked<uint> v; };\n");
    for level in 1..32 {
        use std::fmt::Write as _;
        let _ = writeln!(
            source,
            "struct Level{level} {{ Level{} inner; Interlocked<uint> v; }};",
            level - 1
        );
    }
    source.push_str(
        "[ngpu_compute]\n[numthreads(64, 1, 1)]\n\
         void cs_main(Scattered<Level31> data, ThreadId id) { InterlockedAdd(data[0].v, 1); }\n",
    );

    let result = compiler
        .compile_with_reflection(
            &source,
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[("__SPIRV__", "1")],
            &[],
            OptimizationLevel::None,
        )
        .expect("compilation failed");

    let strides = &result.reflection.binding_element_strides;
    assert_eq!(strides.len(), 1, "expected 1 binding slot: {strides:?}");
    assert_eq!(
        strides[0],
        Some(128),
        "Scattered<Level31> must be 32x4 natural stride: {strides:?}"
    );
}

/// Regression: Broadcast params (plain struct without Scattered<>) must use
/// `struct_storage_stride` (natural field extent) — NOT the std140-padded
/// cbuffer size.  Before the fix, `reflect_type_size_with_category(Uniform)`
/// returned 16 for a single-float struct (cbuffer alignment), causing
/// `validate_binding_strides` to reject a correctly-created buffer with
/// `element_stride` = 4.
#[test]
fn broadcast_param_stride_matches_natural_struct_size_not_cbuffer_padded() {
    use super::{ShaderTarget, SlangCompiler, SlangStage};
    use crate::types::OptimizationLevel;

    let compiler = SlangCompiler::new().expect("Slang compiler unavailable; skipping");

    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("shaders").to_string_lossy().into_owned();

    // SimParams { float deltaTime; } — natural size 4, cbuffer-padded size 16.
    let source = r"
        import ngpu_std;

        struct SimParams { float deltaTime; };

        [ngpu_compute]
        [numthreads(64, 1, 1)]
        void cs_main(Scattered<uint> data, SimParams params, ThreadId id) {
            data[id.x] = uint(params.deltaTime);
        }
    ";

    let result = compiler
        .compile_with_reflection(
            source,
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[("__SPIRV__", "1")],
            &[],
            OptimizationLevel::None,
        )
        .expect("compilation failed");

    let strides = &result.reflection.binding_element_strides;
    assert_eq!(strides.len(), 2, "expected 2 binding slots: {strides:?}");
    assert_eq!(
        strides[0],
        Some(4),
        "Scattered<uint> element stride should be 4: {strides:?}"
    );
    // This was the bug: cbuffer-padded layout returned 16 here, causing
    // validate_binding_strides to fail for a correctly-created buffer.
    assert_eq!(
        strides[1],
        Some(4),
        "Broadcast SimParams{{float deltaTime}} natural stride should be 4, not cbuffer 16: {strides:?}"
    );
}

/// Multi-field Broadcast struct: stride must be the sum of fields, not
/// the std140 whole-struct size.  `Params { float x; float y; }` = 8 bytes
/// naturally; std140 would pad to 16.
#[test]
fn broadcast_two_float_struct_stride_is_eight_not_sixteen() {
    use super::{ShaderTarget, SlangCompiler, SlangStage};
    use crate::types::OptimizationLevel;

    let compiler = SlangCompiler::new().expect("Slang compiler unavailable; skipping");

    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("shaders").to_string_lossy().into_owned();

    let source = r"
        import ngpu_std;

        struct Params { float x; float y; };

        [ngpu_compute]
        [numthreads(64, 1, 1)]
        void cs_main(Params cfg, Scattered<uint> data, ThreadId id) {
            data[id.x] = uint(cfg.x + cfg.y);
        }
    ";

    let result = compiler
        .compile_with_reflection(
            source,
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[("__SPIRV__", "1")],
            &[],
            OptimizationLevel::None,
        )
        .expect("compilation failed");

    let strides = &result.reflection.binding_element_strides;
    assert_eq!(strides.len(), 2, "expected 2 binding slots: {strides:?}");
    assert_eq!(
        strides[0],
        Some(8),
        "Broadcast Params{{float x; float y}} natural stride = 8: {strides:?}"
    );
    assert_eq!(strides[1], Some(4), "Scattered<uint> = 4: {strides:?}");
}

/// Validate that `validate_binding_strides` correctly catches a stride
/// mismatch (expected vs actual) and passes when they agree.
#[test]
fn validate_binding_strides_passes_and_fails_correctly() {
    use crate::backend::validate_binding_strides;

    // Matching strides — must pass.
    let actual = vec![Some(16u32), Some(4u32)];
    let expected = vec![Some(16u32), Some(4u32)];
    assert!(validate_binding_strides(&actual, &expected, "test").is_ok());

    // Slot 1 mismatch: 16 expected, 4 actual — must fail with the slot number.
    let actual_bad = vec![Some(16u32), Some(4u32)];
    let expected_bad = vec![Some(16u32), Some(16u32)];
    let err = validate_binding_strides(&actual_bad, &expected_bad, "myshader")
        .expect_err("should fail on mismatch");
    let msg = err.to_string();
    assert!(msg.contains("slot 1"), "error should name the slot: {msg}");
    assert!(
        msg.contains("myshader"),
        "error should name the shader: {msg}"
    );
}
