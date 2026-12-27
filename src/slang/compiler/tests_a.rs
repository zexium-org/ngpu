use super::builtin_type_stride;

#[test]
fn scalar_types() {
    assert_eq!(builtin_type_stride("uint"), Some(4));
    assert_eq!(builtin_type_stride("int"), Some(4));
    assert_eq!(builtin_type_stride("float"), Some(4));
    assert_eq!(builtin_type_stride("half"), Some(2));
    assert_eq!(builtin_type_stride("double"), Some(8));
}

#[test]
fn vector_types() {
    assert_eq!(builtin_type_stride("float2"), Some(8));
    assert_eq!(builtin_type_stride("float3"), Some(12));
    assert_eq!(builtin_type_stride("float4"), Some(16));
    assert_eq!(builtin_type_stride("uint4"), Some(16));
}

#[test]
fn matrix_types() {
    assert_eq!(builtin_type_stride("float4x4"), Some(64));
}

#[test]
fn user_struct_returns_none() {
    assert_eq!(builtin_type_stride("MyStruct"), None);
    assert_eq!(builtin_type_stride("Particle"), None);
}

#[test]
fn dispatch_shape_stride() {
    assert_eq!(builtin_type_stride("DispatchShape"), Some(12));
}

use super::{StructFieldLayout, StructLayout};

fn two_float_layout() -> StructLayout {
    StructLayout {
        name: "S".into(),
        size: 8,
        alignment: 4,
        fields: vec![
            StructFieldLayout {
                name: "a".into(),
                offset: 0,
                size: 4,
                type_name: "float".into(),
            },
            StructFieldLayout {
                name: "b".into(),
                offset: 4,
                size: 4,
                type_name: "float".into(),
            },
        ],
    }
}

/// Slang CB layout: total size padded to 16 with one `float` field (GPU tail padding).
fn layout_time_only_cb_padded() -> StructLayout {
    StructLayout {
        name: "TimeUniforms".into(),
        size: 16,
        alignment: 16,
        fields: vec![StructFieldLayout {
            name: "time".into(),
            offset: 0,
            size: 4,
            type_name: "float".into(),
        }],
    }
}

#[test]
fn validate_cb_padded_single_field_passes() {
    let slang = layout_time_only_cb_padded();
    let rust_fields = [("time", 0usize, 4usize)];
    slang
        .validate(4, &rust_fields)
        .expect("Rust 4-byte struct should cover Slang data extent");
}

#[test]
fn validate_shader_field_missing_from_rust_errors() {
    let slang = StructLayout {
        name: "U".into(),
        size: 8,
        alignment: 4,
        fields: vec![
            StructFieldLayout {
                name: "time".into(),
                offset: 0,
                size: 4,
                type_name: "float".into(),
            },
            StructFieldLayout {
                name: "brightness".into(),
                offset: 4,
                size: 4,
                type_name: "float".into(),
            },
        ],
    };
    let rust_fields = [("time", 0usize, 4usize)];
    let err = slang.validate(4, &rust_fields).unwrap_err();
    let s = err.to_string();
    assert!(
        s.contains("brightness") && s.contains("missing"),
        "expected missing-field error, got: {s}"
    );
}

#[test]
fn validate_rust_too_small_for_data_extent_errors() {
    let slang = layout_time_only_cb_padded();
    let rust_fields = [("time", 0usize, 4usize)];
    let err = slang.validate(2, &rust_fields).unwrap_err();
    assert!(
        err.to_string()
            .contains("smaller than the shader's data extent"),
        "{err}"
    );
}

#[test]
fn validate_extra_rust_field_without_underscore_passes() {
    let slang = layout_time_only_cb_padded();
    let rust_fields = [("time", 0usize, 4usize), ("brightness", 4usize, 4usize)];
    slang
        .validate(8, &rust_fields)
        .expect("extra Rust field is not an error");
}

#[test]
fn validate_extra_rust_field_with_underscore_passes() {
    let slang = layout_time_only_cb_padded();
    let rust_fields = [("time", 0usize, 4usize), ("_pad0", 4usize, 4usize)];
    slang
        .validate(8, &rust_fields)
        .expect("_prefixed extra field is silent");
}

#[test]
fn validate_ok_when_matching() {
    two_float_layout()
        .validate(8, &[("a", 0, 4), ("b", 4, 4)])
        .unwrap();
}

#[test]
fn validate_does_not_require_rust_struct_to_match_slang_cb_padding() {
    // Slang total `size` can be 16 due to cbuffer rules; Rust only needs to cover data bytes.
    let mut layout = two_float_layout();
    layout.size = 16;
    layout
        .validate(8, &[("a", 0, 4), ("b", 4, 4)])
        .expect("Slang padded size must not force Rust to pad");
}

#[test]
fn validate_err_on_field_count_mismatch() {
    let err = two_float_layout()
        .validate(8, &[("a", 0, 4)])
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("`b`") && err.contains("missing"),
        "expected shader field b missing in Rust: {err}"
    );
}

#[test]
fn validate_allows_extra_rust_fields_not_in_shader() {
    two_float_layout()
        .validate(12, &[("a", 0, 4), ("b", 4, 4), ("c", 8, 4)])
        .expect("extra Rust-only field should not fail validation");
}

#[test]
fn validate_err_on_field_offset_mismatch() {
    let err = two_float_layout()
        .validate(8, &[("a", 0, 4), ("b", 0, 4)])
        .unwrap_err()
        .to_string();
    assert!(err.contains("offset"), "expected offset mismatch: {err}");
    assert!(err.contains("`b`"), "expected field name b: {err}");
}

#[test]
fn validate_err_on_field_size_mismatch() {
    let err = two_float_layout()
        .validate(8, &[("a", 0, 8), ("b", 4, 4)])
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("size") && err.contains("`a`"),
        "expected field size mismatch for a: {err}"
    );
}

#[test]
fn validate_err_on_field_name_mismatch() {
    let err = two_float_layout()
        .validate(8, &[("x", 0, 4), ("b", 4, 4)])
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("`a`") && err.contains("missing"),
        "expected shader field `a` missing from Rust (got `x` instead): {err}"
    );
}

#[test]
fn validate_reports_multiple_errors() {
    // Only `a` in Rust, wrong offset — missing `b` and offset error for `a`.
    let err = two_float_layout()
        .validate(8, &[("a", 4, 4)])
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("offset") && err.contains("`a`"),
        "expected offset error for a: {err}"
    );
    assert!(
        err.contains("`b`") && err.contains("missing"),
        "expected missing b: {err}"
    );
}

#[test]
fn layout_check_macro_generates_correct_const() {
    #[repr(C)]
    struct TestStruct {
        pos: [f32; 2],
        color: [f32; 4],
    }
    crate::layout_check!(TestStruct {
        pos: [f32; 2],
        color: [f32; 4]
    });

    let check = TestStruct::LAYOUT_CHECK;
    assert_eq!(check.type_name, "TestStruct");
    assert_eq!(check.rust_size, std::mem::size_of::<TestStruct>());
    assert_eq!(check.rust_fields.len(), 2);

    let (name, offset, size) = check.rust_fields[0];
    assert_eq!(name, "pos");
    assert_eq!(offset, 0);
    assert_eq!(size, std::mem::size_of::<[f32; 2]>());

    let (name, offset, size) = check.rust_fields[1];
    assert_eq!(name, "color");
    assert_eq!(offset, std::mem::size_of::<[f32; 2]>());
    assert_eq!(size, std::mem::size_of::<[f32; 4]>());
}

#[test]
fn gpu_struct_generates_portable_field_metadata() {
    crate::gpu_struct! {
        struct GeneratedVertex {
            pos: [f32; 3],
            uv: [f32; 2],
            light: u32,
        }
    }

    let ty = GeneratedVertex::GPU_TYPE;
    assert_eq!(ty.type_name, "GeneratedVertex");
    assert_eq!(ty.rust_size, 24);
    assert_eq!(ty.fields.len(), 3);
    assert_eq!(ty.fields[0].offset, 0);
    assert_eq!(ty.fields[0].ty, crate::slang::GpuFieldType::F32x3);
    assert_eq!(ty.fields[1].offset, 12);
    assert_eq!(ty.fields[1].ty, crate::slang::GpuFieldType::F32x2);
    assert_eq!(ty.fields[2].offset, 20);
    assert_eq!(ty.fields[2].ty, crate::slang::GpuFieldType::U32);
}

#[test]
fn layout_check_validates_against_matching_slang_layout() {
    #[repr(C)]
    struct Uniforms {
        x: f32,
        y: f32,
    }
    crate::layout_check!(Uniforms { x: f32, y: f32 });

    let slang = StructLayout {
        name: "Uniforms".into(),
        size: 8,
        alignment: 4,
        fields: vec![
            StructFieldLayout {
                name: "x".into(),
                offset: 0,
                size: 4,
                type_name: "float".into(),
            },
            StructFieldLayout {
                name: "y".into(),
                offset: 4,
                size: 4,
                type_name: "float".into(),
            },
        ],
    };

    let check = Uniforms::LAYOUT_CHECK;
    slang.validate(check.rust_size, check.rust_fields).unwrap();
}

#[test]
fn layout_check_detects_mismatch_against_slang_layout() {
    #[repr(C)]
    struct Uniforms {
        x: f32,
        y: f32,
    }
    crate::layout_check!(Uniforms { x: f32, y: f32 });

    let slang_with_wrong_offset = StructLayout {
        name: "Uniforms".into(),
        size: 8,
        alignment: 4,
        fields: vec![
            StructFieldLayout {
                name: "x".into(),
                offset: 0,
                size: 4,
                type_name: "float".into(),
            },
            StructFieldLayout {
                name: "y".into(),
                offset: 8,
                size: 4,
                type_name: "float".into(),
            },
        ],
    };

    let check = Uniforms::LAYOUT_CHECK;
    let err = slang_with_wrong_offset
        .validate(check.rust_size, check.rust_fields)
        .unwrap_err()
        .to_string();
    assert!(err.contains("offset"), "expected offset mismatch: {err}");
    assert!(err.contains("`y`"), "expected field y: {err}");
}
