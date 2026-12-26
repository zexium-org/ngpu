use super::entry_transform::scalar_specialization_macro;
use super::native::{transform_virtual_main, validate_entry_user_words};
use crate::error::NgpuError;

#[test]
fn entry_scalar_overflow_is_validation_error_for_every_stage() {
    let scalars = |count: usize| {
        (0..count)
            .map(|i| format!("uint w{i}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    // Exactly the user-word limit records cleanly; one more would
    // generate a macro defaulting to the nonexistent `_uw8`.
    let at_limit = format!(
        "[ngpu_compute]\n[numthreads(1, 1, 1)]\nvoid cs_main({}) {{}}",
        scalars(crate::backend::shared::MAX_USER_SLOTS)
    );
    assert!(validate_entry_user_words(&at_limit).is_ok());

    let over = scalars(crate::backend::shared::MAX_USER_SLOTS + 1);
    let mut sources = vec![
        format!("[ngpu_compute]\n[numthreads(1, 1, 1)]\nvoid cs_main({over}) {{}}"),
        format!("[ngpu_raygen]\nvoid rgen_main({over}) {{}}"),
        format!("[ngpu_miss]\nvoid rmiss_main({over}) {{}}"),
        format!("[ngpu_closesthit]\nvoid rchit_main({over}) {{}}"),
        format!("[ngpu_anyhit]\nvoid rahit_main({over}) {{}}"),
        format!("[ngpu_intersection]\nvoid rint_main({over}) {{}}"),
        format!("[ngpu_mesh]\n[numthreads(1, 1, 1)]\nvoid mesh_main({over}) {{}}"),
        format!("[ngpu_amplification]\n[numthreads(1, 1, 1)]\nvoid amp_main({over}) {{}}"),
        // Conditional blocks count their wider branch.
        format!(
            "[ngpu_compute]\n[numthreads(1, 1, 1)]\nvoid cs_main(\n#ifdef WIDE\n{over}\n#else\nuint w0\n#endif\n) {{}}"
        ),
    ];
    #[cfg(feature = "graphics")]
    {
        sources.push(format!("[ngpu_vertex]\nvoid vs_main({over}) {{}}"));
        sources.push(format!("[ngpu_fragment]\nvoid fs_main({over}) {{}}"));
    }
    for source in &sources {
        let error =
            validate_entry_user_words(source).expect_err("scalar overflow must be rejected");
        assert!(
            matches!(&error, NgpuError::Validation(message)
                if message.contains("uses 9 user words")),
            "unexpected error for {source:?}: {error}"
        );
    }
    // Entries own their user words independently.
    let two_entries = format!(
        "[ngpu_compute]\n[numthreads(1, 1, 1)]\nvoid first({}) {{}}\n\
         [ngpu_compute]\n[numthreads(1, 1, 1)]\nvoid second({}) {{}}",
        scalars(crate::backend::shared::MAX_USER_SLOTS),
        scalars(crate::backend::shared::MAX_USER_SLOTS)
    );
    assert!(validate_entry_user_words(&two_entries).is_ok());
}

#[test]
fn scalar_specialization_macro_name_sanitizes_the_entry() {
    assert_eq!(
        scalar_specialization_macro("cs_main", 0),
        "_NGPU_SPEC_CS_MAIN_UW0"
    );
    assert_eq!(
        scalar_specialization_macro("Tint2", 7),
        "_NGPU_SPEC_TINT2_UW7"
    );
}

#[cfg(feature = "graphics")]
#[test]
fn vertex_transform() {
    let src = r"import ngpu_std;

[ngpu_vertex]
VSOutput vs_main(Scattered<QuadInstance> instances, VertexId vid, InstanceId iid) {
QuadInstance inst = instances[iid.value];
VSOutput out;
return out;
}
";
    let result = transform_virtual_main(src);
    assert!(
        result.contains("[shader(\"vertex\")]"),
        "Missing vertex attr"
    );
    assert!(result.contains("SV_VertexID"), "Missing SV_VertexID");
    assert!(result.contains("SV_InstanceID"), "Missing SV_InstanceID");
    assert!(result.contains("_ngpu_user_vs_main"), "Missing renamed fn");
}

#[cfg(feature = "graphics")]
#[test]
fn fragment_transform_removes_return_semantic() {
    let src = r"import ngpu_std;

[ngpu_fragment]
float4 fs_main(Broadcast<MyUniforms> uniforms, VaryingInput input) : SV_Target {
return float4(1, 0, 0, 1);
}
";
    let result = transform_virtual_main(src);
    assert!(
        result.contains("[shader(\"fragment\")]"),
        "Missing fragment attr"
    );
    assert!(
        result.contains(": SV_Target"),
        "Wrapper must keep SV_Target"
    );
    // The user function body should no longer have : SV_Target.
    let user_fn_idx = result.find("_ngpu_user_fs_main(").unwrap();
    let (_, after_wrapper) = result.split_at(user_fn_idx);
    // user fn declaration should not have : SV_Target.
    let decl_line = after_wrapper.lines().next().unwrap_or("");
    assert!(
        !decl_line.contains(": SV_Target"),
        "User fn should not have SV_Target"
    );
}

#[cfg(feature = "graphics")]
#[test]
fn multiple_entries_same_file() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(Scattered<uint> data, ThreadId id) { data[id.x] = 0; }

[ngpu_vertex]
VSOutput vs_main(Scattered<float4> verts, VertexId vid) {
VSOutput o; return o;
}
";
    let result = transform_virtual_main(src);
    assert!(result.contains("[shader(\"compute\")]"), "Missing compute");
    assert!(result.contains("[shader(\"vertex\")]"), "Missing vertex");
    assert!(result.contains("_ngpu_user_cs_main"), "Missing cs rename");
    assert!(result.contains("_ngpu_user_vs_main"), "Missing vs rename");
    let ngpu_count =
        result.matches("[ngpu_compute]").count() + result.matches("[ngpu_vertex]").count();
    assert_eq!(ngpu_count, 0, "All [ngpu_*] attrs should be removed");
}

#[cfg(feature = "graphics")]
#[test]
fn passthrough_param_kept() {
    let src = r"import ngpu_std;

[ngpu_fragment]
float4 fs_main(Broadcast<Uniforms> u, VaryingInput input) : SV_Target {
return float4(1,0,0,1);
}
";
    let result = transform_virtual_main(src);
    // VaryingInput should appear in the generated signature.
    assert!(
        result.contains("VaryingInput _pt0"),
        "Pass-through param missing"
    );
}

#[test]
fn ifdef_in_param_list() {
    // Simulates a shader like fine.slang where an #ifdef block lives inside
    // the parameter list (MSAA vs non-MSAA extra params).
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(4, 16, 1)]
void cs_main(BufRO<uint> config,
#ifdef msaa
         BufRO<uint> mask_lut, DirectSpatial<float4> out_tex,
#else
         DirectSpatial<float4> out_tex,
#endif
         ThreadId tid) {
}
";
    let result = transform_virtual_main(src);

    // Wrapper must be present.
    assert!(
        result.contains("[shader(\"compute\")]"),
        "Missing compute attr"
    );
    assert!(
        result.contains("[numthreads(4, 16, 1)]"),
        "Missing numthreads"
    );

    // Fixed user/routing words always present; resources use the frame table.
    assert!(
        !result.contains("uniform uint _bw0"),
        "obsolete bindless push word"
    );
    assert!(result.contains("uniform uint _uw0"), "Missing _uw0");

    // Generated signature must contain the conditional block.
    assert!(result.contains("#ifdef msaa"), "Missing #ifdef msaa in sig");
    assert!(result.contains("#else"), "Missing #else in sig");
    assert!(result.contains("#endif"), "Missing #endif in sig");

    // Both branches must appear in the wrapper (before preprocessing).
    assert!(
        result.contains("mask_lut"),
        "Missing mask_lut (msaa branch)"
    );
    assert!(result.contains("out_tex"), "Missing out_tex");

    // ThreadId SV param must follow.
    assert!(
        result.contains("SV_DispatchThreadID"),
        "Missing SV_DispatchThreadID"
    );

    // The user function must be renamed.
    assert!(
        result.contains("_ngpu_user_cs_main"),
        "Missing renamed user fn"
    );

    // The [ngpu_compute] attribute must be stripped.
    assert!(
        !result.contains("[ngpu_compute]"),
        "[ngpu_compute] not removed"
    );

    // #line 1 directive must appear between the generated wrapper and user source.
    assert!(result.contains("#line 1"), "Missing #line 1 directive");
}

#[test]
fn line_directive_resets_between_wrapper_and_user_source() {
    // The #line 1 directive must appear *after* the generated wrapper block and
    // *before* the user's code so compiler diagnostics land on the right lines.
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(Scattered<uint> data, ThreadId id) {
data[id.x] = 0;
}
";
    let result = transform_virtual_main(src);
    let wrapper_end = result.find("_ngpu_user_cs_main(").unwrap();
    // wrapper body should precede the #line directive
    let line1_pos = result.find("#line 1").unwrap();
    assert!(
        wrapper_end < line1_pos,
        "#line 1 must come after the generated wrapper function"
    );
    // User source (the function definition) must follow the #line directive
    let user_src_pos = result.rfind("void _ngpu_user_cs_main(").unwrap();
    assert!(
        line1_pos < user_src_pos,
        "#line 1 must come before the user function definition"
    );
}

/// Stripping `[ngpu_compute]` / `[numthreads]` must not shift the user's lines: after
/// `#line 1`, every user statement has to sit on its original line number so Slang
/// diagnostics and the bounds analysis point at the right place.
#[test]
fn stripped_attributes_preserve_user_line_numbers() {
    let src = r"import ngpu_std;
groupshared uint scratch[64];

[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(Scattered<uint> data, ThreadId id) {
scratch[id.x] = 0;
data[id.x] = scratch[id.x ^ 1];
}
";
    let result = transform_virtual_main(src);
    let user_part = result.split("#line 1\n").nth(1).expect("#line 1 directive");
    let line_of = |text: &str, needle: &str| {
        text.lines()
            .position(|l| l.contains(needle))
            .unwrap_or_else(|| panic!("`{needle}` not found"))
            + 1
    };
    for needle in [
        "groupshared uint scratch",
        "scratch[id.x] = 0;",
        "data[id.x] = scratch",
    ] {
        assert_eq!(
            line_of(user_part, needle),
            line_of(src, needle),
            "line of `{needle}`"
        );
    }
    assert_eq!(
        line_of(user_part, "void _ngpu_user_cs_main("),
        line_of(src, "void cs_main("),
        "entry point line"
    );
}

#[cfg(feature = "graphics")]
#[test]
fn fragment_with_is_front_face() {
    let src = r"import ngpu_std;

[ngpu_fragment]
float4 fs_main(IsFrontFace front) : SV_Target {
return front.value ? float4(1,0,0,1) : float4(0,0,1,1);
}
";
    let result = transform_virtual_main(src);
    assert!(
        result.contains("[shader(\"fragment\")]"),
        "Missing fragment attr"
    );
    assert!(result.contains("SV_IsFrontFace"), "Missing SV_IsFrontFace");
    assert!(
        result.contains("IsFrontFace front"),
        "User fn must receive IsFrontFace"
    );
    assert!(
        !result.contains("[ngpu_fragment]"),
        "[ngpu_fragment] not removed"
    );
}

#[test]
fn compute_bare_struct_becomes_broadcast() {
    // A plain struct type in a compute shader becomes a broadcast (constant buffer).
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(TimeUniforms cfg, Scattered<uint> data, ThreadId id) {
data[id.x] = data[id.x] + cfg.base;
}
";
    let result = transform_virtual_main(src);
    assert!(
        result.contains("[shader(\"compute\")]"),
        "Missing compute attr"
    );
    // cfg resolves frame-table slot 0.
    assert!(
        result.contains(
            "TimeUniforms cfg = ngpu_broadcast<TimeUniforms>(ngpu_frame_table_index(_rs0, 0u, _rs1, _rs2))"
        ),
        "Missing broadcast init"
    );
    // data resolves frame-table slot 1.
    assert!(
        result
            .contains("Scattered<uint> data = ngpu_scattered<uint>(ngpu_frame_table_index(_rs0, 1u, _rs1, _rs2))"),
        "Missing resource init"
    );
}

#[cfg(feature = "graphics")]
#[test]
fn fragment_bare_struct_is_broadcast_not_passthrough() {
    // In a fragment shader with a resource struct and a varying, the struct
    // (non-last) becomes broadcast; the varying (last) stays PassThrough.
    let src = r"import ngpu_std;

[ngpu_fragment]
float4 fs_main(TimeUniforms cfg, FullscreenVarying input) : SV_Target {
return float4(cfg.time, 0.0, 0.0, 1.0);
}
";
    let result = transform_virtual_main(src);
    // cfg becomes broadcast (bindless slot 0).
    assert!(
        result.contains(
            "TimeUniforms cfg = ngpu_broadcast<TimeUniforms>(ngpu_frame_table_index(_rs0, 0u, _rs1, _rs2))"
        ),
        "Missing broadcast init"
    );
    // input is the stage varying (PassThrough) — no bindless slot for it.
    assert!(
        result.contains("FullscreenVarying _pt0"),
        "Missing passthrough param"
    );
}

#[cfg(feature = "graphics")]
#[test]
fn vertex_shader_last_struct_is_passthrough() {
    // In a vertex shader, the last unknown struct is the vertex input (PassThrough).
    let src = r"import ngpu_std;

[ngpu_vertex]
VSOutput vs_main(TimeUniforms cfg, VIn input) {
VSOutput o;
return o;
}
";
    let result = transform_virtual_main(src);
    // cfg resolves frame-table slot 0.
    assert!(
        result.contains(
            "TimeUniforms cfg = ngpu_broadcast<TimeUniforms>(ngpu_frame_table_index(_rs0, 0u, _rs1, _rs2))"
        ),
        "Missing broadcast init"
    );
    // VIn input → passthrough (vertex attribute struct).
    assert!(
        result.contains("VIn _pt0"),
        "Missing passthrough vertex input"
    );
    assert!(
        !result.contains("ngpu_broadcast<VIn>"),
        "VIn must not be broadcast"
    );
}
