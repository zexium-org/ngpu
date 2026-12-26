use super::entry_transform::parse_numthreads;
use super::native::transform_virtual_main;
use super::params::{classify_type, parse_params};
use super::types::{ParamKind, SvKind};

#[test]
fn classify_resource_types() {
    assert_eq!(classify_type("Scattered<uint>"), ParamKind::Resource);
    assert_eq!(classify_type("Scattered<MyStruct>"), ParamKind::Resource);
    assert_eq!(classify_type("BufRO<float4>"), ParamKind::Resource);
    assert_eq!(classify_type("Interpolated<float4>"), ParamKind::Resource);
    assert_eq!(classify_type("DirectSpatial<float4>"), ParamKind::Resource);
    assert_eq!(classify_type("ByteAddress"), ParamKind::Resource);
    assert_eq!(classify_type("Filter"), ParamKind::Resource);
}

#[test]
fn classify_broadcast_types() {
    // Unrecognised struct types → PassThrough at classify_type level;
    // reclassify_passthrough upgrades them to Broadcast based on stage context.
    assert_eq!(classify_type("SceneUniforms"), ParamKind::PassThrough);
    assert_eq!(classify_type("TimeUniforms"), ParamKind::PassThrough);
    assert_eq!(classify_type("MyCustomParams"), ParamKind::PassThrough);
}

#[test]
fn classify_sv_types() {
    assert_eq!(
        classify_type("ThreadId"),
        ParamKind::SystemValue(SvKind::DispatchThreadId)
    );
    assert_eq!(
        classify_type("GroupThreadId"),
        ParamKind::SystemValue(SvKind::GroupThreadId)
    );
    assert_eq!(
        classify_type("GroupId"),
        ParamKind::SystemValue(SvKind::GroupId)
    );
    assert_eq!(
        classify_type("VertexId"),
        ParamKind::SystemValue(SvKind::VertexId)
    );
    assert_eq!(
        classify_type("InstanceId"),
        ParamKind::SystemValue(SvKind::InstanceId)
    );
    assert_eq!(
        classify_type("IsFrontFace"),
        ParamKind::SystemValue(SvKind::IsFrontFace)
    );
    assert_eq!(
        classify_type("DispatchRaysIndex"),
        ParamKind::SystemValue(SvKind::DispatchRaysIndex)
    );
}

#[test]
fn ngpu_raygen_miss_chit_wrappers() {
    let src = r"
import ngpu_std;
struct HitPayload { uint hit; }

[ngpu_raygen]
void rgen_main(Accel scene, Scattered<uint> hits, DispatchRaysIndex idx) {
RayDesc ray;
ray.Origin = float3(0, 0, -2);
ray.TMin = 0.001;
ray.Direction = float3(0, 0, 1);
ray.TMax = 100;
HitPayload p;
TraceRay(scene, RAY_FLAG_FORCE_OPAQUE, 0xFF, 0, 0, 0, ray, p);
hits[idx.x] = p.hit;
}

[ngpu_miss]
void rmiss_main(inout HitPayload p) { p.hit = 0; }

[ngpu_closesthit]
void rchit_main(inout HitPayload p) { p.hit = 1; }
";
    let out = transform_virtual_main(src);
    assert!(out.contains(r#"[shader("raygeneration")]"#), "{out}");
    assert!(out.contains(r#"[shader("miss")]"#), "{out}");
    assert!(out.contains(r#"[shader("closesthit")]"#), "{out}");
    assert!(out.contains("ngpu_accel"), "{out}");
    assert!(out.contains("ngpu_dispatch_rays_index()"), "{out}");
    assert!(out.contains("inout HitPayload"), "{out}");
    assert!(
        out.contains("BuiltInTriangleIntersectionAttributes"),
        "{out}"
    );
    assert!(!out.contains("[ngpu_raygen]"), "{out}");
    assert!(out.contains("ngpu_rt_push._rs0"), "{out}");
}

#[test]
fn ngpu_mesh_wrapper_keeps_vertices_indices() {
    let src = r#"
import ngpu_std;
struct MeshOutput { float4 pos : SV_Position; float4 color : COLOR; };

[ngpu_mesh]
[numthreads(1, 1, 1)]
[outputtopology("triangle")]
void mesh_main(out vertices MeshOutput verts[3], out indices uint3 tris[1]) {
SetMeshOutputCounts(3, 1);
verts[0].pos = float4(-1, -1, 0, 1);
verts[1].pos = float4(3, -1, 0, 1);
verts[2].pos = float4(-1, 3, 0, 1);
tris[0] = uint3(0, 1, 2);
}

[ngpu_fragment]
float4 fs_main() : SV_Target { return float4(1, 0, 0, 1); }
"#;
    let out = transform_virtual_main(src);
    assert!(out.contains(r#"[shader("mesh")]"#), "{out}");
    assert!(out.contains(r#"[outputtopology("triangle")]"#), "{out}");
    assert!(out.contains("out vertices MeshOutput verts[3]"), "{out}");
    assert!(out.contains("out indices uint3 tris[1]"), "{out}");
    assert!(out.contains("void mesh_main("), "{out}");
    assert!(out.contains("ngpu_mesh(verts, tris)"), "{out}");
    assert!(out.contains("void ngpu_mesh("), "{out}");
    assert!(out.contains("[ForceInline]"), "{out}");
    assert!(out.contains("[numthreads(1, 1, 1)]"), "{out}");
    assert!(!out.contains("[ngpu_mesh]"), "{out}");
}

#[test]
fn classify_scalar_types() {
    assert_eq!(classify_type("uint"), ParamKind::Scalar);
    assert_eq!(classify_type("float"), ParamKind::Scalar);
    assert_eq!(classify_type("int"), ParamKind::Scalar);
    assert_eq!(classify_type("bool"), ParamKind::Scalar);
    assert_eq!(classify_type("uint3"), ParamKind::Scalar);
    assert_eq!(classify_type("float4"), ParamKind::Scalar);
}

#[test]
fn classify_passthrough_types() {
    assert_eq!(classify_type("VaryingInput"), ParamKind::PassThrough);
    assert_eq!(classify_type("VSOutput"), ParamKind::PassThrough);
    assert_eq!(classify_type("StaticVertexIn"), ParamKind::PassThrough);
}

// -----------------------------------------------------------------------
// parse_params tests
// -----------------------------------------------------------------------

#[test]
fn parse_single_scattered_param() {
    let params = parse_params("Scattered<uint> data");
    assert_eq!(params.len(), 1);
    assert_eq!(params[0].name, "data");
    assert_eq!(params[0].ty, "Scattered<uint>");
    assert_eq!(params[0].kind, ParamKind::Resource);
}

#[test]
fn parse_thread_id_param() {
    let params = parse_params("ThreadId id");
    assert_eq!(params.len(), 1);
    assert_eq!(params[0].name, "id");
    assert_eq!(
        params[0].kind,
        ParamKind::SystemValue(SvKind::DispatchThreadId)
    );
}

#[test]
fn parse_multiple_params() {
    // parse_params alone does not run reclassify_passthrough, so MyUniforms → PassThrough.
    // The full transform pipeline upgrades it to Broadcast.
    let params = parse_params("Scattered<uint> data, MyUniforms cfg, ThreadId id, uint scale");
    assert_eq!(params.len(), 4);
    assert_eq!(params[0].kind, ParamKind::Resource);
    assert_eq!(params[1].kind, ParamKind::PassThrough); // promoted to Broadcast by reclassify
    assert_eq!(
        params[2].kind,
        ParamKind::SystemValue(SvKind::DispatchThreadId)
    );
    assert_eq!(params[3].kind, ParamKind::Scalar);
    assert_eq!(params[3].name, "scale");
}

#[test]
fn parse_params_with_nested_generics() {
    // BufRO<float4> — outer generic with inner type containing no commas
    let params = parse_params("BufRO<float4> buf, Scattered<MyStruct> data");
    assert_eq!(params.len(), 2);
    assert_eq!(params[0].kind, ParamKind::Resource);
    assert_eq!(params[1].kind, ParamKind::Resource);
}

#[test]
fn parse_passthrough_param() {
    let params = parse_params("VaryingInput input");
    assert_eq!(params.len(), 1);
    assert_eq!(params[0].kind, ParamKind::PassThrough);
    assert_eq!(params[0].name, "input");
}

#[test]
fn parse_empty_params() {
    let params = parse_params("");
    assert!(params.is_empty());
}

#[test]
fn parse_params_strips_inline_comments() {
    let input = "BufRO<FilterUniform> uniforms_buf,\n\
                  Interpolated<float4> src_sampled, // SRV slot: hardware-sampled reads\n\
                  DirectSpatial<float4> src,        // UAV slot\n\
                  DirectSpatial<float4> dst,\n\
                  Filter linear_clamp,              // linear sampler\n\
                  ThreadId gid";
    let params = parse_params(input);
    assert_eq!(params.len(), 6, "expected 6 params, got: {params:?}");
    assert_eq!(params[0].ty, "BufRO<FilterUniform>");
    assert_eq!(params[0].name, "uniforms_buf");
    assert_eq!(params[1].ty, "Interpolated<float4>");
    assert_eq!(params[1].name, "src_sampled");
    assert_eq!(params[2].ty, "DirectSpatial<float4>");
    assert_eq!(params[2].name, "src");
    assert_eq!(params[4].ty, "Filter");
    assert_eq!(params[4].name, "linear_clamp");
}

// -----------------------------------------------------------------------
// parse_numthreads tests
// -----------------------------------------------------------------------

#[test]
fn numthreads_basic() {
    assert_eq!(parse_numthreads("numthreads(64, 1, 1)"), Some((64, 1, 1)));
    assert_eq!(parse_numthreads("numthreads(8, 8, 1)"), Some((8, 8, 1)));
    assert_eq!(
        parse_numthreads("numthreads( 32 , 2 , 1 )"),
        Some((32, 2, 1))
    );
}

// -----------------------------------------------------------------------
// Full transform tests
// -----------------------------------------------------------------------

#[test]
fn no_ngpu_attrs_passthrough() {
    let src = r#"
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_main(uniform uint data_slot, uint3 id : SV_DispatchThreadID) {
StorageBuffer<uint> data = ngpu_scattered<uint>(data_slot);
data[id.x] = data[id.x] * 2;
}
"#;
    let result = transform_virtual_main(src);
    assert_eq!(result, src);
}

#[test]
fn compute_simple_transform() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(Scattered<uint> data, ThreadId id) {
data[id.x] = data[id.x] * 2;
}
";
    let result = transform_virtual_main(src);
    // Wrapper must be present.
    assert!(
        result.contains("[shader(\"compute\")]"),
        "Missing [shader(\"compute\")]"
    );
    assert!(
        result.contains("[numthreads(64, 1, 1)]"),
        "Missing [numthreads]"
    );
    // Fixed user and routing words in signature; resources use the frame table.
    assert!(
        !result.contains("uniform uint _bw0"),
        "obsolete bindless push word"
    );
    assert!(result.contains("uniform uint _rs0"), "Missing _rs0");
    assert!(result.contains("uniform uint _uw0"), "Missing _uw0");
    assert!(
        result.contains("SV_DispatchThreadID"),
        "Missing SV_DispatchThreadID"
    );
    assert!(
        result.contains("ngpu_scattered<uint>(ngpu_frame_table_index(_rs0, 0u, _rs1, _rs2))"),
        "Missing scattered init"
    );
    assert!(
        result.contains("ThreadId id = ThreadId(_sv0)"),
        "Missing SV init"
    );
    // User function must be renamed.
    assert!(
        result.contains("_ngpu_user_cs_main"),
        "Missing renamed user fn"
    );
    // [ngpu_compute] must be removed from user function.
    let ngpu_count = result.matches("[ngpu_compute]").count();
    assert_eq!(ngpu_count, 0, "[ngpu_compute] should be removed");
}

#[test]
fn compute_accel_transform() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Accel scene, Scattered<uint> hits, ThreadId id) {
hits[id.x] = 0;
}
";
    let result = transform_virtual_main(src);
    assert!(
        result.contains("ngpu_accel(ngpu_frame_table_index(_rs0, 0u, _rs1, _rs2))"),
        "Missing ngpu_accel init, got:\n{result}"
    );
    assert!(
        result.contains("ngpu_scattered<uint>(ngpu_frame_table_index(_rs0, 1u, _rs1, _rs2))"),
        "Missing scattered init after Accel"
    );
}

#[test]
fn compute_scalar_resource_slot() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(Scattered<uint> data, ThreadId id, uint base) {
data[id.x + base] = 0;
}
";
    let result = transform_virtual_main(src);
    // Bindless region: slot 0 via frame table.
    assert!(
        result.contains("ngpu_scattered<uint>(ngpu_frame_table_index(_rs0, 0u, _rs1, _rs2))"),
        "Missing scattered from frame table slot 0"
    );
    // User region: _uw0 for uint base, read through the specialization macro.
    assert!(
        result.contains("uint base = _NGPU_SPEC_CS_MAIN_UW0"),
        "Missing scalar user param"
    );
    assert!(
        result.contains("#define _NGPU_SPEC_CS_MAIN_UW0 _uw0"),
        "Missing default binding of the scalar specialization macro"
    );
    assert!(
        result.contains("_ngpu_user_cs_main(data, id, base)"),
        "Wrong call args"
    );
}

#[test]
fn scalar_specialization_macros_are_scoped_per_entry_and_slot() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(64, 1, 1)]
void first(Scattered<uint> data, ThreadId id, uint base, float scale) {
data[id.x + base] = (uint)scale;
}

[ngpu_compute]
[numthreads(64, 1, 1)]
void second(Scattered<uint> data, ThreadId id, uint base) {
data[id.x] = base;
}
";
    let result = transform_virtual_main(src);
    // Slots are per-entry, so both entries own a `_UW0` macro under their own name.
    assert!(result.contains("uint base = _NGPU_SPEC_FIRST_UW0"));
    assert!(result.contains("float scale = asfloat(_NGPU_SPEC_FIRST_UW1)"));
    assert!(result.contains("uint base = _NGPU_SPEC_SECOND_UW0"));
    assert!(!result.contains("_NGPU_SPEC_SECOND_UW1"));
    // Every macro defaults to its push-constant word, so an undefined variant
    // compiles to exactly the runtime read it replaced.
    for macro_name in [
        "_NGPU_SPEC_FIRST_UW0 _uw0",
        "_NGPU_SPEC_FIRST_UW1 _uw1",
        "_NGPU_SPEC_SECOND_UW0 _uw0",
    ] {
        assert!(
            result.contains(&format!("#define {macro_name}")),
            "missing #define {macro_name}"
        );
    }
    // The stage attribute has to stay adjacent to the function it decorates.
    assert!(!result.contains("#endif\nvoid first"));
    assert!(result.contains("#endif\n[shader(\"compute\")]"));
}
