use super::*;
use crate::types::{VertexAttribute, VertexBufferLayout, VertexFormat};
use std::collections::HashSet;

const VS_FS: &str = r"
import ngpu_std;

struct VertIn {
float3 pos : POSITION;
float2 uv  : TEXCOORD0;
};

struct Varying {
float4 position : SV_Position;
float2 uv       : TEXCOORD0;
float  extra    : TEXCOORD1;
};

[ngpu_vertex]
Varying vs_main(SceneUniforms scene, VertIn input) {
Varying o;
o.position = float4(input.pos, 1);
o.uv = input.uv;
o.extra = 1.0;
return o;
}

[ngpu_fragment]
float4 fs_main(Interpolated<float4> tex, Filter smp, Varying input) : SV_Target {
return tex.Sample(smp, input.uv);
}
";

#[test]
fn same_struct_name_links() {
    let linked = link_raster_pipeline(VS_FS, VS_FS, None).unwrap().unwrap();
    assert_eq!(linked.interface.payload_links.len(), 3);
    assert_eq!(linked.interface.resources.resources.len(), 3);
    // Fragment-first contract: tex, smp, then unique VS `scene`.
    assert_eq!(linked.interface.resources.resources[0].name, "tex");
    assert_eq!(linked.interface.resources.resources[1].name, "smp");
    assert_eq!(linked.interface.resources.resources[2].name, "scene");
    assert_eq!(linked.fs_remap.get("tex").copied(), Some(0));
    assert_eq!(linked.fs_remap.get("smp").copied(), Some(1));
    assert_eq!(linked.vs_remap.get("scene").copied(), Some(2));
    assert!(!linked.vs_remap.contains_key("tex"));
}

#[test]
fn different_struct_names_matching_semantics() {
    let vs = r"
struct VertIn { float2 pos : POSITION; };
struct VsOut { float4 position : SV_Position; float2 uv : TEXCOORD0; };
[ngpu_vertex]
VsOut vs_main(VertIn input) { VsOut o; return o; }
";
    let fs = r"
struct FsIn { float4 position : SV_Position; float2 uv : TEXCOORD0; };
[ngpu_fragment]
float4 fs_main(FsIn input) : SV_Target { return float4(input.uv, 0, 1); }
";
    let linked = link_raster_pipeline(vs, fs, None).unwrap().unwrap();
    assert_eq!(linked.interface.payload_links.len(), 2);
}

#[test]
fn producer_superset_is_ok() {
    let vs = r"
struct VertIn { float2 pos : POSITION; };
struct VsOut { float4 position : SV_Position; float2 uv : TEXCOORD0; float extra : TEXCOORD1; };
[ngpu_vertex]
VsOut vs_main(VertIn input) { VsOut o; return o; }
";
    let fs = r"
struct FsIn { float4 position : SV_Position; float2 uv : TEXCOORD0; };
[ngpu_fragment]
float4 fs_main(FsIn input) : SV_Target { return float4(1,0,0,1); }
";
    link_raster_pipeline(vs, fs, None).unwrap().unwrap();
}

#[test]
fn missing_semantic_errors() {
    let vs = r"
struct VertIn { float2 pos : POSITION; };
struct VsOut { float4 position : SV_Position; };
[ngpu_vertex]
VsOut vs_main(VertIn input) { VsOut o; return o; }
";
    let fs = r"
struct FsIn { float4 position : SV_Position; float2 uv : TEXCOORD0; };
[ngpu_fragment]
float4 fs_main(FsIn input) : SV_Target { return float4(1,0,0,1); }
";
    let err = link_raster_pipeline(vs, fs, None).unwrap_err().to_string();
    assert!(err.contains("TEXCOORD"), "{err}");
    assert!(err.contains("vertex"), "{err}");
    assert!(err.contains("fragment"), "{err}");
}

#[test]
fn scalar_vector_mismatch_errors() {
    let vs = r"
struct VertIn { float2 pos : POSITION; };
struct VsOut { float4 position : SV_Position; float2 uv : TEXCOORD0; };
[ngpu_vertex]
VsOut vs_main(VertIn input) { VsOut o; return o; }
";
    let fs = r"
struct FsIn { float4 position : SV_Position; float uv : TEXCOORD0; };
[ngpu_fragment]
float4 fs_main(FsIn input) : SV_Target { return float4(1,0,0,1); }
";
    let err = link_raster_pipeline(vs, fs, None).unwrap_err().to_string();
    assert!(err.contains("float2") && err.contains("float"), "{err}");
}

#[test]
fn interpolation_mismatch_errors() {
    let vs = r"
struct VertIn { float2 pos : POSITION; };
struct VsOut { float4 position : SV_Position; float2 uv : TEXCOORD0; };
[ngpu_vertex]
VsOut vs_main(VertIn input) { VsOut o; return o; }
";
    let fs = r"
struct FsIn { float4 position : SV_Position; nointerpolation float2 uv : TEXCOORD0; };
[ngpu_fragment]
float4 fs_main(FsIn input) : SV_Target { return float4(1,0,0,1); }
";
    let err = link_raster_pipeline(vs, fs, None).unwrap_err().to_string();
    assert!(
        err.contains("nointerpolation") || err.contains("interpolation"),
        "{err}"
    );
}

#[test]
fn shared_name_conflict_errors() {
    let vs = r"
struct VertIn { float2 pos : POSITION; };
struct Varying { float4 position : SV_Position; };
[ngpu_vertex]
Varying vs_main(SceneUniforms scene, VertIn input) { Varying o; return o; }
";
    let fs = r"
struct Varying { float4 position : SV_Position; };
[ngpu_fragment]
float4 fs_main(BufRO<uint> scene, Varying input) : SV_Target { return float4(1,0,0,1); }
";
    let err = link_raster_pipeline(vs, fs, None).unwrap_err().to_string();
    assert!(err.contains("scene"), "{err}");
    assert!(
        err.contains("incompatibly") || err.contains("incompatible"),
        "{err}"
    );
}

#[test]
fn mesh_fragment_link() {
    let src = r#"
struct MeshOut { float4 pos : SV_Position; float4 color : COLOR; };
struct FsIn { float4 pos : SV_Position; float4 color : COLOR; };
[ngpu_mesh]
[numthreads(1,1,1)]
[outputtopology("triangle")]
void mesh_main(out vertices MeshOut verts[3], out indices uint3 tris[1]) {}
[ngpu_fragment]
float4 fs_main(FsIn input) : SV_Target { return input.color; }
"#;
    let linked = link_mesh_pipeline(src, src, None).unwrap().unwrap();
    assert_eq!(linked.interface.payload_links.len(), 2);
}

#[test]
fn amplification_payload_mismatch() {
    let amp = r"
struct AmpOut { uint count; };
[ngpu_amplification]
[numthreads(1,1,1)]
void amp_main(out payload AmpOut p) { p.count = 1; }
";
    let mesh = r#"
struct Other { float x; };
struct MeshOut { float4 pos : SV_Position; };
[ngpu_mesh]
[numthreads(1,1,1)]
[outputtopology("triangle")]
void mesh_main(in payload Other p, out vertices MeshOut verts[1], out indices uint3 tris[1]) {}
"#;
    let fs = r"
struct MeshOut { float4 pos : SV_Position; };
[ngpu_fragment]
float4 fs_main(MeshOut input) : SV_Target { return float4(1,0,0,1); }
";
    let err = link_mesh_pipeline(mesh, fs, Some(amp))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("amplification") || err.contains("payload") || err.contains("AmpOut"),
        "{err}"
    );
}

#[test]
fn ia_layout_mismatch() {
    let src = VS_FS;
    let layout = VertexBufferLayout {
        stride: 8,
        attributes: vec![VertexAttribute {
            location: 0,
            format: VertexFormat::Float32x2,
            offset: 0,
        }],
    };
    let err = link_raster_pipeline(src, src, Some(&layout))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("vertex input") || err.contains("POSITION"),
        "{err}"
    );
}

#[test]
fn parse_semantic_splits_index() {
    assert_eq!(parse_semantic("TEXCOORD0"), ("TEXCOORD".into(), 0));
    assert_eq!(parse_semantic("TEXCOORD1"), ("TEXCOORD".into(), 1));
    assert_eq!(parse_semantic("SV_Position"), ("SV_POSITION".into(), 0));
    assert_eq!(parse_semantic("COLOR"), ("COLOR".into(), 0));
}

#[test]
fn named_missing_and_extra_bindings() {
    let linked = link_raster_pipeline(VS_FS, VS_FS, None).unwrap().unwrap();
    let contract = &linked.interface.resources;
    let provided: HashSet<&str> = ["tex", "smp", "scene", "unused_extra"]
        .into_iter()
        .collect();
    assert_eq!(
        missing_required_bindings(contract, &provided),
        [] as [std::string::String; 0]
    );
    let missing =
        missing_required_bindings(contract, &std::iter::once("tex").collect::<HashSet<_>>());
    assert!(
        missing.iter().any(|n| n == "smp" || n == "scene"),
        "{missing:?}"
    );
}

#[test]
fn positional_fragment_first_then_unique_vertex() {
    let linked = link_raster_pipeline(VS_FS, VS_FS, None).unwrap().unwrap();
    let names: Vec<&str> = linked
        .interface
        .resources
        .resources
        .iter()
        .map(|r| r.name.as_str())
        .collect();
    assert_eq!(names, vec!["tex", "smp", "scene"]);
}

#[test]
fn remap_identity_when_fragment_declares_all() {
    let src = r"
struct VertIn { float2 pos : POSITION; };
struct Varying { float4 position : SV_Position; };
[ngpu_vertex]
Varying vs_main(SceneUniforms scene, VertIn input) { Varying o; return o; }
[ngpu_fragment]
float4 fs_main(SceneUniforms scene, Varying input) : SV_Target { return float4(1,0,0,1); }
";
    let linked = link_raster_pipeline(src, src, None).unwrap().unwrap();
    assert_eq!(linked.vs_remap.get("scene").copied(), Some(0));
    assert_eq!(linked.fs_remap.get("scene").copied(), Some(0));
    assert!(remap_is_identity(&["scene".into()], &linked.fs_remap));
    assert!(remap_is_identity(&["scene".into()], &linked.vs_remap));
}

#[test]
fn more_than_24_unique_resources_link() {
    // Regression: graphics link used to cap unique resources at 24
    // while compute had no cap. Indices live in the frame table, so
    // both accept any count the staging length covers.
    let params: Vec<String> = (0..25).map(|i| format!("BufRO<uint> r{i}")).collect();
    let src = format!(
        r"
struct VertIn {{ float2 pos : POSITION; }};
struct Varying {{ float4 position : SV_Position; }};
[ngpu_vertex]
Varying vs_main(VertIn input) {{ Varying o; return o; }}
[ngpu_fragment]
float4 fs_main({}, Varying input) : SV_Target {{ return float4(1,0,0,1); }}
",
        params.join(", ")
    );
    let linked = link_raster_pipeline(&src, &src, None).unwrap().unwrap();
    assert_eq!(linked.interface.resources.resources.len(), 25);
    assert_eq!(linked.fs_remap.get("r24").copied(), Some(24));
}

#[test]
fn slot_remap_fingerprint_separates_maps() {
    let mut a = SlotRemap::new();
    a.insert("scene".into(), 0);
    let mut b = SlotRemap::new();
    b.insert("scene".into(), 2);
    assert_ne!(slot_remap_fingerprint(&a), slot_remap_fingerprint(&b));
}
