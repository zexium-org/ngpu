use super::{OptimizationLevel, ResourceKind, ShaderTarget, SlangCompiler, SlangStage};

#[test]
fn compile_raygen_spirv() {
    let compiler = SlangCompiler::new().expect("Slang compiler unavailable");
    let source = r#"
        [shader("raygeneration")]
        void rgen_main() {}
    "#;
    let out = compiler
        .compile_with_reflection(
            source,
            ShaderTarget::Spirv,
            &[("rgen_main", SlangStage::RayGeneration)],
            &[],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("raygeneration SPIR-V compile failed");
    assert_ne!(out.shader.data, [] as [u8; 0]);
}

#[test]
fn reflect_ray_payload_size() {
    let compiler = SlangCompiler::new().expect("Slang compiler unavailable");
    for (fields, expected) in [
        ("uint hit;", 4),
        ("float4 a; float4 b;", 32),
        ("float a; float b; float c; float d; float e;", 20),
        ("double a;", 8),
    ] {
        let source = format!(
            r#"
            struct HitPayload {{ {fields} }};
            [shader("miss")]
            void rmiss_main(inout HitPayload payload) {{}}
            [shader("closesthit")]
            void rchit_main(inout HitPayload payload) {{}}
            "#
        );
        let out = compiler
            .compile_with_reflection(
                &source,
                ShaderTarget::Spirv,
                &[
                    ("rmiss_main", SlangStage::Miss),
                    ("rchit_main", SlangStage::ClosestHit),
                ],
                &[],
                &[],
                &[],
                OptimizationLevel::None,
            )
            .expect("miss/closest-hit SPIR-V compile failed");
        assert_eq!(
            out.reflection.ray_payload_size,
            Some(expected),
            "payload fields: {fields}"
        );
    }
}

#[test]
fn compile_mesh_spirv() {
    let compiler = SlangCompiler::new().expect("Slang compiler unavailable");
    let source = r#"
        struct MeshOutput {
            float4 pos : SV_Position;
        };
        [shader("mesh")]
        [numthreads(1, 1, 1)]
        [outputtopology("triangle")]
        void mesh_main(out vertices MeshOutput verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3, 1);
            verts[0].pos = float4(-1, -1, 0, 1);
            verts[1].pos = float4(3, -1, 0, 1);
            verts[2].pos = float4(-1, 3, 0, 1);
            tris[0] = uint3(0, 1, 2);
        }
    "#;
    let out = compiler
        .compile_with_reflection(
            source,
            ShaderTarget::Spirv,
            &[("mesh_main", SlangStage::Mesh)],
            &[],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("mesh SPIR-V compile failed");
    assert_ne!(out.shader.data, [] as [u8; 0]);
}

#[test]
fn compile_mesh_metal_assigns_whole_vertex_struct() {
    let compiler = SlangCompiler::new().expect("Slang compiler unavailable");
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("shaders")
        .to_string_lossy()
        .into_owned();
    let source = r#"
        import ngpu_std;
        struct MeshOutput {
            float4 pos : SV_Position;
            float4 color : COLOR;
        };
        [ngpu_mesh]
        [numthreads(1, 1, 1)]
        [outputtopology("triangle")]
        void mesh_main(out vertices MeshOutput verts[3], out indices uint3 tris[1]) {
            SetMeshOutputCounts(3, 1);
            verts[0] = { float4(0.0, -0.5, 0.0, 1.0), float4(1.0, 0.0, 0.0, 1.0) };
            verts[1] = { float4(-0.5, 0.5, 0.0, 1.0), float4(0.0, 1.0, 0.0, 1.0) };
            verts[2] = { float4(0.5, 0.5, 0.0, 1.0), float4(0.0, 0.0, 1.0, 1.0) };
            tris[0] = uint3(0, 1, 2);
        }
    "#;
    let out = compiler
        .compile_with_reflection(
            source,
            ShaderTarget::Metal,
            &[("mesh_main", SlangStage::Mesh)],
            &[&path],
            &[("__METAL__", "1")],
            &[],
            OptimizationLevel::None,
        )
        .expect("mesh Metal compile failed");
    assert_ne!(out.shader.data, [] as [u8; 0]);
}

#[test]
fn reflect_acceleration_structure_parameter_block() {
    let compiler = SlangCompiler::new().expect("Slang compiler unavailable");
    let source = r#"
        struct Scene {
            RaytracingAccelerationStructure tlas;
        };
        ParameterBlock<Scene> gScene;

        [shader("compute")]
        [numthreads(1, 1, 1)]
        void cs_main(uint3 tid : SV_DispatchThreadID) {
            RayDesc ray;
            ray.Origin = float3(0, 0, 0);
            ray.Direction = float3(0, 0, 1);
            ray.TMin = 0;
            ray.TMax = 1;
            RayQuery<RAY_FLAG_NONE> q;
            q.TraceRayInline(gScene.tlas, RAY_FLAG_NONE, 0xff, ray);
        }
    "#;
    let out = compiler
        .compile_with_reflection(
            source,
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("acceleration-structure compute compile failed");
    let kinds: Vec<_> = out
        .reflection
        .parameter_blocks
        .iter()
        .flat_map(|pb| pb.fields.iter().map(|f| f.resource_kind))
        .collect();
    assert!(
        kinds.contains(&ResourceKind::AccelerationStructure),
        "expected AccelerationStructure<'static> in reflection, got {kinds:?} blocks={:?}",
        out.reflection.parameter_blocks
    );
}

#[test]
fn compile_ngpu_compute_accel_spirv() {
    let compiler = SlangCompiler::new().expect("Slang compiler unavailable");
    let path = {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        manifest_dir.join("shaders").to_string_lossy().into_owned()
    };
    let source = r"
import ngpu_std;

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Accel scene, Scattered<uint> hits, ThreadId id)
{
RayDesc ray;
ray.Origin = float3(0.0, 0.0, -2.0);
ray.TMin = 0.001;
ray.Direction = float3(0.0, 0.0, 1.0);
ray.TMax = 100.0;
RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
q.TraceRayInline(scene, RAY_FLAG_FORCE_OPAQUE, 0xFF, ray);
q.Proceed();
hits[id.x] = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 1 : 0;
}
";
    let out = compiler
        .compile_bindless_with_reflection_and_defines(
            source,
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[("NGPU_RAY_QUERY", "1")],
            &[],
            OptimizationLevel::None,
        )
        .expect("ngpu_compute Accel SPIR-V compile failed");
    assert_ne!(out.shader.data, [] as [u8; 0]);
    let words = out.shader.as_spirv().expect("SPIR-V");
    assert_eq!(words[0], 0x0723_0203);
}

fn shader_path() -> String {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir.join("shaders").to_string_lossy().into_owned()
}

const VS_FS: &str = r"
import ngpu_std;

struct VertIn {
float3 pos : POSITION;
float2 uv  : TEXCOORD0;
};

struct Varying {
float4 position : SV_Position;
float2 uv       : TEXCOORD0;
};

[ngpu_vertex]
Varying vs_main(VertIn input) {
Varying o;
o.position = float4(input.pos, 1);
o.uv = input.uv;
return o;
}

[ngpu_fragment]
float4 fs_main(Varying input) : SV_Target {
return float4(input.uv, 0, 1);
}
";

#[test]
fn spirv_reflects_vertex_and_fragment_io() {
    let compiler = SlangCompiler::new().expect("Slang unavailable");
    let path = shader_path();
    let vs = compiler
        .compile_bindless_with_reflection_and_defines(
            VS_FS,
            ShaderTarget::Spirv,
            &[("vs_main", SlangStage::Vertex)],
            &[&path],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("VS SPIR-V");
    let fs = compiler
        .compile_bindless_with_reflection_and_defines(
            VS_FS,
            ShaderTarget::Spirv,
            &[("fs_main", SlangStage::Fragment)],
            &[&path],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("FS SPIR-V");
    let vs_io = vs
        .reflection
        .stage_interfaces
        .iter()
        .find(|s| s.stage == "vertex")
        .expect("vertex interface");
    let fs_io = fs
        .reflection
        .stage_interfaces
        .iter()
        .find(|s| s.stage == "fragment")
        .expect("fragment interface");
    assert!(
        !vs_io.payload_outputs.is_empty() || !vs_io.vertex_inputs.is_empty(),
        "expected vertex I/O fields, got {vs_io:?}"
    );
    crate::slang::graphics_link::refine_payload_link("vertex", "fragment", vs_io, fs_io)
        .expect("reflected VS/FS payload should link");
}

#[cfg(target_os = "windows")]
#[test]
fn dxil_reflects_vertex_and_fragment_io() {
    let compiler = SlangCompiler::new().expect("Slang unavailable");
    let path = shader_path();
    let vs = compiler
        .compile_bindless_with_reflection_and_defines(
            VS_FS,
            ShaderTarget::Dxil,
            &[("vs_main", SlangStage::Vertex)],
            &[&path],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("VS DXIL");
    assert_ne!(
        vs.reflection.stage_interfaces.len(),
        0,
        "VS reflection has no stage interfaces"
    );
}

const MESH_FS: &str = r#"
import ngpu_std;

struct MeshOut {
float4 pos : SV_Position;
float4 color : COLOR;
};
struct FsIn {
float4 pos : SV_Position;
float4 color : COLOR;
};

[ngpu_mesh]
[numthreads(1,1,1)]
[outputtopology("triangle")]
void mesh_main(out vertices MeshOut verts[3], out indices uint3 tris[1]) {
SetMeshOutputCounts(3, 1);
verts[0] = { float4(0,0,0,1), float4(1,0,0,1) };
tris[0] = uint3(0, 1, 2);
}

[ngpu_fragment]
float4 fs_main(FsIn input) : SV_Target { return input.color; }
"#;

#[test]
fn spirv_reflects_mesh_vertex_payload() {
    let compiler = SlangCompiler::new().expect("Slang unavailable");
    let path = shader_path();
    let mesh = compiler
        .compile_bindless_with_reflection_and_defines(
            MESH_FS,
            ShaderTarget::Spirv,
            &[("mesh_main", SlangStage::Mesh)],
            &[&path],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("mesh SPIR-V");
    let fs = compiler
        .compile_bindless_with_reflection_and_defines(
            MESH_FS,
            ShaderTarget::Spirv,
            &[("fs_main", SlangStage::Fragment)],
            &[&path],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("FS SPIR-V");
    let fs_io = fs
        .reflection
        .stage_interfaces
        .iter()
        .find(|s| s.stage == "fragment")
        .expect("fragment interface");
    assert!(
        fs_io
            .payload_inputs
            .iter()
            .any(|f| f.semantic.eq_ignore_ascii_case("SV_POSITION")),
        "expected fragment payload SV_Position, got {fs_io:?}"
    );
    let mesh_io = mesh
        .reflection
        .stage_interfaces
        .iter()
        .find(|s| s.stage == "mesh")
        .expect("mesh interface");
    let producer_outs = if mesh_io.payload_outputs.is_empty() {
        &mesh_io.payload_inputs
    } else {
        &mesh_io.payload_outputs
    };
    if producer_outs
        .iter()
        .any(|f| f.semantic.eq_ignore_ascii_case("SV_POSITION"))
    {
        let mut producer = mesh_io.clone();
        producer.payload_outputs = producer_outs.clone();
        crate::slang::graphics_link::refine_payload_link("mesh", "fragment", &producer, fs_io)
            .expect("reflected mesh/FS payload should link");
    }
}
