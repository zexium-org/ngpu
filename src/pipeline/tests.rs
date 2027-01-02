use super::*;
use crate::backend::mock::MockBackend;
use crate::runtime::Runtime;
use crate::shader::{FragmentStage, MeshStage, ShaderModule, Unstaged, VertexStage};
use crate::types::{
    Blend, BlendState, ColorTargetState, CompareFunction, DepthFormat, DepthStencilState,
    DepthWrite, PrimitiveTopology, RenderFormat,
};

fn create_test_device() -> Runtime {
    Runtime::from_backend(Box::new(MockBackend::new())).unwrap()
}

fn create_test_shader(device: &Runtime) -> ShaderModule<'static, Unstaged> {
    ShaderModule::from_slang(
        device,
        r#"
struct Varying { float4 position : SV_Position; };
[ngpu_vertex]
Varying vs_main(VertexId vid) {
Varying o;
o.position = float4(0, 0, 0, 1);
return o;
}
[ngpu_fragment]
float4 fs_main(Varying input) : SV_Target {
return float4(1, 1, 1, 1);
}
[ngpu_mesh]
[numthreads(1,1,1)]
[outputtopology("triangle")]
void mesh_main(out vertices Varying verts[3], out indices uint3 tris[1]) {}
[ngpu_amplification]
[numthreads(1,1,1)]
void amp_main() {}
"#,
    )
    .unwrap()
}

#[test]
fn test_render_pipeline_desc_default() {
    let desc = RenderPipelineDesc::default();

    assert_eq!(desc.targets[0].format, RenderFormat::Rgba8Unorm);
    assert!(desc.depth_stencil.is_none());
}

#[test]
fn test_render_pipeline_desc_debug() {
    let desc = RenderPipelineDesc::default();

    let debug_str = format!("{desc:?}");
    assert!(debug_str.contains("RenderPipelineDesc"));
    assert!(debug_str.contains("Rgba8Unorm"));
}

#[test]
fn test_simple_pipeline_creation() {
    let device = create_test_device();
    let shader = create_test_shader(&device);

    let pipeline = RenderPipeline::new(
        &device,
        &shader.stage::<VertexStage>().unwrap(),
        &shader.stage::<FragmentStage>().unwrap(),
        &RenderPipelineDesc::default(),
    )
    .unwrap();

    assert!(pipeline.handle.raw() > 0);
}

#[test]
fn test_pipeline_with_blend() {
    let device = create_test_device();
    let shader = create_test_shader(&device);

    for depth_stencil in [None, Some(DepthStencilState::default())] {
        let pipeline = RenderPipeline::new(
            &device,
            &shader.stage::<VertexStage>().unwrap(),
            &shader.stage::<FragmentStage>().unwrap(),
            &RenderPipelineDesc {
                depth_stencil,
                targets: vec![ColorTargetState {
                    blend: Blend::State(BlendState::ALPHA),
                    ..Default::default()
                }],
                ..Default::default()
            },
        )
        .unwrap();

        assert!(pipeline.handle.raw() > 0);
    }
}

#[test]
fn test_pipeline_with_custom_format() {
    let device = create_test_device();
    let shader = create_test_shader(&device);

    let pipeline = RenderPipeline::new(
        &device,
        &shader.stage::<VertexStage>().unwrap(),
        &shader.stage::<FragmentStage>().unwrap(),
        &RenderPipelineDesc {
            targets: vec![ColorTargetState {
                format: RenderFormat::Bgra8UnormSrgb,
                ..Default::default()
            }],
            ..Default::default()
        },
    )
    .unwrap();

    assert!(pipeline.handle.raw() > 0);
}

#[test]
fn test_pipeline_with_topology() {
    let device = create_test_device();
    let shader = create_test_shader(&device);

    let pipeline = RenderPipeline::new(
        &device,
        &shader.stage::<VertexStage>().unwrap(),
        &shader.stage::<FragmentStage>().unwrap(),
        &RenderPipelineDesc {
            topology: PrimitiveTopology::LineList,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(pipeline.handle.raw() > 0);
}

#[test]
fn test_pipeline_with_depth_stencil() {
    let device = create_test_device();
    let shader = create_test_shader(&device);

    let pipeline = RenderPipeline::new(
        &device,
        &shader.stage::<VertexStage>().unwrap(),
        &shader.stage::<FragmentStage>().unwrap(),
        &RenderPipelineDesc {
            depth_stencil: Some(DepthStencilState {
                format: DepthFormat::Depth24Plus,
                depth_write: DepthWrite::Enabled,
                depth_compare: CompareFunction::Less,
            }),
            ..Default::default()
        },
    )
    .unwrap();

    assert!(pipeline.handle.raw() > 0);
}

#[test]
fn test_pipeline_with_vertex_layout() {
    use crate::types::Vertex2D;

    let device = create_test_device();
    let shader = create_test_shader(&device);

    let pipeline_2d = RenderPipeline::new(
        &device,
        &shader.stage::<VertexStage>().unwrap(),
        &shader.stage::<FragmentStage>().unwrap(),
        &RenderPipelineDesc {
            vertex_layout: Vertex2D::layout(),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(pipeline_2d.handle.raw() > 0);
}

#[test]
fn test_pipeline_different_vertex_fragment_shaders() {
    let device = create_test_device();

    let vertex_shader = create_test_shader(&device);
    let fragment_shader = create_test_shader(&device);

    let pipeline = RenderPipeline::new(
        &device,
        &vertex_shader.stage::<VertexStage>().unwrap(),
        &fragment_shader.stage::<FragmentStage>().unwrap(),
        &RenderPipelineDesc::default(),
    )
    .unwrap();

    assert!(pipeline.handle.raw() > 0);
}

#[test]
fn test_multiple_pipelines() {
    let device = create_test_device();
    let shader = create_test_shader(&device);

    let pipeline1 = RenderPipeline::new(
        &device,
        &shader.stage::<VertexStage>().unwrap(),
        &shader.stage::<FragmentStage>().unwrap(),
        &RenderPipelineDesc::default(),
    )
    .unwrap();

    let pipeline2 = RenderPipeline::new(
        &device,
        &shader.stage::<VertexStage>().unwrap(),
        &shader.stage::<FragmentStage>().unwrap(),
        &RenderPipelineDesc {
            targets: vec![ColorTargetState {
                format: RenderFormat::Bgra8UnormSrgb,
                ..Default::default()
            }],
            ..Default::default()
        },
    )
    .unwrap();

    assert_ne!(pipeline1.handle, pipeline2.handle);
}

const LINKED_VS_FS: &str = r"
struct VertIn { float2 pos : POSITION; };
struct Varying { float4 position : SV_Position; float2 uv : TEXCOORD0; };
[ngpu_vertex]
Varying vs_main(VertexId vid) {
Varying o;
o.position = float4(0, 0, 0, 1);
o.uv = float2(0, 0);
return o;
}
[ngpu_fragment]
float4 fs_main(Interpolated<float4> tex, Filter smp, Varying input) : SV_Target {
return tex.Sample(smp, input.uv);
}
";

#[test]
fn builder_links_stage_local_resources() {
    let device = create_test_device();
    let shader = ShaderModule::from_slang(&device, LINKED_VS_FS).unwrap();
    let pipeline = RenderPipeline::builder(&device)
        .vertex(&shader.stage::<VertexStage>().unwrap())
        .fragment(&shader.stage::<FragmentStage>().unwrap())
        .build()
        .unwrap();
    let names: Vec<&str> = pipeline
        .interface()
        .resources
        .resources
        .iter()
        .map(|r| r.name.as_str())
        .collect();
    assert_eq!(names, vec!["tex", "smp"]);
    assert_eq!(pipeline.interface().payload_links.len(), 2);
}

#[test]
fn test_mesh_pipeline_creation() {
    let device = create_test_device();
    let shader = create_test_shader(&device);
    let pipeline = MeshPipeline::new(
        &device,
        crate::api::brand::MeshShadersCap::new(),
        &MeshPipelineDesc {
            mesh: &shader.stage::<MeshStage>().unwrap(),
            fragment: &shader.stage::<FragmentStage>().unwrap(),
            amplification: None,
            target_format: crate::types::RenderFormat::Rgba8Unorm,
            depth_stencil: None,
        },
    )
    .unwrap();
    assert!(pipeline.handle.raw() > 0);
}
