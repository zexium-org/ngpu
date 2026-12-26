use super::cuda_layout::{
    CudaLaunchArgKind, extract_cuda_compute_launch_layout, transform_virtual_main_cuda_compute,
};
use super::cuda_lower::{
    transform_virtual_main_webgpu_compute, transform_virtual_main_webgpu_graphics,
};
use super::native::{
    WgpuComputeLayout, WgpuComputeResourceKind, extract_webgpu_compute_layout,
    extract_webgpu_graphics_layout,
};

#[test]
fn webgpu_compute_scalar_uint_in_user_cbuffer() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Scattered<uint> values, uint base, ThreadId id) {
values[id.x] = base;
}
";
    let result = transform_virtual_main_webgpu_compute(src, &[]).unwrap();
    assert!(
        result.contains("Scattered<uint> _ngpu_wgpu_binding_0 : register(u0, space0);"),
        "{result}"
    );
    assert!(
        result.contains(
            "ConstantBuffer<_NgpuWgpuUserParams> _ngpu_wgpu_user : register(b1, space0);"
        ),
        "{result}"
    );
    assert!(
        result.contains("#define _NGPU_SPEC_CS_MAIN_UW0 _ngpu_wgpu_user._uw0"),
        "{result}"
    );
    assert!(
        result.contains("uint base = _NGPU_SPEC_CS_MAIN_UW0;"),
        "{result}"
    );
    assert!(
        result.contains("_ngpu_user_cs_main(_ngpu_wgpu_binding_0, base, id)"),
        "{result}"
    );
    assert_eq!(
        extract_webgpu_compute_layout(src, &[]).unwrap(),
        WgpuComputeLayout {
            resources: Some(vec![WgpuComputeResourceKind::StorageReadWrite]),
            scalar_count: 1,
        }
    );
}

#[test]
fn webgpu_compute_float_scalar_uses_asfloat() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Scattered<float> values, float scale, ThreadId id) {
values[id.x] = values[id.x] * scale;
}
";
    let result = transform_virtual_main_webgpu_compute(src, &[]).unwrap();
    assert!(
        result.contains("float scale = asfloat(_NGPU_SPEC_CS_MAIN_UW0);"),
        "{result}"
    );
}

#[test]
fn webgpu_compute_broadcast_is_constant_buffer() {
    let src = r"import ngpu_std;

struct Params { uint mul; };

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Params cfg, Scattered<uint> values, ThreadId id) {
values[id.x] = values[id.x] * cfg.mul;
}
";
    let result = transform_virtual_main_webgpu_compute(src, &[]).unwrap();
    assert!(
        result.contains("ConstantBuffer<Params> _ngpu_wgpu_binding_0 : register(b0, space0);"),
        "{result}"
    );
    assert!(
        result.contains("Params cfg = _ngpu_wgpu_binding_0;"),
        "{result}"
    );
    assert!(
        result.contains("_ngpu_user_cs_main(cfg, _ngpu_wgpu_binding_1, id)"),
        "{result}"
    );
    assert_eq!(
        extract_webgpu_compute_layout(src, &[]).unwrap(),
        WgpuComputeLayout {
            resources: Some(vec![
                WgpuComputeResourceKind::Uniform,
                WgpuComputeResourceKind::StorageReadWrite,
            ]),
            scalar_count: 0,
        }
    );
}

#[test]
fn webgpu_compute_texture_and_sampler_layout() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(DirectSpatial<float4> dst, Interpolated<float4> src, Filter smp, ThreadId id) {
dst[int2(id.xy)] = src.Sample(smp, float2(0.5, 0.5));
}
";
    assert_eq!(
        extract_webgpu_compute_layout(src, &[]).unwrap(),
        WgpuComputeLayout {
            resources: Some(vec![
                WgpuComputeResourceKind::StorageTexture,
                WgpuComputeResourceKind::SampledTexture,
                WgpuComputeResourceKind::Sampler,
            ]),
            scalar_count: 0,
        }
    );
    let result = transform_virtual_main_webgpu_compute(src, &[]).unwrap();
    assert!(result.contains("RWTexture2D<float4>"), "{result}");
    assert!(result.contains("register(t1, space0)"), "{result}");
    assert!(result.contains("register(s2, space0)"), "{result}");
}

#[test]
fn webgpu_compute_rejects_vector_scalar() {
    let err = transform_virtual_main_webgpu_compute(
        r"
[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Scattered<uint> values, uint3 base, ThreadId id) {}
",
        &[],
    )
    .unwrap_err();
    assert!(err.to_string().contains("single-word"), "{err}");
}

#[test]
fn webgpu_compute_skips_graphics_entries() {
    let src = r"import ngpu_std;

[ngpu_vertex]
VSOutput vs_main(Scattered<uint> unused, VertexId vid) {
VSOutput out;
return out;
}

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Scattered<uint> values, ThreadId id) {
values[id.x] = 1;
}
";
    assert_eq!(
        extract_webgpu_compute_layout(src, &[]).unwrap(),
        WgpuComputeLayout {
            resources: Some(vec![WgpuComputeResourceKind::StorageReadWrite]),
            scalar_count: 0,
        }
    );
    let result = transform_virtual_main_webgpu_compute(src, &[]).unwrap();
    assert!(result.contains("_ngpu_user_cs_main"), "{result}");
    assert!(!result.contains("_ngpu_user_vs_main"), "{result}");
}

#[cfg(feature = "graphics")]
#[test]
fn webgpu_graphics_vertex_color_passthrough() {
    let src = r"
struct VertexInput {
float2 position : POSITION;
float4 color : COLOR;
};
struct VertexOutput {
float4 position : SV_Position;
float4 color : COLOR;
};
[ngpu_vertex]
VertexOutput vs_main(VertexInput input) {
VertexOutput output;
output.position = float4(input.position, 0.0, 1.0);
output.color = input.color;
return output;
}
[ngpu_fragment]
float4 fs_main(VertexOutput input) : SV_Target {
return input.color;
}
";
    let layout = extract_webgpu_graphics_layout(src).unwrap();
    assert_eq!(
        layout,
        WgpuComputeLayout {
            resources: Some(vec![]),
            scalar_count: 0,
        }
    );
    let result = transform_virtual_main_webgpu_graphics(src).unwrap();
    assert!(result.contains("[shader(\"vertex\")]"), "{result}");
    assert!(result.contains("[shader(\"fragment\")]"), "{result}");
    assert!(result.contains("_ngpu_user_vs_main(input)"), "{result}");
    assert!(result.contains("_ngpu_user_fs_main(input)"), "{result}");
    assert!(
        result.contains("float4 fs_main(VertexOutput input) : SV_Target"),
        "{result}"
    );
}

#[cfg(feature = "graphics")]
#[test]
fn webgpu_graphics_fragment_broadcast_is_cbuffer() {
    let src = r"import ngpu_std;
struct TimeUniforms { float time; };
[ngpu_vertex]
FullscreenVarying vs_main(VertexId vertex_id) {
return vs_fullscreen_triangle(vertex_id.value);
}
[ngpu_fragment]
float4 fs_main(TimeUniforms uniforms, FullscreenVarying input) : SV_Target {
return float4(uniforms.time, 0, 0, 1);
}
";
    let layout = extract_webgpu_graphics_layout(src).unwrap();
    assert_eq!(
        layout,
        WgpuComputeLayout {
            resources: Some(vec![WgpuComputeResourceKind::Uniform]),
            scalar_count: 0,
        }
    );
    let result = transform_virtual_main_webgpu_graphics(src).unwrap();
    assert!(
        result
            .contains("ConstantBuffer<TimeUniforms> _ngpu_wgpu_binding_0 : register(b0, space0);"),
        "{result}"
    );
    assert!(
        result.contains("_ngpu_user_fs_main(uniforms, input)"),
        "{result}"
    );
    assert!(
        result.contains("VertexId vertex_id = VertexId(_sv0);"),
        "{result}"
    );
}

#[cfg(feature = "graphics")]
#[test]
fn webgpu_graphics_scattered_is_readonly_bufro() {
    let src = r"import ngpu_std;
struct Star { float x; };
struct VSOutput { float4 position : SV_Position; };
[ngpu_vertex]
VSOutput vs_main(Scattered<Star> STARS, VertexId vertexID, InstanceId instanceID) {
Star s = STARS[instanceID.value];
VSOutput o;
o.position = float4(s.x, 0, 0, 1);
return o;
}
[ngpu_fragment]
float4 fs_main(VSOutput input) : SV_Target {
return float4(1, 1, 1, 1);
}
";
    let layout = extract_webgpu_graphics_layout(src).unwrap();
    assert_eq!(
        layout,
        WgpuComputeLayout {
            resources: Some(vec![WgpuComputeResourceKind::StorageRead]),
            scalar_count: 0,
        }
    );
    let result = transform_virtual_main_webgpu_graphics(src).unwrap();
    assert!(
        result.contains("BufRO<Star> _ngpu_wgpu_binding_0 : register(t0, space0);"),
        "{result}"
    );
    assert!(result.contains("BufRO<Star> STARS"), "{result}");
    assert!(!result.contains("Scattered<Star> STARS"), "{result}");
}

#[cfg(feature = "graphics")]
#[test]
fn webgpu_graphics_example_render_shaders_use_readonly_storage() {
    {
        let (name, src) = (
            "particle_render",
            include_str!("../../../shaders/particle_render.slang"),
        );
        let layout = extract_webgpu_graphics_layout(src).unwrap_or_else(|e| panic!("{name}: {e}"));
        let kinds = layout
            .resources
            .as_ref()
            .unwrap_or_else(|| panic!("{name}: expected explicit resources"));
        assert!(
            kinds.contains(&WgpuComputeResourceKind::StorageRead),
            "{name}: {kinds:?}"
        );
        assert!(
            !kinds.contains(&WgpuComputeResourceKind::StorageReadWrite),
            "{name}: writable storage in VS/FS {kinds:?}"
        );
        let lowered =
            transform_virtual_main_webgpu_graphics(src).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            lowered.contains("register(t0, space0)"),
            "{name}: expected read-only t-register\n{lowered}"
        );
    }
}

#[test]
fn webgpu_compute_bufro_slot_access_is_read() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(BufRO<uint> input, Scattered<uint> output, ThreadId id) {
output[id.x] = input[id.x];
}
";
    let layout = extract_webgpu_compute_layout(src, &[]).unwrap();
    assert_eq!(
        layout.resources,
        Some(vec![
            WgpuComputeResourceKind::StorageRead,
            WgpuComputeResourceKind::StorageReadWrite,
        ])
    );
    assert_eq!(
        layout.slot_access(),
        vec![
            Some(crate::types::ResourceAccess::Read),
            Some(crate::types::ResourceAccess::ReadWrite),
        ]
    );
}

#[test]
fn cuda_compute_broadcast_loads_element_zero() {
    let src = r"import ngpu_std;

struct Params { uint mul; };

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Params cfg, Scattered<uint> values, ThreadId id) {
values[id.x] = values[id.x] * cfg.mul;
}
";
    let result = transform_virtual_main_cuda_compute(src, &[]).unwrap();
    assert!(
        result.contains("uniform StructuredBuffer<Params> _ngpu_cuda_binding_0"),
        "{result}"
    );
    assert!(
        result.contains("Params cfg = _ngpu_cuda_binding_0[0];"),
        "{result}"
    );
    assert!(
        result.contains("_ngpu_user_cs_main(cfg, _ngpu_cuda_binding_1, id)"),
        "{result}"
    );
}

#[test]
fn cuda_compute_scalar_uint_in_signature() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Scattered<uint> values, uint base, ThreadId id) {
values[id.x] = base;
}
";
    let result = transform_virtual_main_cuda_compute(src, &[]).unwrap();
    assert!(
        result.contains("uniform Scattered<uint> _ngpu_cuda_binding_0"),
        "{result}"
    );
    assert!(
        result.contains("uniform uint _ngpu_cuda_user_0"),
        "{result}"
    );
    assert!(
        result.contains("#define _NGPU_SPEC_CS_MAIN_UW0 _ngpu_cuda_user_0"),
        "{result}"
    );
    assert!(
        result.contains("uint base = _NGPU_SPEC_CS_MAIN_UW0;"),
        "{result}"
    );
    assert!(
        result.contains("_ngpu_user_cs_main(_ngpu_cuda_binding_0, base, id)"),
        "{result}"
    );
    assert_eq!(
        extract_cuda_compute_launch_layout(src, &[]).unwrap(),
        vec![CudaLaunchArgKind::Buffer, CudaLaunchArgKind::Scalar]
    );
}

#[test]
fn cuda_compute_scalar_between_buffers_preserves_order() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Scattered<uint> inp, uint offset, Scattered<uint> out, ThreadId id) {
out[id.x] = inp[id.x] + offset;
}
";
    let result = transform_virtual_main_cuda_compute(src, &[]).unwrap();
    assert!(
        result.contains("uniform Scattered<uint> _ngpu_cuda_binding_0"),
        "{result}"
    );
    assert!(
        result.contains("uniform uint _ngpu_cuda_user_0"),
        "{result}"
    );
    assert!(
        result.contains("uniform Scattered<uint> _ngpu_cuda_binding_1"),
        "{result}"
    );
    assert!(
        result
            .contains("_ngpu_user_cs_main(_ngpu_cuda_binding_0, offset, _ngpu_cuda_binding_1, id)"),
        "{result}"
    );
    assert_eq!(
        extract_cuda_compute_launch_layout(src, &[]).unwrap(),
        vec![
            CudaLaunchArgKind::Buffer,
            CudaLaunchArgKind::Scalar,
            CudaLaunchArgKind::Buffer
        ]
    );
}

#[test]
fn cuda_compute_float_scalar_uses_asfloat() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Scattered<float> out, float value, ThreadId id) {
out[0] = value;
}
";
    let result = transform_virtual_main_cuda_compute(src, &[]).unwrap();
    assert!(
        result.contains("float value = asfloat(_NGPU_SPEC_CS_MAIN_UW0);"),
        "{result}"
    );
}
