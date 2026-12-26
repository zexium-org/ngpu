use super::cuda_layout::{
    CudaLaunchArgKind, CudaStorageTextureSpec, extract_cuda_compute_launch_layout,
    transform_virtual_main_cuda_compute, transform_virtual_main_cuda_compute_specialized,
};
use super::native::{transform_virtual_main, transform_virtual_main_with_remaps};
use super::types::Stage;

#[test]
fn cuda_compute_rejects_vector_scalar() {
    let vector = r"
[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Scattered<uint> values, uint3 base, ThreadId id) {}
";
    let err = transform_virtual_main_cuda_compute(vector, &[]).unwrap_err();
    assert!(err.to_string().contains("single-word"), "{err}");
}

#[test]
fn cuda_compute_texture_and_sampler_layout() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Interpolated<float4> tex, Filter samp, DirectSpatial<float4> img, ThreadId id) {}
";
    let result = transform_virtual_main_cuda_compute(src, &[]).unwrap();
    assert!(
        result.contains("uniform Interpolated<float4> _ngpu_cuda_binding_0"),
        "{result}"
    );
    assert!(
        result.contains("uniform Filter _ngpu_cuda_binding_1"),
        "{result}"
    );
    assert!(
        result.contains("uniform RWTexture2D<float4> _ngpu_cuda_binding_2"),
        "{result}"
    );
    assert_eq!(
        extract_cuda_compute_launch_layout(src, &[]).unwrap(),
        vec![
            CudaLaunchArgKind::SampledTexture {
                element: "float4".into()
            },
            CudaLaunchArgKind::Sampler,
            CudaLaunchArgKind::StorageTexture {
                element: "float4".into()
            },
        ]
    );
}

#[test]
fn cuda_compute_float4_rgba8_specialization_rewrites_view() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(8, 8, 1)]
void cs_main(DirectSpatial<float4> output, ThreadId id) {
output[int2(id.x, id.y)] = float4(1.0, 0.0, 0.0, 1.0);
}
";
    let result = transform_virtual_main_cuda_compute_specialized(
        src,
        &[],
        &[CudaStorageTextureSpec::Float4Rgba8Unorm],
    )
    .unwrap();
    assert!(
        result.contains("uniform RWTexture2D<uint8_t4> _ngpu_cuda_binding_0"),
        "{result}"
    );
    assert!(
        result.contains(
            "DirectSpatial<float4, uint8_t4> output = DirectSpatial<float4, uint8_t4>(_ngpu_cuda_binding_0);"
        ),
        "{result}"
    );
    assert!(
        result.contains("_ngpu_user_cs_main(output, id)"),
        "{result}"
    );
    assert!(
        result.contains(
            "void _ngpu_user_cs_main(DirectSpatial<float4, uint8_t4> output, ThreadId id)"
        ),
        "user fn must index the packed DirectSpatial: {result}"
    );
    assert!(
        !result.contains("void _ngpu_user_cs_main(DirectSpatial<float4> output"),
        "{result}"
    );
}

#[test]
fn cuda_compute_float4_rgba8_rewrites_ifdef_duplicate_params() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(DirectSpatial<float4> output,
#ifdef msaa
         DirectSpatial<float4> filter_tex0,
#else
         DirectSpatial<float4> filter_tex0,
#endif
         ThreadId id) {
output[int2(0, 0)] = filter_tex0[int2(0, 0)];
}
";
    let result = transform_virtual_main_cuda_compute_specialized(
        src,
        &[],
        &[
            CudaStorageTextureSpec::Float4Rgba8Unorm,
            CudaStorageTextureSpec::Float4Rgba8Unorm,
        ],
    )
    .unwrap();
    let user_sig_start = result
        .find("void _ngpu_user_cs_main(")
        .expect("renamed user fn");
    let (_, user_sig) = result.split_at(user_sig_start);
    assert_eq!(
        user_sig
            .matches("DirectSpatial<float4, uint8_t4> filter_tex0")
            .count(),
        2,
        "both #ifdef branches must be rewritten: {user_sig}"
    );
    assert!(
        !user_sig.contains("DirectSpatial<float4> filter_tex0"),
        "{user_sig}"
    );
    assert!(
        user_sig.contains("DirectSpatial<float4, uint8_t4> output"),
        "output entry param must be rewritten per-binding: {user_sig}"
    );
}

#[test]
fn cuda_compute_mixed_float4_identity_and_rgba8_per_binding() {
    let src = r"import ngpu_std;

float4 sample_tex(DirectSpatial<float4> tex, int2 p) {
return tex[p];
}

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(DirectSpatial<float4> output,
         DirectSpatial<float4> filter_tex0,
         ThreadId id) {
output[int2(0, 0)] = sample_tex(filter_tex0, int2(0, 0));
}
";
    let result = transform_virtual_main_cuda_compute_specialized(
        src,
        &[],
        &[
            CudaStorageTextureSpec::Identity,
            CudaStorageTextureSpec::Float4Rgba8Unorm,
        ],
    )
    .expect("mixed float + rgba8 DirectSpatial specs must specialize per binding");

    assert!(
        result.contains("uniform RWTexture2D<float4> _ngpu_cuda_binding_0"),
        "identity (float) slot binds raw float4 UAV: {result}"
    );
    assert!(
        result.contains(
            "DirectSpatial<float4> output = DirectSpatial<float4>(_ngpu_cuda_binding_0);"
        ),
        "identity wraps DirectSpatial<float4>: {result}"
    );
    assert!(
        result.contains("uniform RWTexture2D<uint8_t4> _ngpu_cuda_binding_1"),
        "rgba8 slot binds raw uint8_t4: {result}"
    );
    assert!(
        result.contains(
            "DirectSpatial<float4, uint8_t4> filter_tex0 = DirectSpatial<float4, uint8_t4>(_ngpu_cuda_binding_1);"
        ),
        "rgba8 slot wraps packed DirectSpatial: {result}"
    );

    let user_sig_start = result
        .find("void _ngpu_user_cs_main(")
        .expect("renamed user fn");
    let (_, tail) = result.split_at(user_sig_start);
    let (user_sig, _) = tail.split_at(tail.find(')').expect("sig end") + 1);
    assert!(
        user_sig.contains("DirectSpatial<float4> output"),
        "identity entry param unchanged: {user_sig}"
    );
    assert!(
        user_sig.contains("DirectSpatial<float4, uint8_t4> filter_tex0"),
        "packed entry param rewritten: {user_sig}"
    );
    assert!(
        !user_sig.contains("DirectSpatial<float4, uint8_t4> output"),
        "must not globally rewrite identity slots: {user_sig}"
    );
    assert!(
        result.contains("float4 sample_tex(DirectSpatial<float4, uint8_t4> tex, int2 p)"),
        "helper overload for packed DirectSpatial must be injected: {result}"
    );
    assert!(
        result.contains("float4 sample_tex(DirectSpatial<float4> tex, int2 p)"),
        "original helper must remain: {result}"
    );
}

#[test]
fn cuda_storage_spec_from_element_and_format() {
    use crate::types::TextureFormat;
    assert_eq!(
        CudaStorageTextureSpec::from_element_and_format("float4", TextureFormat::Rgba32Float)
            .unwrap(),
        CudaStorageTextureSpec::Identity
    );
    assert_eq!(
        CudaStorageTextureSpec::from_element_and_format("float4", TextureFormat::Rgba8Unorm)
            .unwrap(),
        CudaStorageTextureSpec::Float4Rgba8Unorm
    );
    assert_eq!(
        CudaStorageTextureSpec::from_element_and_format("float4", TextureFormat::Bgra8Unorm)
            .unwrap(),
        CudaStorageTextureSpec::Float4Bgra8Unorm
    );
    assert!(
        CudaStorageTextureSpec::from_element_and_format("uint8_t4", TextureFormat::Rgba32Float)
            .is_err()
    );
}

#[test]
fn cuda_compute_broadcast_layout_is_buffer() {
    let src = r"import ngpu_std;

struct Params { uint mul; };

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Params cfg, Scattered<uint> values, ThreadId id) {
values[id.x] = values[id.x] * cfg.mul;
}
";
    assert_eq!(
        extract_cuda_compute_launch_layout(src, &[]).unwrap(),
        vec![CudaLaunchArgKind::Buffer, CudaLaunchArgKind::Buffer]
    );
}

#[test]
fn slot_remap_changes_bindless_index() {
    let src = r"
import ngpu_std;
struct VertIn { float2 pos : POSITION; };
struct Varying { float4 position : SV_Position; };
[ngpu_vertex]
Varying vs_main(SceneUniforms scene, VertIn input) { Varying o; return o; }
";
    let identity = transform_virtual_main(src);
    assert!(identity.contains("ngpu_frame_table_index(_rs0, 0u, _rs1, _rs2)"));
    let mut vs = std::collections::HashMap::new();
    vs.insert("scene".to_string(), 3u32);
    let mut maps = std::collections::HashMap::new();
    maps.insert(Stage::Vertex, vs);
    let remapped = transform_virtual_main_with_remaps(src, Some(&maps));
    assert!(
        remapped.contains("ngpu_frame_table_index(_rs0, 3u, _rs1, _rs2)"),
        "{remapped}"
    );
    assert!(!remapped.contains("ngpu_frame_table_index(_rs0, 0u, _rs1, _rs2)"));
}
