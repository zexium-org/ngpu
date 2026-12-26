use super::cuda_layout::{
    CudaLaunchArgKind, extract_cuda_compute_launch_layout, transform_virtual_main_cuda_compute,
};
#[cfg(all(feature = "dx12", target_os = "windows"))]
use super::extract::extract_push_constant_slot_kinds;
use super::extract::{extract_binding_element_type_names, extract_push_constant_categories};
use super::native::transform_virtual_main;
use crate::types::ResourceCategory;

#[test]
fn filter_and_interpolated_resource_types() {
    // Filter → bindless slot; Interpolated<T> → bindless slot.
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(8, 8, 1)]
void cs_main(Interpolated<float4> src_tex, Filter samp, Scattered<float4> dst, ThreadId id) {
float2 uv = float2(id.x, id.y) * 0.01;
dst[id.x + id.y * 8] = src_tex.Sample(samp, uv);
}
";
    let result = transform_virtual_main(src);
    // All three resource params use frame-table slots.
    assert!(result.contains("uniform uint _rs0"), "Missing _rs0");
    assert!(
        result.contains("ngpu_interpolated<float4>(ngpu_frame_table_index(_rs0, 0u, _rs1, _rs2))"),
        "Missing src_tex init"
    );
    assert!(
        result.contains("ngpu_filter(ngpu_frame_table_index(_rs0, 1u, _rs1, _rs2))"),
        "Missing samp init"
    );
    assert!(
        result.contains("ngpu_scattered<float4>(ngpu_frame_table_index(_rs0, 2u, _rs1, _rs2))"),
        "Missing dst init"
    );
    // SV param keeps its SV semantic.
    assert!(
        result.contains("SV_DispatchThreadID"),
        "Missing SV_DispatchThreadID"
    );
}

// -----------------------------------------------------------------------
// extract_push_constant_categories tests
// -----------------------------------------------------------------------

#[test]
fn categories_compute_scattered_and_broadcast() {
    let source = r"
[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(TimeUniforms cfg, Scattered<uint> data, ThreadId id) {
data[id.x] = cfg.base;
}
";
    let cats = extract_push_constant_categories(source);
    assert_eq!(cats.len(), 2);
    assert_eq!(cats[0], Some(ResourceCategory::Broadcast));
    assert_eq!(cats[1], Some(ResourceCategory::Scattered));
}

#[test]
fn categories_compute_all_resource_types() {
    let source = r"
[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(
Scattered<float4> buf,
BufRO<uint> ro,
Interpolated<float4> tex,
DirectSpatial<float4> img,
Filter sampler,
Accel scene,
ThreadId id
) {}
";
    let cats = extract_push_constant_categories(source);
    assert_eq!(cats.len(), 6);
    assert_eq!(cats[0], Some(ResourceCategory::Scattered));
    assert_eq!(cats[1], Some(ResourceCategory::Scattered));
    assert_eq!(cats[2], Some(ResourceCategory::Texture));
    assert_eq!(cats[3], Some(ResourceCategory::StorageImage));
    assert_eq!(cats[4], Some(ResourceCategory::Sampler));
    assert_eq!(cats[5], Some(ResourceCategory::Accel));
}

#[cfg(all(test, feature = "dx12", target_os = "windows"))]
#[test]
fn slot_kinds_scattered_vs_bufro() {
    use crate::types::BindlessSlotKind;
    let source = r"
[ngpu_compute]
[numthreads(8, 8, 1)]
void cs_main(Scattered<uint> rw, BufRO<uint> ro, ThreadId id) {}
";
    let kinds = extract_push_constant_slot_kinds(source);
    assert_eq!(kinds.len(), 2);
    assert_eq!(kinds[0], Some(BindlessSlotKind::StorageUav));
    assert_eq!(kinds[1], Some(BindlessSlotKind::ReadOnlySrv));
}

#[cfg(feature = "graphics")]
#[test]
fn categories_fragment_takes_precedence() {
    let source = r"
[ngpu_vertex]
void vs_main(Scattered<float4> verts, VertexId vid) {}

[ngpu_fragment]
float4 fs_main(Interpolated<float4> tex, Filter samp) : SV_Target {
return float4(0,0,0,1);
}
";
    let cats = extract_push_constant_categories(source);
    assert_eq!(cats.len(), 2);
    assert_eq!(cats[0], Some(ResourceCategory::Texture));
    assert_eq!(cats[1], Some(ResourceCategory::Sampler));
}

#[test]
fn categories_empty_for_non_ngpu_source() {
    let source = r#"
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_main(uniform uint _bw0) {}
"#;
    let cats = extract_push_constant_categories(source);
    assert_eq!(
        cats,
        [] as [std::option::Option<crate::types::ResourceCategory>; 0]
    );
}

// -----------------------------------------------------------------------
// extract_binding_element_type_names tests
// -----------------------------------------------------------------------

#[test]
fn binding_type_names_compute_basic() {
    let source = r"
[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(TimeUniforms cfg, Scattered<uint> data, ThreadId id) {
data[id.x] = cfg.base;
}
";
    let names = extract_binding_element_type_names(source);
    assert_eq!(names.len(), 2);
    assert_eq!(names[0], Some("TimeUniforms".into()));
    assert_eq!(names[1], Some("uint".into()));
}

#[test]
fn binding_type_names_all_resource_types() {
    let source = r"
[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(
Scattered<float4> buf,
BufRO<uint> ro,
Interpolated<float4> tex,
DirectSpatial<float4> img,
Filter sampler,
ThreadId id
) {}
";
    let names = extract_binding_element_type_names(source);
    assert_eq!(names.len(), 5);
    assert_eq!(names[0], Some("float4".into()));
    assert_eq!(names[1], Some("uint".into()));
    assert_eq!(names[2], Some("float4".into()));
    assert_eq!(names[3], Some("float4".into()));
    assert_eq!(names[4], None); // Filter has no inner type
}

#[test]
fn categories_bufro_and_scattered_struct() {
    let source = r"
        import ngpu_std;
        struct Pair { uint a; uint b; };
        [ngpu_compute]
        [numthreads(64, 1, 1)]
        void cs_main(BufRO<Pair> input, Scattered<Pair> output, ThreadId id) {
            output[id.x] = input[id.x];
        }
    ";
    let cats = extract_push_constant_categories(source);
    assert_eq!(cats.len(), 2);
    assert_eq!(cats[0], Some(ResourceCategory::Scattered));
    assert_eq!(cats[1], Some(ResourceCategory::Scattered));
}

#[test]
fn binding_type_names_bufro_and_scattered_struct() {
    let source = r"
        import ngpu_std;

        struct Pair { uint a; uint b; };

        [ngpu_compute]
        [numthreads(64, 1, 1)]
        void cs_main(BufRO<Pair> input, Scattered<Pair> output, ThreadId id) {
            output[id.x] = input[id.x];
        }
    ";
    let names = extract_binding_element_type_names(source);
    assert_eq!(names.len(), 2);
    assert_eq!(names[0], Some("Pair".into()));
    assert_eq!(names[1], Some("Pair".into()));
}

#[test]
fn binding_type_names_empty_for_non_ngpu() {
    let source = r#"
[shader("compute")]
[numthreads(64, 1, 1)]
void cs_main(uniform uint _bw0) {}
"#;
    let names = extract_binding_element_type_names(source);
    assert_eq!(names, [] as [std::option::Option<std::string::String>; 0]);
}

// -----------------------------------------------------------------------
// CUDA compute lowering tests
// -----------------------------------------------------------------------

#[test]
fn cuda_compute_passthrough_without_ngpu_attrs() {
    let src = r#"
[shader("compute")]
[numthreads(1, 1, 1)]
void cs_main(uniform RWStructuredBuffer<uint> values, uint3 id : SV_DispatchThreadID) {
values[id.x] = values[id.x] * 2;
}
"#;
    let result = transform_virtual_main_cuda_compute(src, &[]).unwrap();
    assert_eq!(result, src);
}

#[test]
fn cuda_compute_scattered_and_thread_id() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(Scattered<uint> values, ThreadId id) {
values[id.x] = values[id.x] * 2;
}
";
    let result = transform_virtual_main_cuda_compute(src, &[]).unwrap();
    assert!(result.contains("[shader(\"compute\")]"), "{result}");
    assert!(result.contains("[numthreads(64, 1, 1)]"), "{result}");
    assert!(
        result.contains("uniform Scattered<uint> _ngpu_cuda_binding_0"),
        "{result}"
    );
    assert!(result.contains("SV_DispatchThreadID"), "{result}");
    assert!(
        result.contains("_ngpu_user_cs_main(_ngpu_cuda_binding_0, id)"),
        "{result}"
    );
    assert!(!result.contains("[ngpu_compute]"), "{result}");
    assert!(
        !result.contains("_bw0"),
        "must not use native push ABI: {result}"
    );
}

#[test]
fn cuda_compute_two_buffers_preserve_order() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(BufRO<uint> input, Scattered<uint> output, ThreadId id) {
output[id.x] = input[id.x] * 2;
}
";
    let result = transform_virtual_main_cuda_compute(src, &[]).unwrap();
    assert!(
        result.contains("uniform BufRO<uint> _ngpu_cuda_binding_0"),
        "{result}"
    );
    assert!(
        result.contains("uniform Scattered<uint> _ngpu_cuda_binding_1"),
        "{result}"
    );
    assert!(
        result.contains("_ngpu_user_cs_main(_ngpu_cuda_binding_0, _ngpu_cuda_binding_1, id)"),
        "{result}"
    );
}

#[test]
fn cuda_compute_byte_address_wraps_scattered_uint() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(ByteAddress path_bboxes, ThreadId id) {
path_bboxes.Store(id.x * 4, 1u);
}
";
    let result = transform_virtual_main_cuda_compute(src, &[]).unwrap();
    assert!(
        result.contains("uniform Scattered<uint> _ngpu_cuda_binding_0"),
        "ByteAddress must bind as Scattered<uint> for CUDA/NVRTC: {result}"
    );
    assert!(
        result.contains("ByteAddress path_bboxes = ByteAddress(_ngpu_cuda_binding_0);"),
        "wrapper must construct ByteAddressView: {result}"
    );
    assert!(
        result.contains("_ngpu_user_cs_main(path_bboxes, id)"),
        "{result}"
    );
    assert_eq!(
        extract_cuda_compute_launch_layout(src, &[]).unwrap(),
        vec![CudaLaunchArgKind::Buffer]
    );
}

#[test]
fn cuda_compute_resolves_ifdef_params_from_defines() {
    let src = r"import ngpu_std;

[ngpu_compute]
[numthreads(1, 1, 1)]
void cs_main(Scattered<uint> base,
#ifdef msaa
         BufRO<uint> mask_lut, DirectSpatial<float4> filter_tex0,
#else
         DirectSpatial<float4> filter_tex0,
#endif
         ThreadId id) {
base[id.x] = 1;
}
";
    let area = transform_virtual_main_cuda_compute(src, &[]).unwrap();
    let area_wrapper = area.split("#line 1").next().unwrap();
    assert!(
        area_wrapper.contains("uniform RWTexture2D<float4> _ngpu_cuda_binding_1"),
        "area path should take else branch: {area_wrapper}"
    );
    assert!(
        !area_wrapper.contains("mask_lut"),
        "area wrapper must not include mask_lut: {area_wrapper}"
    );
    assert_eq!(
        extract_cuda_compute_launch_layout(src, &[]).unwrap(),
        vec![
            CudaLaunchArgKind::Buffer,
            CudaLaunchArgKind::StorageTexture {
                element: "float4".into()
            },
        ]
    );

    let msaa = transform_virtual_main_cuda_compute(src, &[("msaa", "1")]).unwrap();
    let msaa_wrapper = msaa.split("#line 1").next().unwrap();
    assert!(
        msaa_wrapper.contains("uniform BufRO<uint> _ngpu_cuda_binding_1"),
        "msaa path should take then branch: {msaa_wrapper}"
    );
    assert!(
        msaa_wrapper.contains("uniform RWTexture2D<float4> _ngpu_cuda_binding_2"),
        "msaa path keeps filter_tex0 after mask_lut: {msaa_wrapper}"
    );
    assert_eq!(
        extract_cuda_compute_launch_layout(src, &[("msaa", "1")]).unwrap(),
        vec![
            CudaLaunchArgKind::Buffer,
            CudaLaunchArgKind::Buffer,
            CudaLaunchArgKind::StorageTexture {
                element: "float4".into()
            },
        ]
    );
}
