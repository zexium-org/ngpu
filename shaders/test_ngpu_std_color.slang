
import ngpu_std;

[ngpu_vertex]
FullscreenVarying vs_main(VertexId vertex_id) {
    return vs_fullscreen_triangle(vertex_id.value);
}

[ngpu_fragment]
float4 fs_main(
    Interpolated<float> y8,
    Interpolated<float2> uv8,
    Interpolated<float> u8,
    Interpolated<float> v8,
    Interpolated<float2> y16,
    Interpolated<float4> uv16,
    Filter filter,
    FullscreenVarying input) : SV_Target {
    float2 uv = input.uv;
    float3 nv12 = ngpu_sample_nv12(y8, uv8, filter, uv);
    float3 nv12_sited = ngpu_sample_nv12(y8, uv8, filter, uv, uv * 0.5);
    float3 yuv420p = ngpu_sample_yuv420p(y8, u8, v8, filter, uv);
    float3 p010 = ngpu_sample_p010(y16, uv16, filter, uv);
    p010 += ngpu_sample_p010_unorm(y8, uv8, filter, uv);

    float3 rgb = ngpu_yuv_bt601_to_linear(nv12, 8u);
    rgb += ngpu_yuv_bt601_full_to_linear(nv12_sited, 8u);
    rgb += ngpu_yuv_bt709_to_linear(yuv420p, 8u);
    rgb += ngpu_yuv_bt709_full_to_linear(yuv420p, 8u);
    rgb += ngpu_yuv_bt2020_pq_to_linear(p010, 10u);
    rgb += ngpu_yuv_bt2020_pq_full_to_linear(p010, 10u);
    rgb += ngpu_yuv_bt2020_hlg_to_linear(p010, 10u);
    rgb += ngpu_yuv_bt2020_hlg_full_to_linear(p010, 10u);
    return float4(rgb, 1.0);
}
