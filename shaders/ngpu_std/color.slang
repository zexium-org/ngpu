
implementing ngpu_std;

public float3 rainbow(float t) {
    float r = sin(t * PI) * 0.5 + 0.5;
    float g = sin(t * PI + 2.094) * 0.5 + 0.5;
    float b = sin(t * PI + 4.188) * 0.5 + 0.5;
    return float3(r, g, b);
}

public float3 palette(float t, float3 freq, float3 phase) {
    return sin(t * freq + phase) * 0.5 + 0.5;
}

public float3 heat(float t) {
    return float3(
        clamp(t * 3.0, 0.0, 1.0),
        clamp(t * 3.0 - 1.0, 0.0, 1.0),
        clamp(t * 3.0 - 2.0, 0.0, 1.0)
    );
}

public float3 hsv_to_rgb(float3 hsv) {
    float4 K = float4(1.0, 2.0/3.0, 1.0/3.0, 3.0);
    float3 p = abs(frac(hsv.xxx + K.xyz) * 6.0 - K.www);
    return hsv.z * lerp(K.xxx, clamp(p - K.xxx, 0.0, 1.0), hsv.y);
}

public float luminance(float3 rgb) {
    return dot(rgb, float3(0.2126, 0.7152, 0.0722));
}

public float3 gamma_correct(float3 color, float gamma) {
    return pow(color, float3(1.0 / gamma, 1.0 / gamma, 1.0 / gamma));
}

/// Manual YCbCr conversion, the fallback when no hardware sampler
/// conversion is reported (`RuntimeFeatures::YCBCR_SAMPLER` is clear on
/// every backend today). Inputs are code ratios (code / (2^bits - 1)) as
/// sampled from the plane textures of a `PlanarVideoFrame`.

/// Limited-range (Y, Cb, Cr) to Y [0,1], Cb/Cr [-0.5,0.5].
public float3 ngpu_limited_range_to_ycbcr(float3 yuv, uint bits)
{
    float scale = float((1u << bits) - 1u);
    float shift = float(1u << (bits - 8u));
    float3 code = yuv * scale;
    float y = (code.x - 16.0 * shift) / (219.0 * shift);
    float2 c = (code.yz - 128.0 * shift) / (224.0 * shift);
    return float3(y, c.x, c.y);
}

/// Full-range (Y, Cb, Cr) to Y [0,1], Cb/Cr [-0.5,0.5].
public float3 ngpu_full_range_to_ycbcr(float3 yuv, uint bits)
{
    float center = float(1u << (bits - 1u)) / float((1u << bits) - 1u);
    return float3(yuv.x, yuv.y - center, yuv.z - center);
}

/// Normalized YCbCr to nonlinear RGB with luma coefficients (kr, kb).
public float3 ngpu_ycbcr_to_rgb(float3 ycc, float kr, float kb)
{
    float kg = 1.0 - kr - kb;
    float r = ycc.x + 2.0 * (1.0 - kr) * ycc.z;
    float b = ycc.x + 2.0 * (1.0 - kb) * ycc.y;
    float g = (ycc.x - kr * r - kb * b) / kg;
    return float3(r, g, b);
}

/// Inverse OETF shared by BT.601/BT.709 (nonlinear to linear).
public float3 ngpu_bt709_to_linear(float3 v)
{
    float3 low = v / 4.5;
    float3 high = pow(max((v + 0.099) / 1.099, 0.0), float3(1.0 / 0.45));
    return select(v < 0.081, low, high);
}

/// SMPTE ST 2084 (PQ) EOTF; linear output with 10000 nit = 1.0.
public float3 ngpu_pq_to_linear(float3 e)
{
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    float3 p = pow(max(e, 0.0), float3(1.0 / m2));
    float3 num = max(p - c1, 0.0);
    float3 den = c2 - c3 * p;
    return pow(num / den, float3(1.0 / m1));
}

/// ARIB STD-B67 (HLG) inverse OETF; scene-linear [0,1] output.
public float3 ngpu_hlg_to_linear(float3 e)
{
    const float a = 0.17883277;
    const float b = 0.28466892;
    const float c = 0.55991073;
    float3 low = e * e / 3.0;
    float3 high = (exp((e - c) / a) + b) / 12.0;
    return select(e <= 0.5, low, high);
}

/// Linear BT.2020 to linear BT.709 (ITU-R BT.2407).
public float3 ngpu_bt2020_to_bt709(float3 rgb)
{
    float3x3 m = float3x3(
        1.6605, -0.5876, -0.0728,
        -0.1246, 1.1329, -0.0083,
        -0.0182, -0.1006, 1.1187);
    return mul(m, rgb);
}

/// BT.601 to linear RGB in BT.601 primaries; primaries conversion to the
/// working space is the caller's.
public float3 ngpu_yuv_bt601_to_linear(float3 yuv, uint bits)
{
    return ngpu_bt709_to_linear(ngpu_ycbcr_to_rgb(ngpu_limited_range_to_ycbcr(yuv, bits), 0.299, 0.114));
}

/// Full-range variant of `ngpu_yuv_bt601_to_linear`.
public float3 ngpu_yuv_bt601_full_to_linear(float3 yuv, uint bits)
{
    return ngpu_bt709_to_linear(ngpu_ycbcr_to_rgb(ngpu_full_range_to_ycbcr(yuv, bits), 0.299, 0.114));
}

/// BT.709 limited range to linear BT.709 RGB.
public float3 ngpu_yuv_bt709_to_linear(float3 yuv, uint bits)
{
    return ngpu_bt709_to_linear(ngpu_ycbcr_to_rgb(ngpu_limited_range_to_ycbcr(yuv, bits), 0.2126, 0.0722));
}

/// Full-range variant of `ngpu_yuv_bt709_to_linear`.
public float3 ngpu_yuv_bt709_full_to_linear(float3 yuv, uint bits)
{
    return ngpu_bt709_to_linear(ngpu_ycbcr_to_rgb(ngpu_full_range_to_ycbcr(yuv, bits), 0.2126, 0.0722));
}

/// HDR10 (BT.2020 + PQ) limited range to linear BT.709-primary RGB;
/// 10000 nit = 1.0.
public float3 ngpu_yuv_bt2020_pq_to_linear(float3 yuv, uint bits)
{
    float3 rgb = ngpu_ycbcr_to_rgb(ngpu_limited_range_to_ycbcr(yuv, bits), 0.2627, 0.0593);
    return ngpu_bt2020_to_bt709(ngpu_pq_to_linear(rgb));
}

/// Full-range variant of `ngpu_yuv_bt2020_pq_to_linear`.
public float3 ngpu_yuv_bt2020_pq_full_to_linear(float3 yuv, uint bits)
{
    float3 rgb = ngpu_ycbcr_to_rgb(ngpu_full_range_to_ycbcr(yuv, bits), 0.2627, 0.0593);
    return ngpu_bt2020_to_bt709(ngpu_pq_to_linear(rgb));
}

/// HLG (BT.2020) limited range to linear BT.709-primary RGB, scene-linear.
public float3 ngpu_yuv_bt2020_hlg_to_linear(float3 yuv, uint bits)
{
    float3 rgb = ngpu_ycbcr_to_rgb(ngpu_limited_range_to_ycbcr(yuv, bits), 0.2627, 0.0593);
    return ngpu_bt2020_to_bt709(ngpu_hlg_to_linear(rgb));
}

/// Full-range variant of `ngpu_yuv_bt2020_hlg_to_linear`.
public float3 ngpu_yuv_bt2020_hlg_full_to_linear(float3 yuv, uint bits)
{
    float3 rgb = ngpu_ycbcr_to_rgb(ngpu_full_range_to_ycbcr(yuv, bits), 0.2627, 0.0593);
    return ngpu_bt2020_to_bt709(ngpu_hlg_to_linear(rgb));
}

/// P010 raw bytes (Rg8Unorm lo, hi) to 10-bit code ratio (code10 / 1023).
public float ngpu_p010_decode(float2 lo_hi)
{
    float raw16 = lo_hi.x * 255.0 + lo_hi.y * 255.0 * 256.0;
    return (raw16 / 64.0) / 1023.0;
}

/// Sample NV12 planes to a (Y, Cb, Cr) code-ratio triple for the
/// `ngpu_yuv_*` converters. `chroma_uv` carries chroma siting; the
/// single-`uv` overload assumes centered siting.
public float3 ngpu_sample_nv12(Texture2D<float> y_plane, Texture2D<float2> uv_plane, SamplerState filter, float2 uv, float2 chroma_uv)
{
    float y = y_plane.Sample(filter, uv);
    float2 c = uv_plane.Sample(filter, chroma_uv);
    return float3(y, c.x, c.y);
}

public float3 ngpu_sample_nv12(Texture2D<float> y_plane, Texture2D<float2> uv_plane, SamplerState filter, float2 uv)
{
    return ngpu_sample_nv12(y_plane, uv_plane, filter, uv, uv);
}

/// Sample YUV420P planes to a (Y, Cb, Cr) code-ratio triple.
public float3 ngpu_sample_yuv420p(Texture2D<float> y_plane, Texture2D<float> u_plane, Texture2D<float> v_plane, SamplerState filter, float2 uv, float2 chroma_uv)
{
    float y = y_plane.Sample(filter, uv);
    float u = u_plane.Sample(filter, chroma_uv);
    float v = v_plane.Sample(filter, chroma_uv);
    return float3(y, u, v);
}

public float3 ngpu_sample_yuv420p(Texture2D<float> y_plane, Texture2D<float> u_plane, Texture2D<float> v_plane, SamplerState filter, float2 uv)
{
    return ngpu_sample_yuv420p(y_plane, u_plane, v_plane, filter, uv, uv);
}

/// Sample P010 planes to a (Y, Cb, Cr) 10-bit code-ratio triple.
/// `filter` must be nearest: linear filtering mixes the packed lo/hi
/// bytes independently and corrupts the reconstructed code.
public float3 ngpu_sample_p010(Texture2D<float2> y_plane, Texture2D<float4> uv_plane, SamplerState filter, float2 uv, float2 chroma_uv)
{
    float y = ngpu_p010_decode(y_plane.Sample(filter, uv));
    float4 c = uv_plane.Sample(filter, chroma_uv);
    return float3(y, ngpu_p010_decode(c.xy), ngpu_p010_decode(c.zw));
}

public float3 ngpu_sample_p010(Texture2D<float2> y_plane, Texture2D<float4> uv_plane, SamplerState filter, float2 uv)
{
    return ngpu_sample_p010(y_plane, uv_plane, filter, uv, uv);
}

/// Sample imported P010 planes (R16Unorm Y, Rg16Unorm UV views) to a
/// (Y, Cb, Cr) 10-bit code-ratio triple. The 16-bit unorm sample holds
/// code10 << 6, so the ratio is sample * 65535 / (64 * 1023). Unlike the
/// packed-byte form, linear filtering is valid here.
public float3 ngpu_sample_p010_unorm(Texture2D<float> y_plane, Texture2D<float2> uv_plane, SamplerState filter, float2 uv, float2 chroma_uv)
{
    const float scale = 65535.0 / (64.0 * 1023.0);
    float y = y_plane.Sample(filter, uv) * scale;
    float2 c = uv_plane.Sample(filter, chroma_uv) * scale;
    return float3(y, c.x, c.y);
}

public float3 ngpu_sample_p010_unorm(Texture2D<float> y_plane, Texture2D<float2> uv_plane, SamplerState filter, float2 uv)
{
    return ngpu_sample_p010_unorm(y_plane, uv_plane, filter, uv, uv);
}
