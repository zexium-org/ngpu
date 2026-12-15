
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
