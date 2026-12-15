
implementing ngpu_std;


public struct FullscreenVertex {
    public float2 position : POSITION;
    public float2 uv : TEXCOORD0;
};

public struct FullscreenVarying {
    public float4 position : SV_Position;
    public float2 uv : TEXCOORD0;
};

public FullscreenVarying vs_fullscreen(FullscreenVertex input) {
    FullscreenVarying output;
    output.position = float4(input.position, 0.0, 1.0);
    output.uv = input.uv;
    return output;
}

public FullscreenVarying vs_fullscreen_triangle(uint vertex_id) {
    FullscreenVarying output;

    float2 uv = float2(
        float((vertex_id << 1u) & 2u),
        float(vertex_id & 2u)
    );

    output.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);

    output.uv = uv;

    return output;
}


public struct ColoredVertex {
    public float2 position : POSITION;
    public float4 color : COLOR;
};

public struct ColoredVarying {
    public float4 position : SV_Position;
    public float4 color : COLOR;
};

public ColoredVarying vs_colored(ColoredVertex input) {
    ColoredVarying output;
    output.position = float4(input.position, 0.0, 1.0);
    output.color = input.color;
    return output;
}

public float4 fs_colored(ColoredVarying input) : SV_Target {
    return input.color;
}


public struct FullscreenTimeVertex {
    public float2 position : POSITION;
    public float2 uv : TEXCOORD0;
    public float time : TEXCOORD1;
};

public struct FullscreenTimeVarying {
    public float4 position : SV_Position;
    public float2 uv : TEXCOORD0;
    public float time : TEXCOORD1;
};

public FullscreenTimeVarying vs_fullscreen_time(FullscreenTimeVertex input) {
    FullscreenTimeVarying output;
    output.position = float4(input.position, 0.0, 1.0);
    output.uv = input.uv;
    output.time = input.time;
    return output;
}
