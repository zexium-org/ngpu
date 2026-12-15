
struct VertexOutput {
    float4 position : SV_Position;
    float3 color : COLOR;
};

[ngpu_vertex]
VertexOutput vs_main(VertexId idx) {
    float2 positions[3];
    positions[0] = float2(0.0, 0.5);
    positions[1] = float2(-0.5, -0.5);
    positions[2] = float2(0.5, -0.5);

    float3 colors[3];
    colors[0] = float3(1.0, 0.0, 0.0);
    colors[1] = float3(0.0, 1.0, 0.0);
    colors[2] = float3(0.0, 0.0, 1.0);

    VertexOutput output;
    output.position = float4(positions[idx.value], 0.0, 1.0);
    output.color = colors[idx.value];
    return output;
}

[ngpu_fragment]
float4 fs_main(VertexOutput input) : SV_Target {
    return float4(input.color, 1.0);
}
