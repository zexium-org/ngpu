/// Simple 2D vertex + fragment shader for colored vertices.
pub const VERTEX_COLOR_2D: &str = r#"
struct VertexInput {
float2 position : POSITION;
float4 color : COLOR;
};

struct VertexOutput {
float4 position : SV_Position;
float4 color : COLOR;
};

[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
VertexOutput output;
output.position = float4(input.position, 0.0, 1.0);
output.color = input.color;
return output;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target {
return input.color;
}
"#;

/// Simple solid color fragment shader.
pub const SOLID_COLOR: &str = r#"
struct VertexInput {
float2 position : POSITION;
};

struct VertexOutput {
float4 position : SV_Position;
};

cbuffer Uniforms {
float4 color;
};

[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
VertexOutput output;
output.position = float4(input.position, 0.0, 1.0);
return output;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target {
return color;
}
"#;
