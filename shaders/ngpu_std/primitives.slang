
implementing ngpu_std;


/// Quad vertices in [-1, 1]: (BL, BR, TR), (BL, TR, TL).
static const float2 QUAD_VERTS[6] = {
    float2(-1.0, -1.0),
    float2( 1.0, -1.0),
    float2( 1.0,  1.0),
    float2(-1.0, -1.0),
    float2( 1.0,  1.0),
    float2(-1.0,  1.0),
};

/// UVs for `QUAD_VERTS`: (0,0) bottom-left, (1,1) top-right.
static const float2 QUAD_UVS[6] = {
    float2(0.0, 0.0),
    float2(1.0, 0.0),
    float2(1.0, 1.0),
    float2(0.0, 0.0),
    float2(1.0, 1.0),
    float2(0.0, 1.0),
};

/// Use with `draw(0..6, ..)` or `draw_quads(..)`.
public float2 quad_local(uint vertex_id) {
    return QUAD_VERTS[vertex_id % 6];
}

public float2 quad_uv(uint vertex_id) {
    return QUAD_UVS[vertex_id % 6];
}

public float2 quad_position(uint vertex_id, float2 center, float size) {
    return center + QUAD_VERTS[vertex_id % 6] * size;
}

public float2 quad_position_sized(uint vertex_id, float2 center, float2 size) {
    return center + QUAD_VERTS[vertex_id % 6] * size;
}

/// `rotation` is in radians.
public float2 quad_position_rotated(uint vertex_id, float2 center, float size, float rotation) {
    float2 local = QUAD_VERTS[vertex_id % 6] * size;
    float c = cos(rotation);
    float s = sin(rotation);
    float2 rotated = float2(
        local.x * c - local.y * s,
        local.x * s + local.y * c
    );
    return center + rotated;
}


/// `cam_right`/`cam_up` should be normalized camera basis vectors.
public float3 billboard_position(uint vertex_id, float3 center, float2 size,
                                  float3 cam_right, float3 cam_up) {
    float2 local = QUAD_VERTS[vertex_id % 6];
    return center
         + cam_right * local.x * size.x
         + cam_up * local.y * size.y;
}

public float3 billboard_position_uniform(uint vertex_id, float3 center, float size,
                                          float3 cam_right, float3 cam_up) {
    return billboard_position(vertex_id, center, float2(size, size), cam_right, cam_up);
}

public float3 modelview_right(float4x4 m) {
    return float3(m[0][0], m[1][0], m[2][0]);
}

public float3 billboard_cylindrical_offset(float3 center, float3 cam_right, float horizontal_offset) {
    return center + cam_right * horizontal_offset;
}


/// Triangle extends beyond [-1,1] to cover the screen.
public float4 fullscreen_position(uint vertex_id) {
    float2 uv = float2(
        float((vertex_id << 1u) & 2u),
        float(vertex_id & 2u)
    );
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

public float2 fullscreen_uv(uint vertex_id) {
    return float2(
        float((vertex_id << 1u) & 2u),
        float(vertex_id & 2u)
    );
}


public float2 line_position(uint vertex_id, float2 start, float2 end) {
    return (vertex_id % 2 == 0) ? start : end;
}

public float3 line_position_3d(uint vertex_id, float3 start, float3 end) {
    return (vertex_id % 2 == 0) ? start : end;
}
