import ngpu_std;

/// Reduces one mip level into the next with a 2x2 box filter.
/// SRC is level N-1 and DST is level N; sizes come from the bound views.
/// Odd source extents clamp to the last texel.
[ngpu_compute]
[numthreads(8, 8, 1)]
void cs_main(DirectSpatial<float4> SRC, DirectSpatial<float4> DST, ThreadId id) {
    uint dstWidth, dstHeight, srcWidth, srcHeight;
    DST.GetDimensions(dstWidth, dstHeight);
    SRC.GetDimensions(srcWidth, srcHeight);
    if (id.x >= dstWidth || id.y >= dstHeight) return;

    uint2 last = uint2(srcWidth - 1, srcHeight - 1);
    uint2 base = id.xy * 2;
    float4 sum = SRC[min(base, last)]
               + SRC[min(base + uint2(1, 0), last)]
               + SRC[min(base + uint2(0, 1), last)]
               + SRC[min(base + uint2(1, 1), last)];
    DST[id.xy] = sum * 0.25;
}
