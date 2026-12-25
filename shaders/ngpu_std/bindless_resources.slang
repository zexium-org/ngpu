
implementing ngpu_std;

static const uint NGPU_MAX_RESOURCES = 16384;
#if defined(__METAL__)


struct NgpuBindlessResources {
    uint* storageBuffers[NGPU_MAX_RESOURCES];

    uint* uniformBuffers[NGPU_MAX_RESOURCES];

    Array<Texture2D<float4>, NGPU_MAX_RESOURCES> textures;

    // Declared sampled; the accessor reinterprets the handle as RWTexture2D
    // (MSL has no sampled-to-read_write conversion). Slot encoding,
    // argument-encoder access (ReadWrite), and residency usage (Read|Write)
    // are unchanged. On the Apple Paravirtual device only Rgba16Float
    // storage writes land so far (Rgba8Unorm/Rgba32Float read back zero),
    // which points at the device read-write texture tier, not this layout.
    Array<Texture2D<float4>, NGPU_MAX_RESOURCES> storageImages;

    Array<SamplerState, NGPU_MAX_RESOURCES> samplers;
    Array<RaytracingAccelerationStructure, NGPU_MAX_RESOURCES> accelerationStructures;
};

ParameterBlock<NgpuBindlessResources> gNgpu;

#endif
