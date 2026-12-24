
implementing ngpu_std;

static const uint NGPU_MAX_RESOURCES = 16384;
#if defined(__METAL__)


struct NgpuBindlessResources {
    uint* storageBuffers[NGPU_MAX_RESOURCES];

    uint* uniformBuffers[NGPU_MAX_RESOURCES];

    Array<Texture2D<float4>, NGPU_MAX_RESOURCES> textures;

    // Declared sampled, cast to RWTexture2D at the accessor: an argument-buffer
    // array of access::read_write textures silently reads/writes zero on the
    // Apple Paravirtual device (array-of-write needs Apple6), while the sampled
    // array resolves correctly there. The slot encoding, argument-encoder
    // access (ReadWrite), and residency usage (Read|Write) are unchanged.
    Array<Texture2D<float4>, NGPU_MAX_RESOURCES> storageImages;

    Array<SamplerState, NGPU_MAX_RESOURCES> samplers;
    Array<RaytracingAccelerationStructure, NGPU_MAX_RESOURCES> accelerationStructures;
};

ParameterBlock<NgpuBindlessResources> gNgpu;

#endif
