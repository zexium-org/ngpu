
implementing ngpu_std;

static const uint NGPU_MAX_RESOURCES = 16384;
#if defined(__METAL__)


struct NgpuBindlessResources {
    uint* storageBuffers[NGPU_MAX_RESOURCES];

    uint* uniformBuffers[NGPU_MAX_RESOURCES];

    Array<Texture2D<float4>, NGPU_MAX_RESOURCES> textures;

    // Declared read-write, matching the argument encoder's ReadWrite access.
    // Narrowing this array to sampled (with a reinterpret at the accessor)
    // was tried and refuted on the Apple Paravirtual device: storage writes
    // still read back zero and the sampled-array read (stage E) regressed
    // from correct to zero, so the sampled declaration is not the fix and
    // the root cause is still undetermined. This is the baseline layout.
    Array<RWTexture2D<float4>, NGPU_MAX_RESOURCES> storageImages;

    Array<SamplerState, NGPU_MAX_RESOURCES> samplers;
    Array<RaytracingAccelerationStructure, NGPU_MAX_RESOURCES> accelerationStructures;
};

ParameterBlock<NgpuBindlessResources> gNgpu;

#endif
