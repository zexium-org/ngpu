
implementing ngpu_std;

static const uint NGPU_MAX_RESOURCES = 16384;
#if defined(__METAL__)


struct NgpuBindlessResources {
    uint* storageBuffers[NGPU_MAX_RESOURCES];

    uint* uniformBuffers[NGPU_MAX_RESOURCES];

    Array<Texture2D<float4>, NGPU_MAX_RESOURCES> textures;

    Array<RWTexture2D<float4>, NGPU_MAX_RESOURCES> storageImages;

    Array<SamplerState, NGPU_MAX_RESOURCES> samplers;
    Array<RaytracingAccelerationStructure, NGPU_MAX_RESOURCES> accelerationStructures;
};

ParameterBlock<NgpuBindlessResources> gNgpu;

#endif
