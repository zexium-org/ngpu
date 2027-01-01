
implementing ngpu_std;

// Per-category bindless capacity. The Metal backend injects the
// device's effective capacity as this define at shader compile time;
// the fallback is the portable default (DEFAULT_BINDLESS_CAPACITY)
// for standalone compilation.
#ifndef NGPU_MAX_RESOURCES
#define NGPU_MAX_RESOURCES 16384
#endif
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
