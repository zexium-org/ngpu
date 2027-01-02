
implementing ngpu_std;

// Per-category bindless capacity. There is no shader-side default:
// the single definition is the Rust `DEFAULT_BINDLESS_CAPACITY`,
// and every compile path injects `NGPU_MAX_RESOURCES` (the Metal
// backend with the device's effective capacity, the Slang compiler
// frontend with the portable default for standalone compilation).
#if defined(__METAL__)
#ifndef NGPU_MAX_RESOURCES
#error NGPU_MAX_RESOURCES must be defined by the compiler frontend or Metal backend
#endif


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
