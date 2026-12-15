
implementing ngpu_std;


#ifdef __SPIRV__


[[vk::binding(0, 0)]]
__DynamicResource<__DynamicResourceKind.General> g_NgpuStorageHeap[];

[[vk::binding(1, 0)]]
__DynamicResource<__DynamicResourceKind.General> g_NgpuUniformHeap[];

[[vk::binding(2, 0)]]
__DynamicResource<__DynamicResourceKind.General> g_NgpuTextureHeap[];

[[vk::binding(3, 0)]]
__DynamicResource<__DynamicResourceKind.General> g_NgpuStorageImageHeap[];

[[vk::binding(4, 0)]]
__DynamicResource<__DynamicResourceKind.Sampler> g_NgpuSamplerHeap[];

#if defined(NGPU_RAY_QUERY)
[[vk::binding(5, 0)]]
__DynamicResource<__DynamicResourceKind.General> g_NgpuAccelHeap[];
#endif

export T getDescriptorFromHandle<T>(DescriptorHandle<T> handle) where T : IOpaqueDescriptor
{
    let idx = ((uint2)handle).x;

    switch (T.kind)
    {
    case DescriptorKind.Sampler:
        return g_NgpuSamplerHeap[idx].asOpaqueDescriptor<T>();

    case DescriptorKind.CombinedTextureSampler:
        return g_NgpuTextureHeap[idx].asOpaqueDescriptor<T>();

    case DescriptorKind.Texture:
        if (T.descriptorAccess == DescriptorAccess.Read)
            return g_NgpuTextureHeap[idx].asOpaqueDescriptor<T>();
        else
            return g_NgpuStorageImageHeap[idx].asOpaqueDescriptor<T>();

    case DescriptorKind.ConstantBuffer:
        return g_NgpuUniformHeap[idx].asOpaqueDescriptor<T>();

    case DescriptorKind.StorageBuffer:
        return g_NgpuStorageHeap[idx].asOpaqueDescriptor<T>();

    case DescriptorKind.UniformTexelBuffer:
        return g_NgpuStorageHeap[idx].asOpaqueDescriptor<T>();

    case DescriptorKind.StorageTexelBuffer:
        return g_NgpuStorageHeap[idx].asOpaqueDescriptor<T>();

    default:
        return g_NgpuStorageHeap[idx].asOpaqueDescriptor<T>();
    }
}

#else


export T getDescriptorFromHandle<T>(DescriptorHandle<T> handle) where T : IOpaqueDescriptor
{
    return defaultGetDescriptorFromHandle(handle);
}

#endif
