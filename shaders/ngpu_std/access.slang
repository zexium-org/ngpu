
implementing ngpu_std;


#if defined(__METAL__)
public typealias StorageBuffer<T> = Ptr<T, Access.ReadWrite, AddressSpace.Device>;
public typealias ReadOnlyBuffer<T> = Ptr<T, Access.Read, AddressSpace.Device>;
#elif defined(__CUDA__)
public typealias StorageBuffer<T> = RWStructuredBuffer<T>;
public typealias ReadOnlyBuffer<T> = StructuredBuffer<T>;
#else
public typealias StorageBuffer<T> = RWStructuredBuffer<T>;
public typealias ReadOnlyBuffer<T> = StructuredBuffer<T>;
public typealias ByteAddressView = RWByteAddressBuffer;
#endif

#if defined(__METAL__) || defined(__CUDA__)
void __ngpu_atomic_min(StorageBuffer<uint> buf, uint word_idx, uint value, out uint original) {
    InterlockedMin(buf[word_idx], value, original);
}
void __ngpu_atomic_max(StorageBuffer<uint> buf, uint word_idx, uint value, out uint original) {
    InterlockedMax(buf[word_idx], value, original);
}
void __ngpu_atomic_cmpxchg(StorageBuffer<uint> buf, uint word_idx, uint compare, uint value, out uint original) {
    InterlockedCompareExchange(buf[word_idx], compare, value, original);
}

/// RWByteAddressBuffer-compatible methods over a uint storage buffer: Metal rejects
/// `reinterpret<RWByteAddressBuffer>(ptr)`, CUDA has no byte-address Load/Store.
public struct ByteAddressView {
    StorageBuffer<uint> _ptr;

    [ForceInline]
    public __init(StorageBuffer<uint> ptr) { _ptr = ptr; }

    [ForceInline]
    public uint Load(uint addr) { return _ptr[addr >> 2u]; }

    [ForceInline]
    public void Store(uint addr, uint value) { _ptr[addr >> 2u] = value; }

    [ForceInline]
    public void InterlockedMin(uint addr, uint value, out uint original_value) {
        __ngpu_atomic_min(_ptr, addr >> 2u, value, original_value);
    }

    [ForceInline]
    public void InterlockedMax(uint addr, uint value, out uint original_value) {
        __ngpu_atomic_max(_ptr, addr >> 2u, value, original_value);
    }

    [ForceInline]
    public void InterlockedCompareExchange(uint addr, uint compare, uint value, out uint original_value) {
        __ngpu_atomic_cmpxchg(_ptr, addr >> 2u, compare, value, original_value);
    }
};
#endif

/// Read-write 2D texture, logical `T` over physical `S` (default `S = T`). CUDA may
/// specialize bindings to `DirectSpatial<float4, uint8_t4>` for `Rgba8Unorm`, injecting
/// matching overloads so `DirectSpatial<float4>` helpers keep working.
public struct DirectSpatial<T : ITexelElement, S : ITexelElement = T>
{
    RWTexture2D<S> _raw;

    [ForceInline]
    public __init(RWTexture2D<S> raw) { _raw = raw; }

    [ForceInline]
    public void GetDimensions(out uint width, out uint height) {
        _raw.GetDimensions(width, height);
    }
}

__generic<T : ITexelElement>
public extension DirectSpatial<T, T>
{
    public __subscript(int2 p) -> T
    {
        [ForceInline]
        get { return _raw[p]; }
        [ForceInline]
        set { _raw[p] = newValue; }
    }

    public __subscript(uint2 p) -> T
    {
        [ForceInline]
        get { return this[int2(int(p.x), int(p.y))]; }
        [ForceInline]
        set { this[int2(int(p.x), int(p.y))] = newValue; }
    }
}

#if defined(__CUDA__)
/// CUDA typed-UAV emulation: logical `float4` over an `Rgba8Unorm` surface.
public extension DirectSpatial<float4, uint8_t4>
{
    public __subscript(int2 p) -> float4
    {
        [ForceInline]
        get
        {
            uint8_t4 u = _raw[p];
            return float4(float(u.x), float(u.y), float(u.z), float(u.w)) * (1.0 / 255.0);
        }
        [ForceInline]
        set
        {
            float4 s = saturate(newValue);
            uint8_t4 u;
            u.x = uint8_t(round(s.x * 255.0));
            u.y = uint8_t(round(s.y * 255.0));
            u.z = uint8_t(round(s.z * 255.0));
            u.w = uint8_t(round(s.w * 255.0));
            _raw[p] = u;
        }
    }

    public __subscript(uint2 p) -> float4
    {
        [ForceInline]
        get { return this[int2(int(p.x), int(p.y))]; }
        [ForceInline]
        set { this[int2(int(p.x), int(p.y))] = newValue; }
    }
}

/// Back-compat name for older CUDA specialization tests.
public typealias DirectSpatialFloat4Rgba8View = DirectSpatial<float4, uint8_t4>;
#endif


static const uint NGPU_FRAME_TABLE_ROW_STRIDE = 32768;

/// Resolve `slot_k` for `dispatch_base`; selector/table slots come from `_rs1`/`_rs2`.
/// DX12/Vulkan: within-row offset plus a GPU-written selector cell for the row. Metal: the
/// CPU encodes the absolute offset in `dispatch_base`, avoiding the shared-selector race.
public uint ngpu_frame_table_index(uint dispatch_base, uint slot_k, uint selector_slot, uint table_slot)
{
#if defined(__WGSL__) || defined(__CUDA__)
    return 0;
#elif defined(__METAL__)
    return ngpu_scattered<uint>(table_slot)[dispatch_base + slot_k];
#else
    uint sel = ngpu_scattered<uint>(selector_slot)[0];
    uint row_offset = sel * NGPU_FRAME_TABLE_ROW_STRIDE + dispatch_base + slot_k;
    return ngpu_scattered<uint>(table_slot)[row_offset];
#endif
}

#ifdef __SPIRV__

public T ngpu_broadcast<T>(uint slot)
{
    return g_NgpuUniformHeap[slot].asOpaqueDescriptor<ConstantBuffer<T>>();
}

public StorageBuffer<T> ngpu_scattered<T>(uint slot)
{
    return g_NgpuStorageHeap[slot].asOpaqueDescriptor<RWStructuredBuffer<T>>();
}

public ReadOnlyBuffer<T> ngpu_buf_ro<T>(uint slot)
{
    return g_NgpuStorageHeap[slot].asOpaqueDescriptor<StructuredBuffer<T>>();
}

public ByteAddressView ngpu_byte_address(uint slot)
{
    return g_NgpuStorageHeap[slot].asOpaqueDescriptor<RWByteAddressBuffer>();
}

public Texture2D<T> ngpu_interpolated<T : ITexelElement>(uint slot)
{
    return g_NgpuTextureHeap[slot].asOpaqueDescriptor<Texture2D<T>>();
}

public DirectSpatial<T> ngpu_direct_spatial<T : ITexelElement>(uint slot)
{
    return DirectSpatial<T>(g_NgpuStorageImageHeap[slot].asOpaqueDescriptor<RWTexture2D<T>>());
}

public SamplerState ngpu_filter(uint slot)
{
    return g_NgpuSamplerHeap[slot].asOpaqueDescriptor<SamplerState>();
}

#if defined(NGPU_RAY_QUERY)
public RaytracingAccelerationStructure ngpu_accel(uint slot)
{
    return g_NgpuAccelHeap[slot].asOpaqueDescriptor<RaytracingAccelerationStructure>();
}
#endif

#elif defined(__DX12__)

public T ngpu_broadcast<T>(uint slot)
{
    DescriptorHandle<ConstantBuffer<T>> handle;
    handle = DescriptorHandle<ConstantBuffer<T>>(uint2(slot, 0));
    return *handle;
}

public StorageBuffer<T> ngpu_scattered<T>(uint slot)
{
    DescriptorHandle<RWStructuredBuffer<T>> handle;
    handle = DescriptorHandle<RWStructuredBuffer<T>>(uint2(slot, 0));
    return *handle;
}

public ReadOnlyBuffer<T> ngpu_buf_ro<T>(uint slot)
{
    DescriptorHandle<StructuredBuffer<T>> handle;
    handle = DescriptorHandle<StructuredBuffer<T>>(uint2(slot, 0));
    return *handle;
}

public ByteAddressView ngpu_byte_address(uint slot)
{
    DescriptorHandle<RWByteAddressBuffer> handle;
    handle = DescriptorHandle<RWByteAddressBuffer>(uint2(slot, 0));
    return *handle;
}

public Texture2D<T> ngpu_interpolated<T : ITexelElement>(uint slot)
{
    DescriptorHandle<Texture2D<T>> handle;
    handle = DescriptorHandle<Texture2D<T>>(uint2(slot, 0));
    return *handle;
}

public DirectSpatial<T> ngpu_direct_spatial<T : ITexelElement>(uint slot)
{
    DescriptorHandle<RWTexture2D<T>> handle;
    handle = DescriptorHandle<RWTexture2D<T>>(uint2(slot, 0));
    return DirectSpatial<T>(*handle);
}

public SamplerState ngpu_filter(uint slot)
{
    DescriptorHandle<SamplerState> handle;
    handle = DescriptorHandle<SamplerState>(uint2(slot, 0));
    return *handle;
}

#if defined(NGPU_RAY_QUERY)
public RaytracingAccelerationStructure ngpu_accel(uint slot)
{
    DescriptorHandle<RaytracingAccelerationStructure> handle;
    handle = DescriptorHandle<RaytracingAccelerationStructure>(uint2(slot, 0));
    return *handle;
}
#endif

#elif defined(__METAL__)


public T ngpu_broadcast<T>(uint slot)
{
    uint* basePtr = gNgpu.uniformBuffers[slot];
    return ((Ptr<T, Access.ReadWrite, AddressSpace.Device>)basePtr)[0];
}

public StorageBuffer<T> ngpu_scattered<T>(uint slot)
{
    uint* basePtr = gNgpu.storageBuffers[slot];
    return (Ptr<T, Access.ReadWrite, AddressSpace.Device>)basePtr;
}

public ReadOnlyBuffer<T> ngpu_buf_ro<T>(uint slot)
{
    uint* basePtr = gNgpu.storageBuffers[slot];
    return (Ptr<T, Access.Read, AddressSpace.Device>)basePtr;
}

public ByteAddressView ngpu_byte_address(uint slot)
{
    return ByteAddressView(ngpu_scattered<uint>(slot));
}

/// Argument-buffer texture fields are stored as `float4`; every supported
/// texture format is float-family, so in MSL the stored handle and the
/// requested `Texture2D<T>` are the same `texture2d<float, access::sample>`
/// type regardless of texel arity. `reinterpret` would emit an `as_type`
/// cast through `uint2`, which the Metal compiler rejects for texture
/// handles, so pass the handle through unchanged.
Texture2D<T> __ngpu_texture_handle<T : ITexelElement>(Texture2D<float4> tex)
{
    __target_switch
    {
    case metal: __intrinsic_asm "$0";
    default: return reinterpret<Texture2D<T>>(tex);
    }
}

/// The storage array is declared sampled (see bindless_resources.slang).
/// In MSL the argument buffer lives in `constant` address space, and the
/// sampled-to-read_write texture conversion operator is not
/// `constant`-qualified, so converting the constant-space handle directly
/// does not compile. Texture handles have no copy constructor either, so
/// the handle cannot be copied to thread space with a constructor call.
/// A prelude helper function takes the handle by value into a thread-space
/// parameter, where the conversion operator applies.
RWTexture2D<T> __ngpu_storage_image_handle<T : ITexelElement>(Texture2D<float4> tex)
{
    __target_switch
    {
    case metal:
        __requirePrelude(R"(
            texture2d<float, access::read_write> __ngpu_storage_image_cast(
                texture2d<float, access::sample> tex)
            {
                return texture2d<float, access::read_write>(tex);
            }
        )");
        __intrinsic_asm "__ngpu_storage_image_cast($0)";
    default: return reinterpret<RWTexture2D<T>>(tex);
    }
}

public Texture2D<T> ngpu_interpolated<T : ITexelElement>(uint slot)
{
    return __ngpu_texture_handle<T>(gNgpu.textures[slot]);
}

public DirectSpatial<T> ngpu_direct_spatial<T : ITexelElement>(uint slot)
{
    return DirectSpatial<T>(__ngpu_storage_image_handle<T>(gNgpu.storageImages[slot]));
}

public SamplerState ngpu_filter(uint slot)
{
    return gNgpu.samplers[slot];
}

public RaytracingAccelerationStructure ngpu_accel(uint slot)
{
    return gNgpu.accelerationStructures[slot];
}

#elif defined(__CUDA__)


#endif


/// Read/write storage buffer; field writes work directly (`data[i].field = v`).
public typealias Scattered<T> = StorageBuffer<T>;

/// Read-only storage buffer, indexed with `buf[i]`.
public typealias BufRO<T> = ReadOnlyBuffer<T>;

/// Hardware-filtered 2D texture with native `Texture2D` methods.
public typealias Interpolated<T : ITexelElement> = Texture2D<T>;


/// Byte-address buffer: native on SPIRV/DX12, uint-storage wrapper on Metal/CUDA.
public typealias ByteAddress = ByteAddressView;

/// Sampler state for texture `.Sample(filter, uv)`.
public typealias Filter = SamplerState;

#if defined(NGPU_RAY_QUERY)
/// Top-level acceleration structure for inline `RayQuery`.
public typealias Accel = RaytracingAccelerationStructure;
#endif

/// Via `GetDimensions` on SPIR-V/DX12. Metal/CUDA/WebGPU expose no portable length on
/// pointer descriptors; pass an explicit count there.
public uint ngpu_buf_len<T>(Scattered<T> buf)
{
#if defined(__METAL__) || defined(__CUDA__) || defined(__WGSL__)
    return 0xFFFFFFFFu;
#else
    uint count;
    uint stride;
    buf.GetDimensions(count, stride);
    return count;
#endif
}

public uint ngpu_buf_len<T>(BufRO<T> buf)
{
#if defined(__METAL__) || defined(__CUDA__) || defined(__WGSL__)
    return 0xFFFFFFFFu;
#else
    uint count;
    uint stride;
    buf.GetDimensions(count, stride);
    return count;
#endif
}


public struct ThreadId {
    public uint x;
    public uint y;
    public uint z;
    public __init(uint3 v) { x = v.x; y = v.y; z = v.z; }
    public property uint2 xy { get { return uint2(x, y); } }
    public property uint2 xz { get { return uint2(x, z); } }
    public property uint2 yz { get { return uint2(y, z); } }
    public property uint3 xyz { get { return uint3(x, y, z); } }
}

public struct GroupThreadId {
    public uint x;
    public uint y;
    public uint z;
    public __init(uint3 v) { x = v.x; y = v.y; z = v.z; }
    public property uint2 xy { get { return uint2(x, y); } }
    public property uint2 xz { get { return uint2(x, z); } }
    public property uint2 yz { get { return uint2(y, z); } }
    public property uint3 xyz { get { return uint3(x, y, z); } }
}

public struct GroupId {
    public uint x;
    public uint y;
    public uint z;
    public __init(uint3 v) { x = v.x; y = v.y; z = v.z; }
    public property uint2 xy { get { return uint2(x, y); } }
    public property uint2 xz { get { return uint2(x, z); } }
    public property uint2 yz { get { return uint2(y, z); } }
    public property uint3 xyz { get { return uint3(x, y, z); } }
}

public struct VertexId {
    public uint value;
    public __init(uint v) { value = v; }
}

public struct InstanceId {
    public uint value;
    public __init(uint v) { value = v; }
}

public struct IsFrontFace {
    public bool value;
    public __init(bool v) { value = v; }
}

public uint3 ngpu_dispatch_rays_index() {
    __target_switch
    {
    case hlsl: __intrinsic_asm "DispatchRaysIndex";
    case glsl: __intrinsic_asm "(gl_LaunchIDEXT)";
    case spirv:
        return spirv_asm
        {
            result:$$uint3 = OpLoad builtin(LaunchIdKHR:uint3);
        };
    default:
        return uint3(0);
    }
}

public uint3 ngpu_dispatch_rays_dimensions() {
    __target_switch
    {
    case hlsl: __intrinsic_asm "DispatchRaysDimensions";
    case glsl: __intrinsic_asm "(gl_LaunchSizeEXT)";
    case spirv:
        return spirv_asm
        {
            result:$$uint3 = OpLoad builtin(LaunchSizeKHR:uint3);
        };
    default:
        return uint3(0);
    }
}

public struct DispatchRaysIndex {
    public uint x;
    public uint y;
    public uint z;
    public __init(uint3 v) { x = v.x; y = v.y; z = v.z; }
    public property uint2 xy { get { return uint2(x, y); } }
    public property uint3 xyz { get { return uint3(x, y, z); } }
}

public struct DispatchRaysDimensions {
    public uint x;
    public uint y;
    public uint z;
    public __init(uint3 v) { x = v.x; y = v.y; z = v.z; }
    public property uint3 xyz { get { return uint3(x, y, z); } }
}
