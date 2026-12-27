use crate::backend::GpuAccelCreate;
use anyhow::{Context, Result};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, D3D12_ELEMENTS_LAYOUT_ARRAY,
    D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD, D3D12_MEMORY_POOL_UNKNOWN, D3D12_MIP_REGION,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL, D3D12_RAYTRACING_GEOMETRY_DESC,
    D3D12_RAYTRACING_GEOMETRY_DESC_0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
    D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC, D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_RESOURCE_FLAGS,
    D3D12_RESOURCE_STATES, D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_0,
    D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    ID3D12Device10, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};

pub(super) const fn default_heap() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    }
}

pub(super) const fn upload_heap() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    }
}

pub(super) fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    }
}

pub(super) fn create_committed(
    device: &ID3D12Device10,
    heap: D3D12_HEAP_PROPERTIES,
    desc: D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Result<ID3D12Resource> {
    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &raw const heap,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            state,
            None,
            &raw mut resource,
        )
    }
    .context("CreateCommittedResource (accel)")?;
    resource.context("CreateCommittedResource returned null")
}

/// Creates an acceleration-structure buffer through the enhanced-barrier
/// creation API. The device requires enhanced barriers, and a buffer created
/// in the legacy `RAYTRACING_ACCELERATION_STRUCTURE` state may not be
/// referenced by an enhanced barrier until it transitions to `COMMON` —
/// which an AS buffer can never do (`COMMON` is invalid `AccessAfter` for
/// it). That left the build destination in an incompatible access state
/// (debug-layer 1332 at `BuildRaytracingAccelerationStructure`) even though
/// the pre-build barrier itself was spec-legal. The raytracing spec's
/// enhanced-barrier form is `CreateCommittedResource3` with
/// `D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE` (plus
/// `ALLOW_UNORDERED_ACCESS`) and initial layout `UNDEFINED`.
pub(super) fn create_as_resource(device: &ID3D12Device10, size: u64) -> Result<ID3D12Resource> {
    let heap = default_heap();
    let desc = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource3(
            &raw const heap,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            None,
            None::<&windows::Win32::Graphics::Direct3D12::ID3D12ProtectedResourceSession>,
            None,
            &raw mut resource,
        )
    }
    .context("CreateCommittedResource3 (accel)")?;
    resource.context("CreateCommittedResource3 returned null")
}

pub(super) fn write_as_srv(ld: &super::super::types::LogicalDevice, gpu_va: u64, offset: u32) {
    let mut cpu = unsafe { ld.cbv_srv_uav_heap.GetCPUDescriptorHandleForHeapStart() };
    cpu.ptr += (offset * ld.cbv_srv_uav_descriptor_size) as usize;
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                Location: gpu_va,
            },
        },
    };
    unsafe {
        ld.device
            .CreateShaderResourceView(None, Some(&raw const srv), cpu);
    }
}

pub(super) fn dummy_triangle_geom(
    max_vertices: u32,
    max_triangles: u32,
    vertex_stride: u32,
    indexed: bool,
) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: 0,
                IndexFormat: if indexed {
                    DXGI_FORMAT_R32_UINT
                } else {
                    DXGI_FORMAT_UNKNOWN
                },
                VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                IndexCount: if indexed {
                    max_triangles.saturating_mul(3)
                } else {
                    0
                },
                VertexCount: max_vertices,
                IndexBuffer: 0,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: 0,
                    StrideInBytes: u64::from(vertex_stride),
                },
            },
        },
    }
}

fn prebuild_sizes(
    device: &ID3D12Device10,
    ty: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE,
    geom: Option<&D3D12_RAYTRACING_GEOMETRY_DESC>,
    instance_count: u32,
) -> Result<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO> {
    let mut inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: ty,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
        NumDescs: if ty == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL {
            instance_count
        } else {
            1
        },
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0::default(),
    };
    if let Some(geom) = geom {
        inputs.Anonymous.pGeometryDescs = geom;
    }
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    unsafe {
        device.GetRaytracingAccelerationStructurePrebuildInfo(&raw const inputs, &raw mut info);
    }
    anyhow::ensure!(
        info.ResultDataMaxSizeInBytes > 0,
        "DX12 AS prebuild returned zero size"
    );
    Ok(info)
}

pub(super) struct AccelPrebuild {
    pub(super) is_tlas: bool,
    pub(super) sizes: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    pub(super) max_primitives: u32,
    pub(super) max_vertices: u32,
    pub(super) vertex_stride: u32,
}

pub(super) fn prebuild_for_desc(
    device: &ID3D12Device10,
    desc: &GpuAccelCreate,
) -> Result<AccelPrebuild> {
    let (is_tlas, sizes, max_primitives, max_vertices, vertex_stride) = match *desc {
        GpuAccelCreate::BlasTriangles {
            max_triangles,
            max_vertices,
            vertex_stride,
        } => {
            let geom_indexed =
                dummy_triangle_geom(max_vertices, max_triangles, vertex_stride, true);
            let geom_list = dummy_triangle_geom(max_vertices, max_triangles, vertex_stride, false);
            let sizes_i = prebuild_sizes(
                device,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Some(&geom_indexed),
                0,
            )?;
            let sizes_n = prebuild_sizes(
                device,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Some(&geom_list),
                0,
            )?;
            let sizes = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
                ResultDataMaxSizeInBytes: sizes_i
                    .ResultDataMaxSizeInBytes
                    .max(sizes_n.ResultDataMaxSizeInBytes),
                ScratchDataSizeInBytes: sizes_i
                    .ScratchDataSizeInBytes
                    .max(sizes_n.ScratchDataSizeInBytes),
                UpdateScratchDataSizeInBytes: sizes_i
                    .UpdateScratchDataSizeInBytes
                    .max(sizes_n.UpdateScratchDataSizeInBytes),
            };
            (false, sizes, max_triangles, max_vertices, vertex_stride)
        }
        GpuAccelCreate::Tlas { max_instances } => {
            let sizes = prebuild_sizes(
                device,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                None,
                max_instances,
            )?;
            (true, sizes, max_instances, 0, 0)
        }
    };

    Ok(AccelPrebuild {
        is_tlas,
        sizes,
        max_primitives,
        max_vertices,
        vertex_stride,
    })
}

pub(super) fn rt_trace_enabled() -> bool {
    super::super::rt_trace_enabled()
}
