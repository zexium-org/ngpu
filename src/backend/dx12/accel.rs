//! DXR 1.1 acceleration structures and `BuildRaytracingAccelerationStructure`.

use super::barriers;
use super::cast::saturating_u32;
use super::submit_session::Dx12SubmitScope;
use super::types::{AccelState, Dx12State};
use super::{AccelerationStructureHandle, DeviceHandle};
use crate::backend::{AccelBuildCommand, GpuAccelCreate};
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context, Result};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
    D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC_ALL,
    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
    D3D12_BARRIER_SYNC_RAYTRACING, D3D12_BUFFER_BARRIER,
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0, D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, D3D12_ELEMENTS_LAYOUT_ARRAY,
    D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD, D3D12_MEMORY_POOL_UNKNOWN,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL, D3D12_RAYTRACING_GEOMETRY_DESC,
    D3D12_RAYTRACING_GEOMETRY_DESC_0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
    D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC, D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
    D3D12_RAYTRACING_INSTANCE_DESC, D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_RESOURCE_FLAGS,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_RESOURCE_STATES,
    D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_0,
    D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    ID3D12Device10, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList4,
    ID3D12GraphicsCommandList7, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::core::Interface;

const fn default_heap() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    }
}

const fn upload_heap() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    }
}

fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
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

fn create_committed(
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

fn write_as_srv(ld: &super::types::LogicalDevice, gpu_va: u64, offset: u32) {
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

fn dummy_triangle_geom(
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

struct AccelPrebuild {
    is_tlas: bool,
    sizes: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    max_primitives: u32,
    max_vertices: u32,
    vertex_stride: u32,
}

fn prebuild_for_desc(device: &ID3D12Device10, desc: &GpuAccelCreate) -> Result<AccelPrebuild> {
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

fn rt_trace_enabled() -> bool {
    super::rt_trace_enabled()
}

pub(super) fn create(
    state: &Dx12State,
    device_handle: DeviceHandle,
    desc: &GpuAccelCreate,
) -> Result<AccelerationStructureHandle> {
    let ld = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?
        .clone();
    let raytracing_tier = state
        .adapters
        .iter()
        .find(|a| a.adapter_id == ld.adapter_id)
        .map_or(0, |a| a.gpu.raytracing_tier);
    anyhow::ensure!(
        state
            .adapters
            .iter()
            .find(|a| a.adapter_id == ld.adapter_id)
            .is_some_and(|a| a.gpu.has_dxr()),
        "DX12 adapter has no DXR acceleration structures (raytracing tier {raytracing_tier})"
    );

    let AccelPrebuild {
        is_tlas,
        sizes,
        max_primitives,
        max_vertices,
        vertex_stride,
    } = prebuild_for_desc(&ld.device, desc)?;

    let as_res = create_committed(
        &ld.device,
        default_heap(),
        buffer_desc(
            sizes.ResultDataMaxSizeInBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
        ),
        // Resources flagged RAYTRACING_ACCELERATION_STRUCTURE must be created
        // in (and remain in) this state; COMMON is invalid for them.
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
    )?;
    let scratch = create_committed(
        &ld.device,
        default_heap(),
        buffer_desc(
            sizes.ScratchDataSizeInBytes.max(256),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ),
        D3D12_RESOURCE_STATE_COMMON,
    )?;
    let gpu_va = unsafe { as_res.GetGPUVirtualAddress() };
    if rt_trace_enabled() {
        eprintln!(
            "[ngpu dx12 rt] create {} tier={} result={} scratch={} va={gpu_va:#x}",
            if is_tlas { "tlas" } else { "blas" },
            raytracing_tier,
            sizes.ResultDataMaxSizeInBytes,
            sizes.ScratchDataSizeInBytes,
        );
    }

    let handle = state.resources.accels.write_unpoisoned().alloc_handle();
    let bindless_offset = {
        let offset = ld.resource_registry.register_accel(handle);
        write_as_srv(&ld, gpu_va, offset);
        Some(offset)
    };

    state.resources.accels.write_unpoisoned().entries.insert(
        handle,
        AccelState {
            device_handle,
            is_tlas,
            resource: as_res,
            gpu_va,
            bindless_offset,
            scratch,
            max_primitives,
            max_vertices,
            vertex_stride,
            built: std::sync::atomic::AtomicBool::new(false),
        },
    );
    super::compute::dump_info_queue(&ld.device, "accel create");
    Ok(handle)
}

pub(super) fn destroy(state: &Dx12State, handle: AccelerationStructureHandle) {
    let Some(accel) = state
        .resources
        .accels
        .write_unpoisoned()
        .entries
        .remove(&handle)
    else {
        return;
    };
    let Some(ld) = state.devices.logical.get(&accel.device_handle) else {
        return;
    };
    let ctx_h = super::context::destroy_attribution_context(state, accel.device_handle);
    let base = super::context::reclamation_requirements(state, accel.device_handle, ctx_h);
    let requirements = {
        let registry = ld.descriptors.lock_unpoisoned();
        registry.bindless_retirement_requirements_for_accel(handle, base)
    };
    ld.deletion_queue.lock_unpoisoned().queue(
        requirements,
        super::types::PendingDeletion::Accel {
            accel_handle: handle,
            resource: accel.resource,
            scratch: accel.scratch,
        },
    );
}

pub(super) fn bindless_index(
    state: &Dx12State,
    handle: AccelerationStructureHandle,
) -> Option<u32> {
    state
        .resources
        .accels
        .read_unpoisoned()
        .entries
        .get(&handle)
        .and_then(|a| a.bindless_offset)
}

/// Tables and command lists shared by the build recorders of one `record_build_list` call.
struct BuildEnv<'a> {
    device: &'a ID3D12Device10,
    cl4: &'a ID3D12GraphicsCommandList4,
    cl7: &'a ID3D12GraphicsCommandList7,
    buffers: &'a super::types::BufferTable,
    accels: &'a super::types::AccelTable,
}

/// Source geometry of a triangle BLAS build.
struct TriangleSource {
    vertex_buffer: super::BufferHandle,
    vertex_offset: u64,
    vertex_count: u32,
    vertex_stride: u32,
    index_buffer: Option<super::BufferHandle>,
    index_offset: u64,
    index_count: u32,
}

/// Record an AS build onto an already-open compute/direct list.
///
/// `geom_keep` holds CPU `pGeometryDescs` until the command list is `Close()`d.
#[expect(clippy::vec_box)]
pub(super) fn record_build_list(
    scope: &Dx12SubmitScope<'_>,
    cl: &ID3D12GraphicsCommandList,
    cl7: &ID3D12GraphicsCommandList7,
    build: &AccelBuildCommand,
    geom_keep: &mut Vec<Box<D3D12_RAYTRACING_GEOMETRY_DESC>>,
    pending_deletions: &mut Vec<super::types::PendingDeletion>,
) -> Result<()> {
    let cl4: ID3D12GraphicsCommandList4 = cl
        .cast()
        .context("BuildRaytracingAccelerationStructure needs CL4")?;
    let buffers = scope.buffers().read_unpoisoned();
    let accels = scope.accels().read_unpoisoned();
    let env = BuildEnv {
        device: &scope.ld().device,
        cl4: &cl4,
        cl7,
        buffers: &buffers,
        accels: &accels,
    };
    let result = match build {
        AccelBuildCommand::BlasTriangles {
            dest,
            vertex_buffer,
            vertex_offset,
            vertex_count,
            vertex_stride,
            index_buffer,
            index_offset,
            index_count,
        } => {
            let source = TriangleSource {
                vertex_buffer: *vertex_buffer,
                vertex_offset: *vertex_offset,
                vertex_count: *vertex_count,
                vertex_stride: *vertex_stride,
                index_buffer: *index_buffer,
                index_offset: *index_offset,
                index_count: *index_count,
            };
            record_blas_triangles(&env, *dest, &source, geom_keep)
        }
        AccelBuildCommand::Tlas { dest, instances } => {
            record_tlas(&env, *dest, instances, pending_deletions)
        }
    };
    drop(buffers);
    drop(accels);
    super::compute::dump_info_queue(
        &scope.ld().device,
        match build {
            AccelBuildCommand::BlasTriangles { .. } => "record BLAS build",
            AccelBuildCommand::Tlas { .. } => "record TLAS build",
        },
    );
    result
}

/// Acceleration-structure resources rest in `AS_READ` access (their creation
/// state), before the first build and between rebuilds alike.
const fn as_access_before() -> D3D12_BARRIER_ACCESS {
    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
}

/// Barriers before a build: build input, scratch, and destination AS.
fn pre_build_barriers(
    input: Option<(&ID3D12Resource, D3D12_BARRIER_ACCESS)>,
    dest_as: &AccelState,
    dest_access_before: D3D12_BARRIER_ACCESS,
) -> Vec<D3D12_BUFFER_BARRIER> {
    let mut out = Vec::with_capacity(3);
    if let Some((input, input_access_before)) = input {
        out.push(barriers::buffer_barrier_full(
            input,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            input_access_before,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        ));
    }
    out.extend([
        barriers::buffer_barrier_full(
            &dest_as.scratch,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_ACCESS_COMMON,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        ),
        barriers::buffer_barrier_full(
            &dest_as.resource,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            dest_access_before,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
        ),
    ]);
    out
}

/// Barriers after a build: destination becomes readable, scratch is released.
fn post_build_barriers(dest_as: &AccelState) -> [D3D12_BUFFER_BARRIER; 2] {
    [
        barriers::buffer_barrier_full(
            &dest_as.resource,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_SYNC(
                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
                    | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
                    | D3D12_BARRIER_SYNC_RAYTRACING.0,
            ),
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
        ),
        barriers::buffer_barrier_full(
            &dest_as.scratch,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_COMMON,
        ),
    ]
}

/// Records `buffer_barriers` on `cl7`, then releases the resource references they hold.
fn submit_barriers(cl7: &ID3D12GraphicsCommandList7, buffer_barriers: &mut [D3D12_BUFFER_BARRIER]) {
    unsafe {
        barriers::barrier_buffers(cl7, buffer_barriers);
        barriers::drop_buffer_barriers(buffer_barriers);
    }
}

/// Records the build of `dest_as` from `inputs`.
fn issue_build(
    env: &BuildEnv<'_>,
    dest_as: &AccelState,
    inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
) {
    let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: unsafe { dest_as.resource.GetGPUVirtualAddress() },
        Inputs: inputs,
        SourceAccelerationStructureData: 0,
        ScratchAccelerationStructureData: unsafe { dest_as.scratch.GetGPUVirtualAddress() },
    };
    if rt_trace_enabled() {
        eprintln!(
            "[ngpu dx12 rt] build type={} flags={} num_descs={} layout={} \
             dest={:#x} (align {}) scratch={:#x} (align {}) descs={:#x}",
            desc.Inputs.Type.0,
            desc.Inputs.Flags.0,
            desc.Inputs.NumDescs,
            desc.Inputs.DescsLayout.0,
            desc.DestAccelerationStructureData,
            desc.DestAccelerationStructureData % 256,
            desc.ScratchAccelerationStructureData,
            desc.ScratchAccelerationStructureData % 256,
            // SAFETY: union read for diagnostics only; both arms are addresses.
            unsafe { desc.Inputs.Anonymous.InstanceDescs },
        );
    }
    unsafe {
        env.cl4
            .BuildRaytracingAccelerationStructure(&raw const desc, None);
    };
}

/// Validates a triangle build against the BLAS's create-time limits.
fn validate_triangle_build(dest_as: &AccelState, source: &TriangleSource) -> Result<()> {
    anyhow::ensure!(!dest_as.is_tlas, "build_blas destination is a TLAS");
    anyhow::ensure!(
        source.vertex_count <= dest_as.max_vertices,
        "build_blas vertex_count {} exceeds create-time max_vertices {}",
        source.vertex_count,
        dest_as.max_vertices
    );
    anyhow::ensure!(
        source.vertex_stride == dest_as.vertex_stride,
        "build_blas vertex_stride {} does not match create-time stride {}",
        source.vertex_stride,
        dest_as.vertex_stride
    );
    let primitive_count = if source.index_count > 0 {
        anyhow::ensure!(
            source.index_count.is_multiple_of(3),
            "build_blas index_count {} is not a multiple of 3",
            source.index_count
        );
        source.index_count / 3
    } else {
        source.vertex_count / 3
    };
    anyhow::ensure!(
        primitive_count <= dest_as.max_primitives,
        "build_blas primitive count {primitive_count} exceeds create-time max_triangles {}",
        dest_as.max_primitives
    );
    Ok(())
}

/// Geometry descriptor for `source`; `index` is the resolved index buffer, if any.
fn triangle_geometry(
    dest_as: &AccelState,
    source: &TriangleSource,
    vertex_buffer: &ID3D12Resource,
    index: Option<&super::types::BufferState>,
) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    let mut geom = dummy_triangle_geom(
        dest_as.max_vertices,
        dest_as.max_primitives,
        source.vertex_stride,
        index.is_some(),
    );
    let vaddr = unsafe { vertex_buffer.GetGPUVirtualAddress() } + source.vertex_offset;
    geom.Anonymous.Triangles.VertexBuffer.StartAddress = vaddr;
    geom.Anonymous.Triangles.VertexBuffer.StrideInBytes = u64::from(source.vertex_stride);
    geom.Anonymous.Triangles.VertexCount = source.vertex_count;
    if let Some(idx) = index {
        geom.Anonymous.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
        geom.Anonymous.Triangles.IndexCount = source.index_count;
        geom.Anonymous.Triangles.IndexBuffer =
            unsafe { idx.resource.GetGPUVirtualAddress() } + source.index_offset;
    }
    geom
}

#[expect(clippy::vec_box)]
fn record_blas_triangles(
    env: &BuildEnv<'_>,
    dest: AccelerationStructureHandle,
    source: &TriangleSource,
    geom_keep: &mut Vec<Box<D3D12_RAYTRACING_GEOMETRY_DESC>>,
) -> Result<()> {
    let dest_as = env.accels.entries.get(&dest).context("invalid BLAS")?;
    validate_triangle_build(dest_as, source)?;
    let vb = env
        .buffers
        .entries
        .get(&source.vertex_buffer)
        .context("invalid vertex buffer")?;
    let index = source
        .index_buffer
        .map(|h| env.buffers.entries.get(&h).context("invalid index buffer"))
        .transpose()?;

    let rebuild = dest_as.built.load(std::sync::atomic::Ordering::Relaxed);
    // First build: geometry buffers rest in the broad access left by the
    // create_buffer_init copy. Rebuild: previous build left SHADER_RESOURCE.
    let geom_access_before = if rebuild {
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE
    } else {
        D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
                | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
        )
    };
    let mut pre = pre_build_barriers(
        Some((&vb.resource, geom_access_before)),
        dest_as,
        as_access_before(),
    );
    if let Some(idx) = index {
        pre.push(barriers::buffer_barrier_full(
            &idx.resource,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            geom_access_before,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        ));
    }
    submit_barriers(env.cl7, &mut pre);

    geom_keep.push(Box::new(triangle_geometry(
        dest_as,
        source,
        &vb.resource,
        index,
    )));
    let Some(geom) = geom_keep.last() else {
        anyhow::bail!("geometry list empty after push");
    };
    issue_build(
        env,
        dest_as,
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: geom.as_ref(),
            },
        },
    );
    submit_barriers(env.cl7, &mut post_build_barriers(dest_as));
    dest_as
        .built
        .store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

fn pack_instance(
    inst: &crate::backend::AccelInstanceRecord,
    blas: &AccelState,
) -> D3D12_RAYTRACING_INSTANCE_DESC {
    D3D12_RAYTRACING_INSTANCE_DESC {
        Transform: inst.transform,
        _bitfield1: (inst.custom_index & 0x00ff_ffff) | (u32::from(inst.mask) << 24),
        _bitfield2: (D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE.0 as u32) << 24,
        AccelerationStructure: blas.gpu_va,
    }
}

/// Uploads packed instance descriptors into a new upload-heap buffer.
fn upload_instances(
    device: &ID3D12Device10,
    packed: &[D3D12_RAYTRACING_INSTANCE_DESC],
) -> Result<ID3D12Resource> {
    let byte_len = std::mem::size_of_val(packed);
    let resource = create_committed(
        device,
        upload_heap(),
        buffer_desc(byte_len as u64, D3D12_RESOURCE_FLAG_NONE),
        D3D12_RESOURCE_STATE_GENERIC_READ,
    )?;
    let mut mapped = std::ptr::null_mut();
    unsafe { resource.Map(0, None, Some(&raw mut mapped)) }?;
    unsafe {
        std::ptr::copy_nonoverlapping(packed.as_ptr().cast::<u8>(), mapped.cast::<u8>(), byte_len);
    }
    unsafe { resource.Unmap(0, None) };
    Ok(resource)
}

fn record_tlas(
    env: &BuildEnv<'_>,
    dest: AccelerationStructureHandle,
    instances: &[crate::backend::AccelInstanceRecord],
    pending_deletions: &mut Vec<super::types::PendingDeletion>,
) -> Result<()> {
    let dest_as = env.accels.entries.get(&dest).context("invalid TLAS")?;
    anyhow::ensure!(dest_as.is_tlas, "build_tlas destination is a BLAS");
    anyhow::ensure!(
        saturating_u32(instances.len()) <= dest_as.max_primitives,
        "build_tlas instance count {} exceeds create-time max {}",
        instances.len(),
        dest_as.max_primitives
    );
    let blases = instances
        .iter()
        .map(|inst| {
            env.accels
                .entries
                .get(&inst.blas)
                .context("invalid instance BLAS")
        })
        .collect::<Result<Vec<_>>>()?;
    let packed: Vec<_> = instances
        .iter()
        .zip(&blases)
        .map(|(inst, blas)| pack_instance(inst, blas))
        .collect();
    let inst_res = upload_instances(env.device, &packed)?;
    let inst_va = unsafe { inst_res.GetGPUVirtualAddress() };

    // Instance descriptors live on the upload heap (GENERIC_READ); upload
    // resources cannot transition, so no input barrier.
    let mut pre = pre_build_barriers(None, dest_as, as_access_before());
    pre.extend(blases.iter().map(|blas| {
        barriers::buffer_barrier_full(
            &blas.resource,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
        )
    }));
    submit_barriers(env.cl7, &mut pre);

    issue_build(
        env,
        dest_as,
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
            NumDescs: saturating_u32(instances.len()),
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: inst_va,
            },
        },
    );
    submit_barriers(env.cl7, &mut post_build_barriers(dest_as));
    dest_as
        .built
        .store(true, std::sync::atomic::Ordering::Relaxed);
    pending_deletions.push(super::types::PendingDeletion::StandaloneResource(inst_res));
    Ok(())
}
