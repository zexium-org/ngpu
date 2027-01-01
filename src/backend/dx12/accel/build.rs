use super::super::barriers;
use super::super::submit_session::Dx12SubmitScope;
use super::super::types::AccelState;
use super::common::rt_trace_enabled;
use super::record::{record_blas_triangles, record_tlas};
use crate::backend::AccelBuildCommand;
use crate::sync::RwLockExt;
use anyhow::{Context, Result};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON,
    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
    D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_ALL_SHADING,
    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_BARRIER_SYNC_RAYTRACING,
    D3D12_BUFFER_BARRIER, D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS, D3D12_RAYTRACING_GEOMETRY_DESC,
    ID3D12Device10, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList4,
    ID3D12GraphicsCommandList7, ID3D12Resource,
};
use windows::core::Interface;

pub(super) struct BuildEnv<'a> {
    pub(super) device: &'a ID3D12Device10,
    pub(super) cl4: &'a ID3D12GraphicsCommandList4,
    pub(super) cl7: &'a ID3D12GraphicsCommandList7,
    pub(super) buffers: &'a super::super::types::BufferTable,
    pub(super) accels: &'a super::super::types::AccelTable,
}

pub(super) struct TriangleSource {
    pub(super) vertex_buffer: super::super::BufferHandle,
    pub(super) vertex_offset: u64,
    pub(super) vertex_count: u32,
    pub(super) vertex_stride: u32,
    pub(super) index_buffer: Option<super::super::BufferHandle>,
    pub(super) index_offset: u64,
    pub(super) index_count: u32,
}

/// `geom_keep` holds CPU `pGeometryDescs` until the command list is `Close()`d.
#[expect(clippy::vec_box)]
pub(in crate::backend::dx12) fn record_build_list(
    scope: &Dx12SubmitScope<'_>,
    cl: &ID3D12GraphicsCommandList,
    cl7: &ID3D12GraphicsCommandList7,
    build: &AccelBuildCommand,
    geom_keep: &mut Vec<Box<D3D12_RAYTRACING_GEOMETRY_DESC>>,
    pending_deletions: &mut Vec<super::super::types::PendingDeletion>,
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
    super::super::compute::dump_info_queue(
        &scope.ld().device,
        match build {
            AccelBuildCommand::BlasTriangles { .. } => "record BLAS build",
            AccelBuildCommand::Tlas { .. } => "record TLAS build",
        },
    );
    result
}

/// AS resources rest in `AS_READ` before the first build and between rebuilds.
pub(super) const fn as_access_before() -> D3D12_BARRIER_ACCESS {
    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
}

pub(super) fn pre_build_barriers(
    input: Option<(&ID3D12Resource, D3D12_BARRIER_ACCESS)>,
    dest_as: &AccelState,
    dest_access_before: D3D12_BARRIER_ACCESS,
) -> Vec<D3D12_BUFFER_BARRIER> {
    let mut out = Vec::with_capacity(3);
    // `SYNC_BUILD_...` requires the corresponding access to carry
    // `AS_WRITE` (enhanced-barriers spec), so only the destination barrier
    // may use it; geometry/scratch/BLAS-input barriers use `SYNC_ALL`.
    // Pairing it with SRV/UAV/AS_READ is debug-layer error 1332
    // (INCOMPATIBLE_BARRIER_ACCESS) and the build then runs unbarriered.
    if let Some((input, input_access_before)) = input {
        out.push(barriers::buffer_barrier_full(
            input,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_SYNC_ALL,
            input_access_before,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        ));
    }
    out.extend([
        barriers::buffer_barrier_full(
            &dest_as.scratch,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_SYNC_ALL,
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

pub(super) fn post_build_barriers(dest_as: &AccelState) -> [D3D12_BUFFER_BARRIER; 2] {
    [
        barriers::buffer_barrier_full(
            &dest_as.resource,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            // Inline RayQuery runs in vertex/fragment shading too, not
            // only compute/ray-tracing stages. `AS_READ` access is only
            // compatible with ALL / COMPUTE / RAYTRACING / ALL_SHADING /
            // BUILD / COPY / EMIT sync scopes: naming PIXEL_SHADING or
            // VERTEX_SHADING directly is INCOMPATIBLE_BARRIER_ACCESS
            // (1332, and 1333 on compute lists), which drops the whole
            // barrier group. ALL_SHADING covers every shader stage and
            // is legal on both direct and compute lists.
            D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_ALL_SHADING.0 | D3D12_BARRIER_SYNC_RAYTRACING.0),
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
        ),
        barriers::buffer_barrier_full(
            &dest_as.scratch,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_COMMON,
        ),
    ]
}

/// Records `buffer_barriers`, then releases the references they hold.
pub(super) fn submit_barriers(
    cl7: &ID3D12GraphicsCommandList7,
    buffer_barriers: &mut [D3D12_BUFFER_BARRIER],
) {
    if rt_trace_enabled() {
        for barrier in buffer_barriers.iter() {
            eprintln!(
                "[ngpu dx12 rt] barrier va={:#x} sync {:#x}->{:#x} access {:#x}->{:#x}",
                barrier
                    .pResource
                    .as_ref()
                    .map_or(0, |r| unsafe { r.GetGPUVirtualAddress() }),
                barrier.SyncBefore.0,
                barrier.SyncAfter.0,
                barrier.AccessBefore.0,
                barrier.AccessAfter.0,
            );
        }
    }
    unsafe {
        barriers::barrier_buffers(cl7, buffer_barriers);
        barriers::drop_buffer_barriers(buffer_barriers);
    }
}

pub(super) fn issue_build(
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
