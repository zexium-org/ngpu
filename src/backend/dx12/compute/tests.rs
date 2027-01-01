use super::{
    Access, BarrierResource, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST,
    D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_INDEX_BUFFER,
    D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, D3D12_BARRIER_ACCESS_NO_ACCESS,
    D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    D3D12_BARRIER_ACCESS_VERTEX_BUFFER, D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_PRESENT,
    D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_ALL,
    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_INDEX_INPUT,
    D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_PIXEL_SHADING, D3D12_BARRIER_SYNC_RENDER_TARGET,
    ResourceBarrier, Stage, Usage, dedupe_resource_barriers, texture_barrier_state_for_usage,
    union_before_state, usage_to_dx12_access_for_buffer, usage_to_dx12_sync,
};
use windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_COMMON;

const fn usage(access: Access, stage: Stage) -> Usage {
    Usage { access, stage }
}

#[test]
fn non_storage_buffer_never_emits_uav_or_copy_dest() {
    for stage in [Stage::Compute, Stage::Transfer, Stage::Render] {
        let access = usage_to_dx12_access_for_buffer(usage(Access::Write, stage), false, true);
        let forbidden = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0;
        assert_eq!(access.0 & forbidden, 0);
    }
}

#[test]
fn storage_buffer_direction_selects_access() {
    let compute = usage_to_dx12_access_for_buffer(usage(Access::Write, Stage::Compute), true, true);
    assert_ne!(compute.0 & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0, 0);
    let write = usage_to_dx12_access_for_buffer(usage(Access::Write, Stage::Transfer), true, true);
    assert_eq!(write.0, D3D12_BARRIER_ACCESS_COPY_DEST.0);
    let read = usage_to_dx12_access_for_buffer(usage(Access::Read, Stage::Transfer), true, true);
    assert_eq!(read.0, D3D12_BARRIER_ACCESS_COPY_SOURCE.0);
}

#[test]
fn compute_queue_render_sync_excludes_graphics_stages() {
    let sync = usage_to_dx12_sync(usage(Access::Read, Stage::Render), false);
    assert_eq!(sync.0, D3D12_BARRIER_SYNC_COMPUTE_SHADING.0);
}

#[test]
fn render_read_texture_rests_in_srv_layout_with_pixel_sync() {
    let (sync, access, layout) =
        texture_barrier_state_for_usage(usage(Access::Read, Stage::Render), true, true);
    assert_eq!(layout, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    assert_eq!(access, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    assert_ne!(sync.0 & D3D12_BARRIER_SYNC_PIXEL_SHADING.0, 0);
    assert_eq!(sync.0 & D3D12_BARRIER_SYNC_RENDER_TARGET.0, 0);
}

#[test]
fn texture_layout_follows_usage_kind() {
    let (_, _, layout) = texture_barrier_state_for_usage(Usage::COLOR_ATTACHMENT_WRITE, true, true);
    assert_eq!(layout, D3D12_BARRIER_LAYOUT_RENDER_TARGET);
    let (_, access, layout) =
        texture_barrier_state_for_usage(Usage::COMPUTE_STORAGE_WRITE, true, true);
    assert_eq!(layout, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    assert_eq!(access, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    let (_, _, layout) = texture_barrier_state_for_usage(Usage::COPY_READ, true, true);
    assert_eq!(layout, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
    let (sync, access, layout) = texture_barrier_state_for_usage(Usage::PRESENT_READ, true, true);
    assert_eq!(layout, D3D12_BARRIER_LAYOUT_PRESENT);
    assert_eq!(sync, D3D12_BARRIER_SYNC_NONE);
    assert_eq!(access, D3D12_BARRIER_ACCESS_NO_ACCESS);
}

#[test]
fn present_buffer_side_pairs_sync_all_with_common() {
    // Regression: SYNC_NONE/ACCESS_COMMON panicked in
    // assert_sync_access_pairing on WARP (declared first write).
    for on_direct in [true, false] {
        assert_eq!(
            usage_to_dx12_sync(Usage::PRESENT_READ, on_direct),
            D3D12_BARRIER_SYNC_ALL
        );
    }
    assert_eq!(
        usage_to_dx12_access_for_buffer(Usage::PRESENT_READ, true, true),
        D3D12_BARRIER_ACCESS_COMMON
    );
}

#[test]
fn accel_build_geometry_buffer_lowering_is_plain_buffer_legal() {
    // Regression (WARP 1332): SYNC_BUILD requires AS_WRITE access and
    // AS access bits require an AS resource; geometry buffers are
    // plain buffers, so both must lower to ALL/SRV.
    let read = usage(Access::Read, Stage::ACCEL_BUILD);
    assert_eq!(usage_to_dx12_sync(read, true), D3D12_BARRIER_SYNC_ALL);
    let access = usage_to_dx12_access_for_buffer(read, true, true);
    assert_eq!(access, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
}

#[test]
fn fetch_and_indirect_buffer_access_bits() {
    let vertex = usage_to_dx12_access_for_buffer(Usage::VERTEX_FETCH, true, true);
    assert_ne!(vertex.0 & D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0, 0);
    let index = usage_to_dx12_access_for_buffer(Usage::INDEX_FETCH, true, true);
    assert_ne!(index.0 & D3D12_BARRIER_ACCESS_INDEX_BUFFER.0, 0);
    let indirect = usage_to_dx12_access_for_buffer(Usage::INDIRECT_READ, true, true);
    assert_ne!(indirect.0 & D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0, 0);
    let sync = usage_to_dx12_sync(Usage::INDEX_FETCH, true);
    assert_ne!(sync.0 & D3D12_BARRIER_SYNC_INDEX_INPUT.0, 0);
}

#[test]
fn compute_queue_fetch_access_drops_with_its_sync() {
    // Regression (1332/1333): compute lists mask vertex/index sync out, so
    // the access bits must drop too instead of pairing with compute sync.
    for usage in [Usage::VERTEX_FETCH, Usage::INDEX_FETCH] {
        let access = usage_to_dx12_access_for_buffer(usage, true, false);
        let fetch = D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0;
        assert_eq!(access.0 & fetch, 0);
        let sync = usage_to_dx12_sync(usage, false);
        assert_eq!(sync.0 & D3D12_BARRIER_SYNC_INDEX_INPUT.0, 0);
    }
}

#[test]
fn before_state_unions_declared_and_tracked() {
    let (sync, access) = union_before_state(
        (
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        ),
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        ),
        D3D12_BARRIER_LAYOUT_COMMON,
    );
    assert_ne!(sync.0 & D3D12_BARRIER_SYNC_PIXEL_SHADING.0, 0);
    assert_ne!(sync.0 & D3D12_BARRIER_SYNC_COMPUTE_SHADING.0, 0);
    assert_ne!(access.0 & D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0, 0);
    assert_ne!(access.0 & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0, 0);
    let (sync, access) = union_before_state(
        (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS),
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        ),
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    );
    assert_eq!(sync, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
    assert_eq!(access, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
}

#[test]
fn before_access_masked_to_tracked_layout() {
    // Declared storage-write vs tracked `COPY_DEST`: UAV access there is invalid.
    let (sync, access) = union_before_state(
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        ),
        (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST),
        D3D12_BARRIER_LAYOUT_COPY_DEST,
    );
    assert_eq!(access, D3D12_BARRIER_ACCESS_COPY_DEST);
    assert_ne!(sync.0 & D3D12_BARRIER_SYNC_COPY.0, 0);
    assert_ne!(sync.0 & D3D12_BARRIER_SYNC_COMPUTE_SHADING.0, 0);
}

#[test]
fn before_union_common_access_keeps_sync() {
    // COMMON (0) must not become NO_ACCESS beside a nonzero sync.
    let (sync, access) = union_before_state(
        (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON),
        (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS),
        D3D12_BARRIER_LAYOUT_COMMON,
    );
    assert_eq!(sync, D3D12_BARRIER_SYNC_ALL);
    assert_eq!(access, D3D12_BARRIER_ACCESS_COMMON);
}

#[test]
fn dedupe_unions_same_resource_entries() {
    let barriers = [
        ResourceBarrier {
            resource: BarrierResource::Buffer(1),
            before: Usage::COMPUTE_STORAGE_WRITE,
            after: Usage::FRAGMENT_SAMPLED_READ,
        },
        ResourceBarrier {
            resource: BarrierResource::Buffer(1),
            before: Usage::COPY_WRITE,
            after: Usage::INDIRECT_READ,
        },
    ];
    let merged = dedupe_resource_barriers(&barriers);
    assert_eq!(merged.len(), 1);
    assert_eq!(
        merged[0].before,
        Usage::COMPUTE_STORAGE_WRITE.union(Usage::COPY_WRITE)
    );
    assert_eq!(
        merged[0].after,
        Usage::FRAGMENT_SAMPLED_READ.union(Usage::INDIRECT_READ)
    );
}
