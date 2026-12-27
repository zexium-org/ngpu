use super::{
    Access, D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST,
    D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
    D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_INDEX_BUFFER,
    D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, D3D12_BARRIER_ACCESS_NO_ACCESS,
    D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_VERTEX_BUFFER,
    D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COPY_DEST,
    D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_PRESENT,
    D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC_ALL,
    D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_DEPTH_STENCIL,
    D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_SYNC_INDEX_INPUT, D3D12_BARRIER_SYNC_NONE,
    D3D12_BARRIER_SYNC_PIXEL_SHADING, D3D12_BARRIER_SYNC_RENDER_TARGET,
    D3D12_BARRIER_SYNC_VERTEX_SHADING, D3D12_BUFFER_BARRIER, ID3D12Resource, Stage, Usage,
    barriers, shader_sync,
};

pub(in crate::backend::dx12) fn texture_barrier_state_for_layout(
    layout: D3D12_BARRIER_LAYOUT,
    on_direct_queue: bool,
) -> (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_LAYOUT,
) {
    let target_uav = super::super::storage_uav_layout(on_direct_queue);
    let target_srv = super::super::shader_resource_layout(on_direct_queue);
    if layout == D3D12_BARRIER_LAYOUT_COPY_SOURCE {
        (
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_COPY_SOURCE,
            layout,
        )
    } else if layout == D3D12_BARRIER_LAYOUT_COPY_DEST {
        (
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_COPY_DEST,
            layout,
        )
    } else if layout == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS
        || layout == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS
        || layout == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS
    {
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            target_uav,
        )
    } else if layout == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE
        || layout == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE
        || layout == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE
    {
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            target_srv,
        )
    } else if layout == D3D12_BARRIER_LAYOUT_RENDER_TARGET {
        (
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
            layout,
        )
    } else if layout == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE {
        (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
            layout,
        )
    } else if layout == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ {
        (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
            layout,
        )
    } else if layout == D3D12_BARRIER_LAYOUT_PRESENT {
        (
            D3D12_BARRIER_SYNC_NONE,
            D3D12_BARRIER_ACCESS_NO_ACCESS,
            layout,
        )
    } else {
        (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON, layout)
    }
}

/// Layout by kind priority: attachment, storage (UAV), copy, then sampled (SRV);
/// access is masked to what the layout supports. Pure storage rests in UAV so
/// read-only UAV bindings stay valid; mixed sampled/storage reads rest in SRV.
pub(in crate::backend::dx12) fn texture_barrier_state_for_usage(
    usage: Usage,
    is_storage: bool,
    on_direct_queue: bool,
) -> (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_LAYOUT,
) {
    let resolved = usage.resolved(true);
    if resolved.stage == Stage::PRESENT {
        return (
            D3D12_BARRIER_SYNC_NONE,
            D3D12_BARRIER_ACCESS_NO_ACCESS,
            D3D12_BARRIER_LAYOUT_PRESENT,
        );
    }
    let kind = resolved.kind();
    let depth_only = resolved.stage.contains(Stage::DEPTH_STENCIL)
        && !resolved.stage.contains(Stage::COLOR_OUTPUT);
    if kind.contains(Access::ATTACHMENT) && resolved.writes() && on_direct_queue {
        if depth_only {
            return (
                D3D12_BARRIER_SYNC_DEPTH_STENCIL,
                D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE,
                D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
            );
        }
        return (
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        );
    }
    if kind.contains(Access::ATTACHMENT) && depth_only && on_direct_queue {
        return (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
        );
    }
    if kind == Access::STORAGE && is_storage {
        return (
            shader_sync(resolved, on_direct_queue),
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            super::super::storage_uav_layout(on_direct_queue),
        );
    }
    if kind.contains(Access::COPY) && !kind.contains(Access::SAMPLED) {
        return if resolved.writes() {
            (
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                D3D12_BARRIER_LAYOUT_COPY_DEST,
            )
        } else {
            (
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            )
        };
    }
    if kind.contains(Access::STORAGE) && resolved.writes() && is_storage {
        // A storage write decides the resting layout.
        return (
            shader_sync(resolved, on_direct_queue),
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            super::super::storage_uav_layout(on_direct_queue),
        );
    }
    (
        shader_sync(resolved, on_direct_queue),
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        super::super::shader_resource_layout(on_direct_queue),
    )
}

/// Masks `AccessBefore` to what `LayoutBefore` supports; violations otherwise
/// surface only at `Close()`. `COMMON`/`UNDEFINED` accept anything.
pub(in crate::backend::dx12) const fn layout_allowed_access(
    layout: D3D12_BARRIER_LAYOUT,
) -> D3D12_BARRIER_ACCESS {
    if layout.0 == D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 {
        D3D12_BARRIER_ACCESS_COPY_SOURCE
    } else if layout.0 == D3D12_BARRIER_LAYOUT_COPY_DEST.0 {
        D3D12_BARRIER_ACCESS_COPY_DEST
    } else if layout.0 == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0
        || layout.0 == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS.0
        || layout.0 == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0
    {
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
    } else if layout.0 == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0
        || layout.0 == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE.0
        || layout.0 == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE.0
    {
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE
    } else if layout.0 == D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 {
        D3D12_BARRIER_ACCESS_RENDER_TARGET
    } else if layout.0 == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 {
        D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0,
        )
    } else if layout.0 == D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ.0 {
        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ
    } else {
        // `COMMON` equals `PRESENT` but accepts any access.
        D3D12_BARRIER_ACCESS(!0)
    }
}

/// Sync/access union of declared and tracked states, access masked to
/// `layout_before`: a declared access the tracked layout rejects would be an
/// invalid barrier. The tracked access always survives; empty stays
/// `SYNC_NONE`/`NO_ACCESS`.
pub(in crate::backend::dx12) const fn union_before_state(
    declared: (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS),
    tracked: (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS),
    layout_before: D3D12_BARRIER_LAYOUT,
) -> (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS) {
    let sync = declared.0.0 | tracked.0.0;
    let access = ((declared.1.0 & !D3D12_BARRIER_ACCESS_NO_ACCESS.0)
        | (tracked.1.0 & !D3D12_BARRIER_ACCESS_NO_ACCESS.0))
        & layout_allowed_access(layout_before).0;
    if sync == D3D12_BARRIER_SYNC_NONE.0 {
        (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS)
    } else if access == 0 {
        // Zero access is `COMMON`; `NO_ACCESS` would require `SYNC_NONE`.
        (D3D12_BARRIER_SYNC(sync), D3D12_BARRIER_ACCESS_COMMON)
    } else {
        (D3D12_BARRIER_SYNC(sync), D3D12_BARRIER_ACCESS(access))
    }
}

/// Broad post-copy/clear sync: compute/vertex/pixel, indirect, vertex/index input.
pub(in crate::backend::dx12) const fn broad_buffer_after_sync(
    on_direct_queue: bool,
) -> D3D12_BARRIER_SYNC {
    let mut sync = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0;
    if on_direct_queue {
        sync |= D3D12_BARRIER_SYNC_VERTEX_SHADING.0
            | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
            | D3D12_BARRIER_SYNC_INDEX_INPUT.0;
    }
    D3D12_BARRIER_SYNC(sync)
}

pub(in crate::backend::dx12) const fn broad_buffer_after_access(
    is_storage: bool,
    on_direct_queue: bool,
) -> D3D12_BARRIER_ACCESS {
    let mut access =
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0;
    if is_storage {
        access |= D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0;
    }
    if on_direct_queue {
        access |= D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0;
    }
    D3D12_BARRIER_ACCESS(access)
}

/// `access_before` is `COPY_DEST`, or `COMMON` for non-storage destinations.
pub(in crate::backend::dx12) fn buffer_copy_post_barrier(
    resource: &ID3D12Resource,
    access_before: D3D12_BARRIER_ACCESS,
    is_storage: bool,
    on_direct_queue: bool,
) -> D3D12_BUFFER_BARRIER {
    barriers::buffer_barrier_full(
        resource,
        D3D12_BARRIER_SYNC_COPY,
        broad_buffer_after_sync(on_direct_queue),
        access_before,
        broad_buffer_after_access(is_storage, on_direct_queue),
    )
}
