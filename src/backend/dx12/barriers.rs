//! D3D12 enhanced barriers ([`ID3D12GraphicsCommandList7::Barrier`]).
//! Spec: <https://microsoft.github.io/DirectX-Specs/d3d/D3D12EnhancedBarriers.html>

use super::cast::saturating_u32;
use std::mem::ManuallyDrop;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_NO_ACCESS,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0,
    D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
    D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_UNDEFINED,
    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SUBRESOURCE_RANGE, D3D12_BARRIER_SYNC,
    D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_TYPE_BUFFER,
    D3D12_BARRIER_TYPE_GLOBAL, D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER,
    D3D12_GLOBAL_BARRIER, D3D12_TEXTURE_BARRIER, D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
    D3D12_TEXTURE_BARRIER_FLAG_NONE, ID3D12GraphicsCommandList7, ID3D12Resource,
};

/// Panics unless `SYNC_NONE` is paired with `NO_ACCESS` (spec requirement).
fn assert_sync_access_pairing(sync: D3D12_BARRIER_SYNC, access: D3D12_BARRIER_ACCESS, label: &str) {
    if sync == D3D12_BARRIER_SYNC_NONE {
        assert!(
            access == D3D12_BARRIER_ACCESS_NO_ACCESS,
            "{label}: SYNC_NONE requires ACCESS_NO_ACCESS, got access {:#x}",
            access.0,
        );
    }
    if access == D3D12_BARRIER_ACCESS_NO_ACCESS {
        assert!(
            sync == D3D12_BARRIER_SYNC_NONE,
            "{label}: ACCESS_NO_ACCESS requires SYNC_NONE, got sync {:#x}",
            sync.0,
        );
    }
}

pub const BUFFER_BARRIER_FULL_SIZE: u64 = u64::MAX;

/// # Safety
/// `barriers` must remain valid for the duration of the call.
pub unsafe fn barrier_buffers(cmd: &ID3D12GraphicsCommandList7, barriers: &[D3D12_BUFFER_BARRIER]) {
    if barriers.is_empty() {
        return;
    }
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: saturating_u32(barriers.len()),
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: barriers.as_ptr(),
        },
    };
    unsafe { cmd.Barrier(&[group]) };
}

/// Records buffer and/or texture groups in one `Barrier()` call; empty slices are
/// skipped, at least one group must be non-empty.
///
/// # Safety
/// Barrier slices must remain valid for the duration of the call.
pub unsafe fn barrier_groups(
    cmd: &ID3D12GraphicsCommandList7,
    buffers: &[D3D12_BUFFER_BARRIER],
    textures: &[D3D12_TEXTURE_BARRIER],
) {
    let buffer_group = (!buffers.is_empty()).then(|| D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: saturating_u32(buffers.len()),
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: buffers.as_ptr(),
        },
    });
    let texture_group = (!textures.is_empty()).then(|| D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: saturating_u32(textures.len()),
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pTextureBarriers: textures.as_ptr(),
        },
    });
    match (buffer_group, texture_group) {
        (Some(buffer), Some(texture)) => unsafe { cmd.Barrier(&[buffer, texture]) },
        (Some(group), None) | (None, Some(group)) => unsafe { cmd.Barrier(&[group]) },
        (None, None) => {}
    }
}

/// # Safety
/// `barriers` must remain valid for the duration of the call.
pub unsafe fn barrier_textures(
    cmd: &ID3D12GraphicsCommandList7,
    barriers: &[D3D12_TEXTURE_BARRIER],
) {
    if barriers.is_empty() {
        return;
    }
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: saturating_u32(barriers.len()),
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pTextureBarriers: barriers.as_ptr(),
        },
    };
    unsafe { cmd.Barrier(&[group]) };
}

/// # Safety
/// `barriers` must remain valid for the duration of the call.
pub unsafe fn barrier_globals(cmd: &ID3D12GraphicsCommandList7, barriers: &[D3D12_GLOBAL_BARRIER]) {
    if barriers.is_empty() {
        return;
    }
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: saturating_u32(barriers.len()),
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pGlobalBarriers: barriers.as_ptr(),
        },
    };
    unsafe { cmd.Barrier(&[group]) };
}

/// Releases the `ManuallyDrop` COM references in texture barriers; call after
/// `barrier_textures()` returns.
///
/// # Safety
/// Each barrier's `pResource` must not be used after this call.
pub unsafe fn drop_texture_barriers(barriers: &mut [D3D12_TEXTURE_BARRIER]) {
    for b in barriers {
        unsafe { ManuallyDrop::drop(&mut b.pResource) };
    }
}

/// Releases the `ManuallyDrop` COM references in buffer barriers; call after
/// `barrier_buffers()` returns.
///
/// # Safety
/// Each barrier's `pResource` must not be used after this call.
pub unsafe fn drop_buffer_barriers(barriers: &mut [D3D12_BUFFER_BARRIER]) {
    for b in barriers {
        unsafe { ManuallyDrop::drop(&mut b.pResource) };
    }
}

/// All-subresources range: `NumMipLevels == 0` with index `0xffffffff`.
pub const fn texture_subresource_all() -> D3D12_BARRIER_SUBRESOURCE_RANGE {
    D3D12_BARRIER_SUBRESOURCE_RANGE {
        IndexOrFirstMipLevel: 0xffff_ffff,
        NumMipLevels: 0,
        FirstArraySlice: 0,
        NumArraySlices: 0,
        FirstPlane: 0,
        NumPlanes: 0,
    }
}

pub fn buffer_barrier_full(
    resource: &ID3D12Resource,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) -> D3D12_BUFFER_BARRIER {
    assert_sync_access_pairing(sync_before, access_before, "buffer SyncBefore/AccessBefore");
    assert_sync_access_pairing(sync_after, access_after, "buffer SyncAfter/AccessAfter");
    D3D12_BUFFER_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
        pResource: ManuallyDrop::new(Some(resource.clone())),
        Offset: 0,
        Size: BUFFER_BARRIER_FULL_SIZE,
    }
}

/// Post-discard sync/access for `layout_after`. The discard rides a
/// submission prologue and the first real use may follow in the same
/// command list with no further barrier (same-layout storage write),
/// so `SYNC_NONE`/`NO_ACCESS` here makes that access invalid
/// (debug layer id1417). `SYNC_ALL` covers whichever stage touches
/// the texture first; access is masked to what the layout supports.
const fn discard_after_state(
    layout_after: D3D12_BARRIER_LAYOUT,
) -> (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS) {
    if layout_after.0 == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0
        || layout_after.0 == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS.0
        || layout_after.0 == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0
    {
        (
            D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        )
    } else {
        (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON)
    }
}

/// Initializes a freshly placed RT/DS texture: discards the previous occupant's
/// contents and moves to `layout_after`.
pub fn texture_barrier_discard(
    resource: &ID3D12Resource,
    layout_after: D3D12_BARRIER_LAYOUT,
) -> D3D12_TEXTURE_BARRIER {
    let (sync_after, access_after) = discard_after_state(layout_after);
    D3D12_TEXTURE_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_NONE,
        SyncAfter: sync_after,
        AccessBefore: D3D12_BARRIER_ACCESS_NO_ACCESS,
        AccessAfter: access_after,
        LayoutBefore: D3D12_BARRIER_LAYOUT_UNDEFINED,
        LayoutAfter: layout_after,
        pResource: ManuallyDrop::new(Some(resource.clone())),
        Subresources: texture_subresource_all(),
        Flags: D3D12_TEXTURE_BARRIER_FLAG_DISCARD,
    }
}

pub fn texture_barrier_full(
    resource: &ID3D12Resource,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
    layout_before: D3D12_BARRIER_LAYOUT,
    layout_after: D3D12_BARRIER_LAYOUT,
) -> D3D12_TEXTURE_BARRIER {
    assert_sync_access_pairing(
        sync_before,
        access_before,
        "texture SyncBefore/AccessBefore",
    );
    assert_sync_access_pairing(sync_after, access_after, "texture SyncAfter/AccessAfter");
    // Spec: an UNDEFINED layout has no accesses; the paired access
    // must be NO_ACCESS. Catches barriers recorded against a texture
    // whose initial DISCARD transition was never claimed.
    if layout_before == D3D12_BARRIER_LAYOUT_UNDEFINED {
        assert!(
            access_before == D3D12_BARRIER_ACCESS_NO_ACCESS,
            "texture LayoutBefore UNDEFINED requires ACCESS_NO_ACCESS, got access {:#x}",
            access_before.0,
        );
    }
    if layout_after == D3D12_BARRIER_LAYOUT_UNDEFINED {
        assert!(
            access_after == D3D12_BARRIER_ACCESS_NO_ACCESS,
            "texture LayoutAfter UNDEFINED requires ACCESS_NO_ACCESS, got access {:#x}",
            access_after.0,
        );
    }
    D3D12_TEXTURE_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
        LayoutBefore: layout_before,
        LayoutAfter: layout_after,
        pResource: ManuallyDrop::new(Some(resource.clone())),
        Subresources: texture_subresource_all(),
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        D3D12_BARRIER_SYNC_ALL, discard_after_state,
    };
    use windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_COMMON as COMMON;

    #[test]
    fn discard_after_state_allows_first_use() {
        // Regression (ephekta WARP id1417): SYNC_NONE after the
        // prologue DISCARD made the first same-layout access in the
        // command list invalid.
        for layout in [
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
        ] {
            assert_eq!(
                discard_after_state(layout),
                (
                    D3D12_BARRIER_SYNC_ALL,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                )
            );
        }
        assert_eq!(
            discard_after_state(COMMON),
            (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON)
        );
    }
}
