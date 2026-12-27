use super::record::depth_barrier_before;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
    D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_BARRIER_ACCESS_NO_ACCESS,
    D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_BARRIER_LAYOUT_UNDEFINED,
    D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_SYNC_NONE,
};

#[test]
fn clear_discards_from_any_layout() {
    for last_layout in [
        D3D12_BARRIER_LAYOUT_COMMON,
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
    ] {
        assert_eq!(
            depth_barrier_before(Some(1.0), last_layout),
            (
                D3D12_BARRIER_SYNC_NONE,
                D3D12_BARRIER_ACCESS_NO_ACCESS,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
            )
        );
    }
}

#[test]
fn no_clear_preserves_written_depth() {
    assert_eq!(
        depth_barrier_before(None, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE),
        (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS(
                D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
                    | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0,
            ),
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
        )
    );
    assert_eq!(
        depth_barrier_before(None, D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ),
        (
            D3D12_BARRIER_SYNC_DEPTH_STENCIL,
            D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
        )
    );
}

#[test]
fn no_clear_before_first_write_discards_undefined_contents() {
    assert_eq!(
        depth_barrier_before(None, D3D12_BARRIER_LAYOUT_COMMON),
        (
            D3D12_BARRIER_SYNC_NONE,
            D3D12_BARRIER_ACCESS_NO_ACCESS,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
        )
    );
}
