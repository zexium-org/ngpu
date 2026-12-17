//! Tile heap pool and [`ID3D12CommandQueue::UpdateTileMappings`] helpers for reserved buffers.
//!
//! ## Ordering vs command lists
//!
//! `UpdateTileMappings` is executed on the [`ID3D12CommandQueue`] directly (not inside a command
//! list). On a given queue, the D3D12 runtime orders these calls relative to
//! [`ID3D12CommandQueue::ExecuteCommandLists`]: mappings become visible to subsequent executes on
//! **that same queue**. Ngpu uses a single `DIRECT` queue per device, so tile map/unmap done
//! during reserved-buffer creation, `set_logical_size`, or `hint_unused_above` in the `buffer`
//! module is visible to the next compute/graphics submission without extra barriers. When a
//! reserved buffer is migrated to a committed resource on resize, the copy command list is recorded
//! and executed on that queue while source tiles are still mapped; teardown of the old reserved
//! resource is deferred until the fence passes.

use super::cast::saturating_u32;
use std::ffi::c_void;

use anyhow::Result;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_TILE_MAPPING_FLAGS, D3D12_TILE_RANGE_FLAG_NULL, D3D12_TILE_REGION_SIZE,
    D3D12_TILED_RESOURCE_COORDINATE, ID3D12CommandQueue, ID3D12Heap, ID3D12Resource,
};
use windows::core::Interface;

#[inline]
pub fn heap_ptr(h: &ID3D12Heap) -> *mut c_void {
    h.as_raw()
}

#[derive(Debug)]
struct HeapChunk {
    heap: ID3D12Heap,
    tile_stride: u64,
    num_tiles: u32,
    free: Vec<u32>,
}

/// Sub-allocates 64 KiB tiles from [`ID3D12Heap`] chunks for reserved buffer mappings.
pub struct TileHeapPool {
    chunks: Vec<HeapChunk>,
}

impl TileHeapPool {
    pub const fn new() -> Self {
        Self { chunks: Vec::new() }
    }

    pub fn free_tile(&mut self, heap: &ID3D12Heap, offset: u64) {
        let hp = heap_ptr(heap);
        for ch in &mut self.chunks {
            if heap_ptr(&ch.heap) == hp {
                debug_assert!(offset.is_multiple_of(ch.tile_stride));
                let idx = u32::try_from(offset / ch.tile_stride).unwrap_or(0);
                debug_assert!(idx < ch.num_tiles);
                ch.free.push(idx);
                return;
            }
        }
        tracing::warn!("TileHeapPool::free_tile: unknown heap (leak?)");
    }
}

/// Unmap a contiguous run (NULL heap mappings).
pub fn unmap_tile_run(
    queue: &ID3D12CommandQueue,
    resource: &ID3D12Resource,
    start_tile: u32,
    num_tiles: u32,
) -> Result<()> {
    if num_tiles == 0 {
        return Ok(());
    }
    let coord = D3D12_TILED_RESOURCE_COORDINATE {
        X: start_tile,
        Y: 0,
        Z: 0,
        Subresource: 0,
    };
    let region = D3D12_TILE_REGION_SIZE {
        NumTiles: num_tiles,
        UseBox: false.into(),
        Width: 0,
        Height: 0,
        Depth: 0,
    };
    let range_flag = D3D12_TILE_RANGE_FLAG_NULL;

    unsafe {
        queue.UpdateTileMappings(
            resource,
            1,
            Some(&raw const coord),
            Some(&raw const region),
            None,
            1,
            Some(&raw const range_flag),
            None,
            Some(&raw const num_tiles),
            D3D12_TILE_MAPPING_FLAGS::default(),
        );
    }
    Ok(())
}

/// Unmap every mapped tile and return heap slots to `pool` (if any).
///
/// Coalesces adjacent mapped tiles into fewer `UpdateTileMappings` calls.
pub fn teardown_reserved_mappings(
    queue: &ID3D12CommandQueue,
    pool: &mut Option<TileHeapPool>,
    resource: &ID3D12Resource,
    tiles: &[Option<(ID3D12Heap, u64)>],
) {
    let mut i = 0usize;
    while i < tiles.len() {
        while i < tiles.len() && tiles[i].is_none() {
            i += 1;
        }
        if i >= tiles.len() {
            break;
        }
        let run_start = i;
        while i < tiles.len() && tiles[i].is_some() {
            i += 1;
        }
        let num_tiles = saturating_u32(i - run_start);
        let _ = unmap_tile_run(queue, resource, saturating_u32(run_start), num_tiles);
        if let Some(p) = pool.as_mut() {
            for (heap, off) in tiles[run_start..i].iter().flatten() {
                p.free_tile(heap, *off);
            }
        }
    }
}
