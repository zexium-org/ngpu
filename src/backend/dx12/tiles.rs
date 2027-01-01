//! Tile heap pool and `UpdateTileMappings` helpers for reserved buffers.
//! D3D12 tiled-resource tiles are 64 KiB each
//! (`D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES`); heap chunks here are
//! sized in whole tiles from the queried tile stride, never a
//! hard-coded byte count.
//!
//! `UpdateTileMappings` runs on the queue directly and is ordered against
//! `ExecuteCommandLists` on that same queue, so mappings are visible to the next
//! submission without extra barriers. On migration to a committed resource the copy
//! runs while source tiles stay mapped; old-resource teardown waits for the fence.

use super::cast::saturating_u32;
use std::ffi::c_void;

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

pub fn unmap_tile_run(
    queue: &ID3D12CommandQueue,
    resource: &ID3D12Resource,
    start_tile: u32,
    num_tiles: u32,
) {
    if num_tiles == 0 {
        return;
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
}

/// Unmaps all tiles (coalescing adjacent runs) and returns heap slots to `pool`.
pub fn teardown_reserved_mappings(
    queue: &ID3D12CommandQueue,
    pool: &mut Option<TileHeapPool>,
    resource: &ID3D12Resource,
    tiles: &[Option<(ID3D12Heap, u64)>],
) {
    let mut start = 0usize;
    for run in tiles.chunk_by(|a, b| a.is_some() == b.is_some()) {
        let run_start = start;
        start += run.len();
        if !run.first().is_some_and(Option::is_some) {
            continue;
        }
        unmap_tile_run(
            queue,
            resource,
            saturating_u32(run_start),
            saturating_u32(run.len()),
        );
        if let Some(p) = pool.as_mut() {
            for (heap, off) in run.iter().flatten() {
                p.free_tile(heap, *off);
            }
        }
    }
}
