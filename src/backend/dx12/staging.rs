//! Per-device staging buffers for deferred `GpuCommand::WriteBuffer` uploads on DX12.

use super::super::shared::{BeltChunk as BeltChunkTrait, SizeClassPool, StagingBeltCore};
use super::types::LogicalDevice;
use crate::tracy_zone;
use anyhow::{Context, Result};
use std::collections::VecDeque;
use windows::Win32::Graphics::{
    Direct3D12::{
        D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_TYPE_UPLOAD, D3D12_MEMORY_POOL_UNKNOWN, D3D12_RANGE, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Fence,
        ID3D12Resource,
    },
    Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC},
};

/// Staging write offset alignment: 256, the
/// `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT` value. No queried D3D12
/// limit names a `CopyBufferRegion` source-offset alignment, so
/// this is a conservative over-alignment, not a spec requirement:
/// any tighter true requirement is satisfied, at a bounded cost
/// of under 256 padding bytes per write. It is not lowered on a
/// guess; lowering needs a spec citation or debug-layer evidence.
pub(super) const COPY_ALIGN: std::num::NonZeroU64 =
    std::num::NonZeroU64::new(256).expect("non-zero");

struct Dx12BeltChunk {
    resource: ID3D12Resource,
    capacity: u64,
    offset: u64,
    mapped: usize,
}

impl BeltChunkTrait for Dx12BeltChunk {
    fn capacity(&self) -> u64 {
        self.capacity
    }
    fn offset(&self) -> u64 {
        self.offset
    }
    fn offset_mut(&mut self) -> &mut u64 {
        &mut self.offset
    }
    fn mapped_ptr(&self) -> *mut u8 {
        self.mapped as *mut u8
    }
}

impl Dx12BeltChunk {
    fn destroy(self) {
        unsafe { self.resource.Unmap(0, None) };
    }
}

pub(super) struct StagingBelt {
    core: StagingBeltCore<Dx12BeltChunk>,
}

impl StagingBelt {
    pub const fn new(retained_budget: u64) -> Self {
        Self {
            core: StagingBeltCore::new(COPY_ALIGN, retained_budget),
        }
    }

    pub fn reclaim(&mut self, fence: &ID3D12Fence) {
        let completed = unsafe { fence.GetCompletedValue() };
        // Epoch FIFO: head batch only.
        while self
            .core
            .in_flight
            .front()
            .is_some_and(|(token, _)| completed >= *token)
        {
            let Some((_, chunks)) = self.core.in_flight.pop_front() else {
                break;
            };
            for mut chunk in chunks {
                chunk.reset();
                let capacity = BeltChunkTrait::capacity(&chunk);
                self.core.free.push(chunk, capacity);
            }
        }
        self.core.enforce_retained(Dx12BeltChunk::destroy);
    }

    pub fn write(
        &mut self,
        logical_device: &LogicalDevice,
        data: &[u8],
    ) -> Result<(ID3D12Resource, u64)> {
        let (idx, start) = self
            .core
            .write(data, |size| allocate_chunk(logical_device, size))?;
        let chunk = self
            .core
            .active
            .get(idx)
            .context("staging belt active chunk index out of range")?;
        Ok((chunk.resource.clone(), start))
    }

    pub fn finish(&mut self, fence_token: u64) {
        self.core.finish(fence_token);
    }

    /// Safe anytime: `free_chunks` only holds fence-retired chunks.
    pub fn trim(&mut self) {
        self.core.trim_free(Dx12BeltChunk::destroy);
    }

    pub unsafe fn destroy_all(&mut self) {
        self.core.destroy_all(Dx12BeltChunk::destroy);
    }
}

fn allocate_chunk(logical_device: &LogicalDevice, size: u64) -> Result<Dx12BeltChunk> {
    let upload_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    };

    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };

    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        logical_device.device.CreateCommittedResource(
            &raw const upload_heap,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &raw mut resource,
        )
    }
    .context("StagingBelt: CreateCommittedResource failed")?;
    let resource = resource.context("StagingBelt: null upload resource")?;

    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
    let no_read = D3D12_RANGE { Begin: 0, End: 0 };
    unsafe { resource.Map(0, Some(&raw const no_read), Some(&raw mut mapped)) }
        .context("StagingBelt: Map failed")?;

    Ok(Dx12BeltChunk {
        resource,
        capacity: size,
        offset: 0,
        mapped: mapped as usize,
    })
}

/// One permanently-mapped staging buffer per texture upload, pooled as a whole unit.
pub(super) struct TextureStagingEntry {
    pub resource: ID3D12Resource,
    pub capacity: u64,
    /// Mapped pointer as `usize` for `Send`.
    mapped: usize,
}

impl TextureStagingEntry {
    pub const fn mapped_ptr(&self) -> *mut u8 {
        self.mapped as *mut u8
    }

    /// Caller must ensure no in-flight copy references this buffer.
    pub(super) unsafe fn destroy(self) {
        unsafe { self.resource.Unmap(0, None) };
    }
}

unsafe impl Send for TextureStagingEntry {}
unsafe impl Sync for TextureStagingEntry {}

/// Timeline-gated pool recycling texture-upload staging entries.
pub(super) struct TextureStagingPool {
    free: SizeClassPool<TextureStagingEntry>,
    in_flight: VecDeque<(u64, Vec<TextureStagingEntry>)>,
}

impl TextureStagingPool {
    pub const fn new(retained_budget: u64) -> Self {
        Self {
            free: SizeClassPool::new(retained_budget),
            in_flight: VecDeque::new(),
        }
    }

    /// Recycled entry on a hit, new permanently-mapped entry on a miss.
    pub fn acquire(
        &mut self,
        logical_device: &LogicalDevice,
        size: u64,
    ) -> Result<TextureStagingEntry> {
        if let Some(entry) = self.free.pop_fit(size, |entry| entry.capacity) {
            let _tz = tracy_zone!("dx12.texture_staging.acquire.hit");
            return Ok(entry);
        }
        let _tz = tracy_zone!("dx12.texture_staging.acquire.miss");
        allocate_texture_staging_entry(logical_device, size)
    }

    /// Entries recycle once `reclaim(completed)` sees `completed >= fence_token`.
    pub fn release(&mut self, fence_token: u64, entries: Vec<TextureStagingEntry>) {
        if !entries.is_empty() {
            let _tz = tracy_zone!("dx12.texture_staging.release");
            self.in_flight.push_back((fence_token, entries));
        }
    }

    pub fn reclaim(&mut self, completed_fence_value: u64) {
        let _tz = tracy_zone!("dx12.texture_staging.reclaim");
        while self
            .in_flight
            .front()
            .is_some_and(|(token, _)| *token <= completed_fence_value)
        {
            let Some((_, entries)) = self.in_flight.pop_front() else {
                break;
            };
            for entry in entries {
                let capacity = entry.capacity;
                self.free.push(entry, capacity);
            }
        }
        self.trim();
    }

    /// Destroy free entries past the retained budget; free entries'
    /// copies have retired, so destruction needs no GPU wait.
    pub fn trim(&mut self) {
        for entry in self.free.drain_excess(|entry| entry.capacity) {
            unsafe { entry.destroy() };
        }
    }

    /// # Safety
    /// Device must be idle: no in-flight copy may reference these entries.
    pub unsafe fn destroy_all(&mut self) {
        for entry in self.free.drain_all() {
            unsafe { entry.destroy() };
        }
        for (_, entries) in self.in_flight.drain(..) {
            for entry in entries {
                unsafe { entry.destroy() };
            }
        }
    }
}

fn allocate_texture_staging_entry(
    logical_device: &LogicalDevice,
    size: u64,
) -> Result<TextureStagingEntry> {
    let upload_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    };

    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };

    let mut resource: Option<ID3D12Resource> = None;
    unsafe {
        logical_device.device.CreateCommittedResource(
            &raw const upload_heap,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &raw mut resource,
        )
    }
    .context("TextureStagingPool: CreateCommittedResource failed")?;
    let resource = resource.context("TextureStagingPool: null upload resource")?;

    let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
    let no_read = D3D12_RANGE { Begin: 0, End: 0 };
    unsafe { resource.Map(0, Some(&raw const no_read), Some(&raw mut mapped)) }
        .context("TextureStagingPool: Map failed")?;

    Ok(TextureStagingEntry {
        resource,
        capacity: size,
        mapped: mapped as usize,
    })
}
