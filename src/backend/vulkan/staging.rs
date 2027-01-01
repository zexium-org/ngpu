//! Staging belt (batched uploads) and pooled texture-upload staging; pooled
//! memory is never reused before its GPU copy finishes.

use super::super::DeviceHandle;
use super::super::shared::{BeltChunk as BeltChunkTrait, StagingBeltCore, StagingBeltSession};
use super::types::{ComputeFencePool, LogicalDevice};
use super::utils::{find_memory_type, with_buffer_sharing};
use crate::backend::vulkan::sys;
use crate::checked::CheckedAt;
use crate::sync::MutexExt;
use anyhow::{Context, Result};

use std::collections::HashMap;

pub(super) const DEFAULT_STAGING_CHUNK_SIZE: u64 = super::super::shared::DEFAULT_STAGING_CHUNK_SIZE;

/// Free (retained) bytes kept per staging pool, mirroring the image-heap
/// retained-empty budget in `slot_heaps`: past this, excess free entries
/// are destroyed instead of held for reuse. One oversized entry is
/// always retained (the effective cap is at least the largest entry),
/// so a single large upload still pools.
pub(super) const MAX_RETAINED_STAGING_BYTES: u64 = 64 << 20;

/// Indices of free entries to destroy so retained bytes fit `cap`
/// (raised to the largest entry). Smallest entries go first, keeping
/// the large buffers that are expensive to reallocate.
fn excess_retained_indices(capacities: &[u64], cap: u64) -> Vec<usize> {
    let effective_cap = cap.max(capacities.iter().copied().max().unwrap_or(0));
    let mut total: u64 = capacities.iter().copied().fold(0, u64::saturating_add);
    let mut excess = Vec::new();
    let mut remaining: Vec<usize> = (0..capacities.len()).collect();
    while total > effective_cap {
        let Some((position, &index)) = remaining
            .iter()
            .enumerate()
            .min_by_key(|&(_, &index)| capacities.get(index).copied().unwrap_or(u64::MAX))
        else {
            break;
        };
        remaining.swap_remove(position);
        total = total.saturating_sub(capacities.get(index).copied().unwrap_or(0));
        excess.push(index);
    }
    excess
}

pub(super) struct VkBeltChunk {
    buffer: sys::Buffer,
    memory: sys::DeviceMemory,
    capacity: u64,
    offset: u64,
    mapped: usize,
}

impl BeltChunkTrait for VkBeltChunk {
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

impl VkBeltChunk {
    unsafe fn destroy(self, device: &LogicalDevice) {
        unsafe {
            let _ = device.unmap_memory2(self.memory);
            device.device.destroy_buffer(self.buffer);
            device.device.free_memory(self.memory);
        }
    }
}

/// One submission's belt chunks; see `StagingBeltSession`. Parallel
/// submissions never share the active set, so one finishing cannot tag
/// (and later reclaim) chunks another is still staging into.
pub(super) type BeltSession = StagingBeltSession<VkBeltChunk>;

pub(super) struct StagingBelt {
    core: StagingBeltCore<VkBeltChunk>,
}

impl StagingBelt {
    pub const fn new(chunk_size: u64) -> Self {
        Self {
            core: StagingBeltCore::new(chunk_size),
        }
    }

    /// Call before signaled fences are reaped, so fence handles stay valid.
    /// Timeline-tagged chunks recycle at `completed_timeline`; fence-tagged ones
    /// only once their fence signals.
    pub fn reclaim(
        &mut self,
        compute_fence_pool: &ComputeFencePool,
        devices: &HashMap<DeviceHandle, super::types::SharedLogicalDevice>,
        completed_timeline: u64,
        logical_device: &LogicalDevice,
    ) -> Result<()> {
        let mut i = 0;
        while i < self.core.in_flight.len() {
            let (token, _) = self.core.in_flight.at(i)?;
            let fence_pool = compute_fence_pool.lock_unpoisoned();
            let done = if let Some((device_handle, fence, _)) = fence_pool.get(token) {
                let logical_device = devices
                    .get(device_handle)
                    .context("StagingBelt::reclaim: device missing")?;
                match unsafe { logical_device.device.get_fence_status(*fence) } {
                    Ok(true) => true,
                    Ok(false) | Err(sys::Error::NOT_READY) => false,
                    Err(e) => {
                        tracing::warn!(?e, token, "get_fence_status during belt reclaim");
                        false
                    }
                }
            } else {
                *token <= completed_timeline
            };
            drop(fence_pool);
            if done {
                let (_, mut chunks) = self.core.in_flight.remove(i);
                for ch in &mut chunks {
                    ch.reset();
                }
                self.core.free.extend(chunks);
            } else {
                i += 1;
            }
        }
        self.enforce_retained_cap(logical_device);
        Ok(())
    }

    /// Destroy free chunks past [`MAX_RETAINED_STAGING_BYTES`]. Free
    /// chunks have signaled, so destruction needs no GPU wait.
    fn enforce_retained_cap(&mut self, logical_device: &LogicalDevice) {
        for chunk in self.drain_excess_free(MAX_RETAINED_STAGING_BYTES) {
            unsafe { chunk.destroy(logical_device) };
        }
    }

    fn drain_excess_free(&mut self, cap: u64) -> Vec<VkBeltChunk> {
        let capacities: Vec<u64> = self
            .core
            .free
            .iter()
            .map(BeltChunkTrait::capacity)
            .collect();
        let mut excess = excess_retained_indices(&capacities, cap);
        excess.sort_unstable_by(|a, b| b.cmp(a));
        excess
            .into_iter()
            .map(|index| self.core.free.swap_remove(index))
            .collect()
    }

    pub fn write_session(
        &mut self,
        session: &mut BeltSession,
        instance: &sys::Instance,
        logical_device: &LogicalDevice,
        data: &[u8],
    ) -> Result<(sys::Buffer, u64)> {
        let (idx, start) = self.core.write_session(session, data, |size| {
            allocate_chunk(
                instance,
                logical_device,
                logical_device.physical_device,
                size,
            )
        })?;
        Ok((session.active.at(idx)?.buffer, start))
    }

    /// Tag only `session`'s chunks with the submission's timeline value.
    pub fn finish_session(&mut self, session: BeltSession, fence_token: u64) {
        self.core.finish_session(session, fence_token);
    }

    /// Return an unsubmitted session's chunks to the free list; only valid
    /// when no recorded GPU work reads them (submission aborted pre-enqueue).
    pub fn release_session(&mut self, session: BeltSession, logical_device: &LogicalDevice) {
        self.core.release_session(session);
        self.enforce_retained_cap(logical_device);
    }

    /// [`Self::release_session`] without a device to destroy excess
    /// chunks on (device already gone); the retained cap is enforced at
    /// the next reclaim or teardown instead.
    pub fn release_session_without_device(&mut self, session: BeltSession) {
        self.core.release_session(session);
    }

    /// Safe anytime: free chunks have signaled fences, so no GPU wait is needed.
    ///
    /// # Safety
    /// `device` is the device that created the chunks.
    pub unsafe fn trim(&mut self, device: &LogicalDevice) {
        unsafe {
            self.core.trim_free(|ch| ch.destroy(device));
        }
        self.enforce_retained_cap(device);
    }

    pub unsafe fn destroy_all(&mut self, device: &LogicalDevice) {
        unsafe {
            self.core.destroy_all(|ch| ch.destroy(device));
        }
    }
}

fn allocate_chunk(
    instance: &sys::Instance,
    device: &LogicalDevice,
    physical_device: sys::PhysicalDevice,
    size: u64,
) -> Result<VkBeltChunk> {
    let qf = device.concurrent_queue_families();
    let info = with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: size,
            usage: sys::BufferUsage::TRANSFER_SRC.bits()
        }),
        qf.as_ref(),
    );

    let buffer = unsafe { device.device.create_buffer(&info) }
        .context("StagingBelt: create_buffer failed")?;

    let mapped = (|| -> Result<(sys::DeviceMemory, usize)> {
        let reqs = unsafe { device.device.get_buffer_memory_requirements(buffer) };
        let mem_type = find_memory_type(
            instance,
            physical_device,
            reqs.memoryTypeBits,
            sys::MemoryProperty::HOST_VISIBLE | sys::MemoryProperty::HOST_COHERENT,
        )
        .context("StagingBelt: no HOST_VISIBLE|HOST_COHERENT memory type")?;
        let alloc = sys::vk_struct!(sys::VkMemoryAllocateInfo {
            allocationSize: reqs.size,
            memoryTypeIndex: mem_type
        });
        let memory = unsafe { device.device.allocate_memory(&alloc) }
            .context("StagingBelt: allocate_memory failed")?;
        let bound = (|| -> Result<usize> {
            unsafe { device.device.bind_buffer_memory(buffer, memory, 0) }
                .context("StagingBelt: bind_buffer_memory failed")?;
            let mapped = unsafe {
                device
                    .map_memory2(memory, 0, size)
                    .context("StagingBelt: map_memory2 failed")?
            } as usize;
            Ok(mapped)
        })();
        match bound {
            Ok(mapped) => Ok((memory, mapped)),
            Err(error) => {
                unsafe { device.device.free_memory(memory) };
                Err(error)
            }
        }
    })();
    let (memory, mapped) = match mapped {
        Ok(mapped) => mapped,
        Err(error) => {
            unsafe { device.device.destroy_buffer(buffer) };
            return Err(error);
        }
    };

    Ok(VkBeltChunk {
        buffer,
        memory,
        capacity: size,
        offset: 0,
        mapped,
    })
}

/// Whole-unit pool entry, unlike bump-allocated belt chunks.
pub(super) struct TextureStagingEntry {
    pub buffer: sys::Buffer,
    pub memory: sys::DeviceMemory,
    pub capacity: u64,
    /// Stored as `usize` for `Send`.
    mapped: usize,
}

impl TextureStagingEntry {
    pub const fn mapped_ptr(&self) -> *mut u8 {
        self.mapped as *mut u8
    }

    /// Caller ensures no in-flight copy references this buffer.
    pub(super) unsafe fn destroy(self, logical_device: &LogicalDevice) {
        unsafe {
            let _ = logical_device.unmap_memory2(self.memory);
            logical_device.device.destroy_buffer(self.buffer);
            logical_device.device.free_memory(self.memory);
        }
    }
}

/// Timeline-gated free list; entries recycle once their copy retires.
pub(super) struct TextureStagingPool {
    free: Vec<TextureStagingEntry>,
    in_flight: Vec<(u64, Vec<TextureStagingEntry>)>,
}

impl TextureStagingPool {
    pub const fn new() -> Self {
        Self {
            free: Vec::new(),
            in_flight: Vec::new(),
        }
    }

    pub fn acquire(
        &mut self,
        instance: &sys::Instance,
        logical_device: &LogicalDevice,
        size: u64,
    ) -> Result<TextureStagingEntry> {
        if let Some(pos) = self.free.iter().rposition(|e| e.capacity >= size) {
            let _tz = crate::tracy_zone!("vk.texture_staging.acquire.hit");
            return Ok(self.free.swap_remove(pos));
        }
        let _tz = crate::tracy_zone!("vk.texture_staging.acquire.miss");
        allocate_texture_staging_entry(instance, logical_device, size)
    }

    /// Free-list only; lets tests verify pooling without a device.
    #[cfg(test)]
    pub(super) fn acquire_from_free_only(&mut self, size: u64) -> Option<TextureStagingEntry> {
        let pos = self.free.iter().rposition(|e| e.capacity >= size)?;
        Some(self.free.swap_remove(pos))
    }

    /// Entries recycle once `reclaim(completed)` reaches `timeline_value`.
    pub fn release(&mut self, timeline_value: u64, entries: Vec<TextureStagingEntry>) {
        if !entries.is_empty() {
            let _tz = crate::tracy_zone!("vk.texture_staging.release");
            self.in_flight.push((timeline_value, entries));
        }
    }

    pub fn reclaim(&mut self, completed_timeline: u64, logical_device: &LogicalDevice) {
        self.reclaim_to_free(completed_timeline);
        // Reclaimed entries' copies retired, so excess destruction is safe.
        for entry in self.drain_excess_free(MAX_RETAINED_STAGING_BYTES) {
            unsafe { entry.destroy(logical_device) };
        }
    }

    fn reclaim_to_free(&mut self, completed_timeline: u64) {
        let _tz = crate::tracy_zone!("vk.texture_staging.reclaim");
        let mut i = 0;
        while let Some(&(timeline, _)) = self.in_flight.get(i) {
            if timeline <= completed_timeline {
                let (_, entries) = self.in_flight.swap_remove(i);
                self.free.extend(entries);
            } else {
                i += 1;
            }
        }
    }

    fn drain_excess_free(&mut self, cap: u64) -> Vec<TextureStagingEntry> {
        let capacities: Vec<u64> = self.free.iter().map(|entry| entry.capacity).collect();
        let mut excess = excess_retained_indices(&capacities, cap);
        excess.sort_unstable_by(|a, b| b.cmp(a));
        excess
            .into_iter()
            .map(|index| self.free.swap_remove(index))
            .collect()
    }

    /// # Safety
    /// Device must be idle: all copies referencing in-flight entries completed.
    pub unsafe fn destroy_all(&mut self, logical_device: &LogicalDevice) {
        unsafe {
            for entry in self.free.drain(..) {
                entry.destroy(logical_device);
            }
            for (_, entries) in self.in_flight.drain(..) {
                for entry in entries {
                    entry.destroy(logical_device);
                }
            }
        }
    }
}

fn allocate_texture_staging_entry(
    instance: &sys::Instance,
    logical_device: &LogicalDevice,
    size: u64,
) -> Result<TextureStagingEntry> {
    let qf = logical_device.concurrent_queue_families();
    let info = with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: size,
            usage: sys::BufferUsage::TRANSFER_SRC.bits()
        }),
        qf.as_ref(),
    );

    let buffer = unsafe { logical_device.device.create_buffer(&info) }
        .context("TextureStagingPool: create_buffer failed")?;

    let mapped = (|| -> Result<(sys::DeviceMemory, usize)> {
        let reqs = unsafe { logical_device.device.get_buffer_memory_requirements(buffer) };
        let mem_type = find_memory_type(
            instance,
            logical_device.physical_device,
            reqs.memoryTypeBits,
            sys::MemoryProperty::HOST_VISIBLE | sys::MemoryProperty::HOST_COHERENT,
        )
        .context("TextureStagingPool: no HOST_VISIBLE|HOST_COHERENT memory type")?;
        let alloc = sys::vk_struct!(sys::VkMemoryAllocateInfo {
            allocationSize: reqs.size,
            memoryTypeIndex: mem_type
        });
        let memory = unsafe { logical_device.device.allocate_memory(&alloc) }
            .context("TextureStagingPool: allocate_memory failed")?;
        let bound = (|| -> Result<usize> {
            unsafe { logical_device.device.bind_buffer_memory(buffer, memory, 0) }
                .context("TextureStagingPool: bind_buffer_memory failed")?;
            let mapped = unsafe {
                logical_device
                    .map_memory2(memory, 0, size)
                    .context("TextureStagingPool: map_memory2 failed")?
            } as usize;
            Ok(mapped)
        })();
        match bound {
            Ok(mapped) => Ok((memory, mapped)),
            Err(error) => {
                unsafe { logical_device.device.free_memory(memory) };
                Err(error)
            }
        }
    })();
    let (memory, mapped) = match mapped {
        Ok(mapped) => mapped,
        Err(error) => {
            unsafe { logical_device.device.destroy_buffer(buffer) };
            return Err(error);
        }
    };

    Ok(TextureStagingEntry {
        buffer,
        memory,
        capacity: size,
        mapped,
    })
}

#[cfg(test)]
mod tests;
