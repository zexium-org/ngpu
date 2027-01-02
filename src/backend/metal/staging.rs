//! Staging for uploads: permanently mapped chunks (Managed on macOS, see
//! [`mtl::staging_options`]), recycled only once the timeline value tagging
//! their GPU copy has signaled. Host writes are published with
//! `didModifyRange` before the blit that reads them: a persistent Shared
//! buffer's host writes are not ordered before GPU reads (stale upload
//! bytes were observed on the paravirtual device, same hazard as the
//! argument-buffer staging).

use super::super::shared::{
    BeltChunk as BeltChunkTrait, SizeClassPool, StagingBeltCore, StagingBeltSession,
};
use super::mtl;
use crate::checked::CheckedAt;
use anyhow::Result;
use mtl::{MTLBuffer as _, MTLDevice as _};
use std::collections::VecDeque;

/// Staging write offset alignment: 256. Metal exposes no queried
/// blit-copy offset alignment, so this is a conservative
/// over-alignment, not a documented requirement: any tighter true
/// requirement is satisfied, at a bounded cost of under 256
/// padding bytes per write. It is not lowered on a guess;
/// lowering needs the minimum `copyFromBuffer` source-offset
/// alignment confirmed per GPU family.
pub(super) const COPY_ALIGN: std::num::NonZeroU64 =
    std::num::NonZeroU64::new(256).expect("non-zero");

pub(super) struct MetalBeltChunk {
    buffer: mtl::Buffer,
    capacity: u64,
    offset: u64,
    /// Cached pointer from `buffer.contents()`. Valid for the lifetime of `buffer`.
    mapped: *mut u8,
}

unsafe impl Send for MetalBeltChunk {}
unsafe impl Sync for MetalBeltChunk {}

impl BeltChunkTrait for MetalBeltChunk {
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
        self.mapped
    }
}

fn allocate_chunk(device: &mtl::DeviceRef, size: u64) -> Result<MetalBeltChunk> {
    let buffer = device
        .newBufferWithLength_options(mtl::ns_uint(size), mtl::staging_options())
        .map(mtl::Buffer::from)
        .ok_or_else(|| anyhow::anyhow!("newBufferWithLength_options returned nil"))?;
    let mapped = buffer.contents().cast::<u8>().as_ptr();
    Ok(MetalBeltChunk {
        buffer,
        capacity: size,
        offset: 0,
        mapped,
    })
}

/// One submission's belt chunks; see `StagingBeltSession`.
pub(super) type BeltSession = StagingBeltSession<MetalBeltChunk>;

/// Bump-allocated `WriteBuffer` staging, recycled after GPU completion.
pub(super) struct StagingBelt {
    core: StagingBeltCore<MetalBeltChunk>,
}

impl StagingBelt {
    pub const fn new(retained_budget: u64) -> Self {
        Self {
            core: StagingBeltCore::new(COPY_ALIGN, retained_budget),
        }
    }

    /// Recycle chunks whose token is `<= completed` (GPU copy finished).
    pub fn reclaim(&mut self, completed: u64) {
        // Epoch FIFO: head batch only.
        while self
            .core
            .in_flight
            .front()
            .is_some_and(|(token, _)| *token <= completed)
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
        self.core.enforce_retained(|_ch| {});
    }

    /// Write into `session`'s own chunks, never a chunk another parallel
    /// submission may also be staging into.
    pub fn write_session(
        &mut self,
        session: &mut BeltSession,
        device: &mtl::DeviceRef,
        data: &[u8],
    ) -> Result<(mtl::Buffer, u64)> {
        let (idx, start) = self
            .core
            .write_session(session, data, |size| allocate_chunk(device, size))?;
        let buffer = session.active.at(idx)?.buffer.clone();
        mtl::flush_staging_range(&buffer, start, data.len() as u64);
        Ok((buffer, start))
    }

    /// Tag only `session`'s chunks with `token`; call right after commit.
    pub fn finish_session(&mut self, session: BeltSession, token: u64) {
        self.core.finish_session(session, token);
    }

    /// Return an aborted (never committed) session's chunks to the pool.
    pub fn release_session(&mut self, session: BeltSession) {
        self.core.release_session(session);
        self.core.enforce_retained(|_ch| {});
    }

    pub fn trim(&mut self) {
        self.core.trim_free(|_ch| {});
    }

    pub fn destroy_all(&mut self) {
        self.core.destroy_all(|_ch| {});
    }
}

/// One permanently mapped texture-upload buffer, pooled as a whole unit.
pub(super) struct TextureStagingEntry {
    pub buffer: mtl::Buffer,
    pub capacity: u64,
    /// Cached `buffer.contents()`; valid while `buffer` lives.
    mapped: *mut u8,
}

unsafe impl Send for TextureStagingEntry {}
unsafe impl Sync for TextureStagingEntry {}

impl TextureStagingEntry {
    pub const fn mapped_ptr(&self) -> *mut u8 {
        self.mapped
    }

    /// Publish host writes to the first `len` bytes before the upload blit.
    pub fn flush(&self, len: usize) {
        mtl::flush_staging(&self.buffer, len as u64);
    }
}

fn allocate_texture_staging_entry(
    device: &mtl::DeviceRef,
    size: u64,
) -> Result<TextureStagingEntry> {
    let buffer = device
        .newBufferWithLength_options(mtl::ns_uint(size), mtl::staging_options())
        .map(mtl::Buffer::from)
        .ok_or_else(|| anyhow::anyhow!("newBufferWithLength_options returned nil"))?;
    let mapped = buffer.contents().cast::<u8>().as_ptr();
    Ok(TextureStagingEntry {
        buffer,
        capacity: size,
        mapped,
    })
}

/// Free-list pool of texture-upload staging buffers, timeline-gated like the belt.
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

    pub fn acquire(&mut self, device: &mtl::DeviceRef, size: u64) -> Result<TextureStagingEntry> {
        let _tz = crate::tracy_zone!("mtl.texture_staging.acquire");
        if let Some(entry) = self.free.pop_fit(size, |entry| entry.capacity) {
            return Ok(entry);
        }
        allocate_texture_staging_entry(device, size)
    }

    pub fn release(&mut self, timeline_value: u64, entries: Vec<TextureStagingEntry>) {
        if !entries.is_empty() {
            let _tz = crate::tracy_zone!("mtl.texture_staging.release");
            self.in_flight.push_back((timeline_value, entries));
        }
    }

    pub fn reclaim(&mut self, completed: u64) {
        let _tz = crate::tracy_zone!("mtl.texture_staging.reclaim");
        while self
            .in_flight
            .front()
            .is_some_and(|(token, _)| *token <= completed)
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

    /// Drop free entries past the retained budget (`MTLBuffer` is
    /// ARC-managed; free entries' copies have retired).
    pub fn trim(&mut self) {
        drop(self.free.drain_excess(|entry| entry.capacity));
    }

    /// Drop all entries; safe anytime (`MTLBuffer` is ARC-managed).
    pub fn destroy_all(&mut self) {
        drop(self.free.drain_all());
        for (_, entries) in self.in_flight.drain(..) {
            drop(entries);
        }
    }
}
