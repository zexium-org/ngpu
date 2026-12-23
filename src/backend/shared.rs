//! Primitives shared by the Vulkan, DX12, and Metal backends.
//! Nothing here may import a specific backend; items are `pub(super)` for sibling re-export.
#![cfg_attr(
    not(any(
        feature = "vulkan",
        all(feature = "dx12", target_os = "windows"),
        all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    )),
    allow(dead_code)
)]

use crate::slang::OwnedLayoutCheck;
use crate::types::{
    ColorTargetState, DepthStencilState, OptimizationLevel, PrimitiveTopology, VertexBufferLayout,
};
use anyhow::Result;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use super::DeviceHandle;
#[cfg(any(
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    all(feature = "dx12", target_os = "windows"),
))]
use super::ShaderHandle;

/// Resources one dispatch may bind; indices live in the frame table, not push constants.
pub const MAX_DISPATCH_RESOURCES: usize = 24;
/// User words in [`PushLayout`]; entry scalar parameters and `set_bindings`
/// words beyond this are validation errors, never silently dropped.
pub const MAX_USER_SLOTS: usize = 8;

/// Reject `count` user words past [`MAX_USER_SLOTS`]; `what` names the source
/// (an entry point or a recording call) for the diagnostic.
pub fn check_user_word_count(count: usize, what: &str) -> Result<(), crate::error::NgpuError> {
    if count > MAX_USER_SLOTS {
        return Err(crate::error::NgpuError::Validation(format!(
            "{what} uses {count} user words, but push constants provide at most \
             {MAX_USER_SLOTS} (_uw0.._uw{}); move the excess into a broadcast struct",
            MAX_USER_SLOTS - 1
        )));
    }
    Ok(())
}

pub const ROUTING_WORDS: usize = 3;
/// Must match the generated wrapper words `_uw0.._uw7`, `_rs0.._rs2`.
pub const TOTAL_PUSH_BYTES: usize = (MAX_USER_SLOTS + ROUTING_WORDS) * 4;
/// Per entry: `[PushLayout] [wg_x] [wg_y] [wg_z]` (u32 each).
pub const DISPATCH_BATCH_STRIDE: usize = TOTAL_PUSH_BYTES + 3 * 4;

/// Packed 44-byte push/root-constant/`set_bytes` layout for all backends:
/// bytes 0-31 user params (8 x u32), bytes 32-43 frame-table routing (dispatch base,
/// selector slot, table slot). Resource indices live in the frame table, not here.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct PushLayout {
    pub user: [u32; MAX_USER_SLOTS],
    pub routing: [u32; ROUTING_WORDS],
}

const _: () = assert!(std::mem::size_of::<PushLayout>() == TOTAL_PUSH_BYTES);

unsafe impl bytemuck::Pod for PushLayout {}
unsafe impl bytemuck::Zeroable for PushLayout {}

impl PushLayout {
    #[cfg(any(feature = "metal", feature = "vulkan"))]
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }
}

/// Fill for frame-table routing; `routing[0]` is the dispatch base. Callers
/// validate with [`check_user_word_count`]; excess words truncate here only
/// as a defensive bound, unreachable through the public API.
#[inline]
pub fn fill_frame_table_dispatch(layout: &mut PushLayout, dispatch_base: u32, user: &[u32]) {
    if let Some(word) = layout
        .routing
        .get_mut(crate::frame_table::dispatch_table_base_word_index())
    {
        *word = dispatch_base;
    }
    for (slot, &val) in layout.user.iter_mut().zip(user) {
        *slot = val;
    }
}

pub const FRAME_TABLE_SELECTOR_SLOT_WORD: usize = 1;
pub const FRAME_TABLE_TABLE_SLOT_WORD: usize = 2;

/// Record-time fill of the context's frame-table slots (`_rs1`/`_rs2`). Context-agnostic
/// lowering leaves them zero; backends set them per context so concurrent contexts
/// never share mutable descriptor slots.
#[inline]
pub const fn set_frame_table_slots(layout: &mut PushLayout, selector_slot: u32, table_slot: u32) {
    layout.routing[FRAME_TABLE_SELECTOR_SLOT_WORD] = selector_slot;
    layout.routing[FRAME_TABLE_TABLE_SLOT_WORD] = table_slot;
}

/// Patch frame-table slot words in every `DispatchBatch` entry (built zeroed; set at record time).
pub fn patch_dispatch_batch_frame_table_slots(
    arg_data: &mut [u8],
    count: usize,
    selector_slot: u32,
    table_slot: u32,
) {
    let sel_off = (MAX_USER_SLOTS + FRAME_TABLE_SELECTOR_SLOT_WORD) * 4;
    let tab_off = (MAX_USER_SLOTS + FRAME_TABLE_TABLE_SLOT_WORD) * 4;
    for entry in arg_data.chunks_mut(DISPATCH_BATCH_STRIDE).take(count) {
        if entry.len() < TOTAL_PUSH_BYTES {
            break;
        }
        for (offset, slot) in [(sel_off, selector_slot), (tab_off, table_slot)] {
            if let Some(bytes) = entry.get_mut(offset..offset + 4) {
                bytes.copy_from_slice(&slot.to_ne_bytes());
            }
        }
    }
}

/// Equals every backend's per-category bindless heap limit.
const SLOT_CAPACITY: usize = 16_384;

/// Lock-free slot allocator (Treiber stack with ABA tag); recycles freed slots LIFO.
///
/// `head` packs `(tag << 32) | (slot + 1)`, low word 0 = empty; each successful CAS bumps
/// `tag`, so a stale pair fails its CAS. `links[slot]` is written only by the slot's owner,
/// published by the `Release` CAS in [`Self::free`], observed via the `Acquire` load in
/// [`Self::alloc`]. Fresh slots come from `fetch_add`.
pub struct SlotAllocator {
    next: AtomicU32,
    free_len: AtomicU32,
    head: AtomicU64,
    links: Box<[AtomicU32]>,
}

impl std::fmt::Debug for SlotAllocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotAllocator")
            .field("next", &self.next.load(Ordering::Relaxed))
            .field("free_len", &self.free_len.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl Default for SlotAllocator {
    fn default() -> Self {
        Self::new(0)
    }
}

fn pack_head(tag: u32, link: u32) -> u64 {
    (u64::from(tag) << 32) | u64::from(link)
}

fn unpack_head(head: u64) -> (u32, u32) {
    let tag = u32::try_from(head >> 32).unwrap_or(u32::MAX);
    let link = u32::try_from(head & u64::from(u32::MAX)).unwrap_or(u32::MAX);
    (tag, link)
}

impl SlotAllocator {
    /// First fresh slot is `start` (non-zero on Metal, where categories offset in one flat argument buffer).
    pub fn new(start: u32) -> Self {
        Self {
            next: AtomicU32::new(start),
            free_len: AtomicU32::new(0),
            head: AtomicU64::new(0),
            links: (0..SLOT_CAPACITY).map(|_| AtomicU32::new(0)).collect(),
        }
    }

    #[inline]
    pub fn alloc(&self) -> u32 {
        self.pop_free()
            .unwrap_or_else(|| self.next.fetch_add(1, Ordering::Relaxed))
    }

    /// Slots outside [`SLOT_CAPACITY`] were never recyclable and are dropped.
    #[inline]
    pub fn free(&self, slot: u32) {
        let Some(link) = self.links.get(slot as usize) else {
            debug_assert!(false, "slot {slot} exceeds allocator capacity");
            return;
        };
        let mut head = self.head.load(Ordering::Relaxed);
        loop {
            let (tag, top) = unpack_head(head);
            link.store(top, Ordering::Relaxed);
            let desired = pack_head(tag.wrapping_add(1), slot + 1);
            match self.head.compare_exchange_weak(
                head,
                desired,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(current) => head = current,
            }
        }
        self.free_len.fetch_add(1, Ordering::Relaxed);
    }

    fn pop_free(&self) -> Option<u32> {
        let mut head = self.head.load(Ordering::Acquire);
        loop {
            let (tag, top) = unpack_head(head);
            let slot = top.checked_sub(1)?;
            let below = self.links.get(slot as usize)?.load(Ordering::Relaxed);
            let desired = pack_head(tag.wrapping_add(1), below);
            match self.head.compare_exchange_weak(
                head,
                desired,
                Ordering::Acquire,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.free_len.fetch_sub(1, Ordering::Relaxed);
                    return Some(slot);
                }
                Err(current) => head = current,
            }
        }
    }

    #[inline]
    pub fn live_count(&self) -> u32 {
        self.next
            .load(Ordering::Relaxed)
            .saturating_sub(self.free_len.load(Ordering::Relaxed))
    }

    #[cfg(any(
        test,
        all(feature = "metal", any(target_os = "macos", target_os = "ios"))
    ))]
    #[inline]
    pub fn free_count(&self) -> usize {
        self.free_len.load(Ordering::Relaxed) as usize
    }

    #[cfg(any(
        test,
        all(feature = "metal", any(target_os = "macos", target_os = "ios"))
    ))]
    #[inline]
    pub fn next_fresh(&self) -> u32 {
        self.next.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn ensure_minimum_next(&self, min: u32) {
        self.next.fetch_max(min, Ordering::Relaxed);
    }
}

/// Keyed deferred-value queue, drained once the key threshold is met.
/// Backs `DeletionQueue` on all backends: GPU resources tagged with a timeline key.
pub struct DeferredQueue<K, V> {
    pending: Vec<(K, V)>,
}

impl<K, V> Default for DeferredQueue<K, V> {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
        }
    }
}

impl<K, V> DeferredQueue<K, V> {
    pub const fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    #[inline]
    pub fn push(&mut self, key: K, value: V) {
        self.pending.push((key, value));
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.pending.len()
    }
}

impl<K: PartialOrd + Copy, V> DeferredQueue<K, V> {
    pub fn drain_up_to(&mut self, threshold: K) -> Vec<V> {
        self.drain_up_to_filtered(threshold, |_| true)
    }

    pub fn drain_up_to_filtered<F>(&mut self, threshold: K, can_take: F) -> Vec<V>
    where
        F: Fn(&V) -> bool,
    {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let mut i = 0;
        let mut eligible: Vec<V> = Vec::new();
        while let Some((key, value)) = self.pending.get(i) {
            if *key <= threshold && can_take(value) {
                let (_, v) = self.pending.swap_remove(i);
                eligible.push(v);
            } else {
                i += 1;
            }
        }
        eligible
    }
}

impl<K, V> DeferredQueue<K, V> {
    pub fn flush_all(&mut self) -> impl Iterator<Item = V> + '_ {
        self.pending.drain(..).map(|(_, v)| v)
    }

    /// Drain entries whose key satisfies `ready`. Unlike [`Self::drain_up_to`], no `K: PartialOrd`
    /// needed (readiness may be a multi-part per-context snapshot).
    #[cfg(feature = "vulkan")]
    pub fn drain_where<F: Fn(&K) -> bool>(&mut self, ready: F) -> Vec<V> {
        self.drain_where_with_keys(ready)
            .into_iter()
            .map(|(_, v)| v)
            .collect()
    }

    pub fn drain_where_with_keys<F: Fn(&K) -> bool>(&mut self, ready: F) -> Vec<(K, V)> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let mut i = 0;
        let mut eligible: Vec<(K, V)> = Vec::new();
        while let Some((key, _)) = self.pending.get(i) {
            if ready(key) {
                let (k, v) = self.pending.swap_remove(i);
                eligible.push((k, v));
            } else {
                i += 1;
            }
        }
        eligible
    }
}

pub const STAGING_COPY_ALIGN: u64 = 256;
pub const DEFAULT_STAGING_CHUNK_SIZE: u64 = 256 * 1024;

pub trait BeltChunk: Sized {
    fn capacity(&self) -> u64;
    fn offset(&self) -> u64;
    fn offset_mut(&mut self) -> &mut u64;
    /// # Safety
    /// Write only within `[mapped_ptr(), mapped_ptr() + capacity())`.
    fn mapped_ptr(&self) -> *mut u8;

    #[inline]
    fn reset(&mut self) {
        *self.offset_mut() = 0;
    }
}

pub struct StagingBeltCore<C> {
    pub free: Vec<C>,
    pub active: Vec<C>,
    pub in_flight: Vec<(u64, Vec<C>)>,
    pub chunk_size: u64,
}

impl<C: BeltChunk> StagingBeltCore<C> {
    pub const fn new(chunk_size: u64) -> Self {
        Self {
            free: Vec::new(),
            active: Vec::new(),
            in_flight: Vec::new(),
            chunk_size,
        }
    }

    /// Write `data`, returning `(active_chunk_index, start_offset)`; the index lets the caller
    /// extract the backend resource handle. Recycles a free chunk or calls `alloc` if full.
    pub fn write(
        &mut self,
        data: &[u8],
        alloc: impl FnOnce(u64) -> Result<C>,
    ) -> Result<(usize, u64)> {
        if data.is_empty() {
            anyhow::bail!("StagingBeltCore::write: empty data");
        }
        let len = data.len() as u64;

        if let Some(ch) = self.active.last_mut() {
            let start = align_up(ch.offset(), STAGING_COPY_ALIGN);
            if start + len <= ch.capacity() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        ch.mapped_ptr().add(usize::try_from(start)?),
                        data.len(),
                    );
                }
                *ch.offset_mut() = start + len;
                return Ok((self.active.len() - 1, start));
            }
        }

        let alloc_size = self.chunk_size.max(align_up(len, STAGING_COPY_ALIGN));

        let mut chunk = if let Some(pos) = self.free.iter().rposition(|c| c.capacity() >= len) {
            let mut c = self.free.swap_remove(pos);
            c.reset();
            c
        } else {
            alloc(alloc_size)?
        };

        debug_assert_eq!(chunk.offset(), 0);
        let start = 0u64;
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                chunk.mapped_ptr().add(usize::try_from(start)?),
                data.len(),
            );
        }
        *chunk.offset_mut() = start + len;
        self.active.push(chunk);
        Ok((self.active.len() - 1, start))
    }

    pub fn finish(&mut self, token: u64) {
        if self.active.is_empty() {
            return;
        }
        self.in_flight
            .push((token, std::mem::take(&mut self.active)));
    }

    /// Safe anytime: free chunks arrive only after their fence/timeline signaled.
    pub fn trim_free(&mut self, mut destroy: impl FnMut(C)) {
        let limit = self.chunk_size;
        let mut i = 0;
        while let Some(chunk) = self.free.get(i) {
            if chunk.capacity() > limit {
                destroy(self.free.swap_remove(i));
            } else {
                i += 1;
            }
        }
    }

    pub fn destroy_all(&mut self, mut destroy: impl FnMut(C)) {
        for ch in self.free.drain(..) {
            destroy(ch);
        }
        for ch in self.active.drain(..) {
            destroy(ch);
        }
        for (_, chunks) in self.in_flight.drain(..) {
            for ch in chunks {
                destroy(ch);
            }
        }
    }
}

#[inline]
pub const fn align_up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

#[cfg(test)]
mod tests {
    #[test]
    fn slot_allocator_concurrent_alloc_free_yields_unique_live_slots() {
        use super::SlotAllocator;
        const THREADS: usize = 8;
        const ROUNDS: usize = 2_000;
        let allocator = SlotAllocator::default();
        let held: Vec<Vec<u32>> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..THREADS)
                .map(|_| {
                    scope.spawn(|| {
                        let mut kept = Vec::new();
                        for round in 0..ROUNDS {
                            let slot = allocator.alloc();
                            if round % 2 == 0 {
                                allocator.free(slot);
                            } else {
                                kept.push(slot);
                            }
                        }
                        kept
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| worker.join().expect("worker panicked"))
                .collect()
        });
        let mut live: Vec<u32> = held.into_iter().flatten().collect();
        let live_len = live.len();
        live.sort_unstable();
        live.dedup();
        assert_eq!(live.len(), live_len, "duplicate live slot");
        assert_eq!(allocator.live_count() as usize, live_len);
    }

    use super::*;

    #[test]
    fn user_word_count_over_limit_is_validation_error() {
        assert!(check_user_word_count(MAX_USER_SLOTS, "set_bindings").is_ok());
        let error = check_user_word_count(MAX_USER_SLOTS + 1, "set_bindings")
            .expect_err("overflow must be rejected");
        assert!(
            matches!(&error, crate::error::NgpuError::Validation(message)
                if message.contains("set_bindings uses 9 user words")),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn compact_push_layout_keeps_user_and_routing_words_disjoint() {
        assert_eq!(std::mem::size_of::<PushLayout>(), 44);
        assert_eq!(TOTAL_PUSH_BYTES, 44);
        assert_eq!(DISPATCH_BATCH_STRIDE, 56);

        let mut layout = PushLayout::default();
        let mut words = vec![0u32; MAX_USER_SLOTS];
        words[..2].copy_from_slice(&[11, 12]);
        words.extend([21, 22]);
        fill_frame_table_dispatch(&mut layout, 7, &words);
        set_frame_table_slots(&mut layout, 8, 9);
        assert_eq!(&layout.user[..2], &[11, 12]);
        assert_eq!(layout.routing, [7, 8, 9]);

        let mut batch = vec![0u8; DISPATCH_BATCH_STRIDE * 2];
        for entry in 0..2 {
            let base = entry * DISPATCH_BATCH_STRIDE;
            batch[base..base + TOTAL_PUSH_BYTES].copy_from_slice(bytemuck::bytes_of(&layout));
        }
        patch_dispatch_batch_frame_table_slots(&mut batch, 2, 31, 32);
        for entry in 0..2 {
            let base = entry * DISPATCH_BATCH_STRIDE;
            let patched: &PushLayout = bytemuck::from_bytes(&batch[base..base + TOTAL_PUSH_BYTES]);
            assert_eq!(patched.routing[FRAME_TABLE_SELECTOR_SLOT_WORD], 31);
            assert_eq!(patched.routing[FRAME_TABLE_TABLE_SLOT_WORD], 32);
        }
    }

    /// Heap allocation is stable across moves, so `mapped_ptr()` survives pushes into a `Vec`.
    struct MockChunk {
        backing: Vec<u8>,
        /// Into `backing`, never resized or mutably reborrowed; moving the chunk does not move it.
        ptr: *mut u8,
        offset: u64,
    }

    impl MockChunk {
        fn new(capacity: u64) -> Self {
            let mut backing = vec![0u8; usize::try_from(capacity).unwrap()];
            Self {
                ptr: backing.as_mut_ptr(),
                backing,
                offset: 0,
            }
        }
    }

    impl BeltChunk for MockChunk {
        fn capacity(&self) -> u64 {
            self.backing.len() as u64
        }
        fn offset(&self) -> u64 {
            self.offset
        }
        fn offset_mut(&mut self) -> &mut u64 {
            &mut self.offset
        }
        fn mapped_ptr(&self) -> *mut u8 {
            self.ptr
        }
    }

    fn new_core(chunk_size: u64) -> StagingBeltCore<MockChunk> {
        StagingBeltCore::new(chunk_size)
    }

    #[test]
    fn staging_belt_finish_isolates_in_flight_chunk() {
        let mut core = new_core(256);

        let payload_a = b"hello";
        let (idx_a, start_a) = core.write(payload_a, |sz| Ok(MockChunk::new(sz))).unwrap();
        assert_eq!(core.active.len(), 1, "one active chunk after first write");
        assert_eq!(core.in_flight.len(), 0);
        assert_eq!(
            &core.active[idx_a].backing[usize::try_from(start_a).unwrap()..][..payload_a.len()],
            payload_a
        );

        core.finish(42);
        assert_eq!(core.active.len(), 0, "active drained by finish");
        assert_eq!(core.in_flight.len(), 1, "one in-flight batch");
        assert_eq!(core.in_flight[0].0, 42, "token preserved");
        assert_eq!(core.in_flight[0].1.len(), 1, "one chunk in batch");

        let payload_b = b"world";
        let (idx_b, _start_b) = core.write(payload_b, |sz| Ok(MockChunk::new(sz))).unwrap();
        assert_eq!(core.active.len(), 1, "new active chunk opened");
        assert_eq!(core.in_flight.len(), 1, "in-flight batch is untouched");
        assert_eq!(
            idx_b, 0,
            "second write is in a fresh active chunk at index 0"
        );

        let inflight_chunk = &core.in_flight[0].1[0];
        assert_eq!(
            &inflight_chunk.backing[usize::try_from(start_a).unwrap()..][..payload_a.len()],
            payload_a
        );
    }

    #[test]
    fn staging_belt_reclaimed_chunk_is_reused() {
        let mut core = new_core(256);

        core.write(b"first", |sz| Ok(MockChunk::new(sz))).unwrap();
        core.finish(1);
        assert_eq!(core.in_flight.len(), 1);

        let (token, mut chunks) = core.in_flight.remove(0);
        assert_eq!(token, 1);
        for ch in &mut chunks {
            ch.reset();
        }
        core.free.extend(chunks);
        assert_eq!(core.free.len(), 1, "chunk available for reuse");

        let alloc_called = std::cell::Cell::new(false);
        core.write(b"second", |sz| {
            alloc_called.set(true);
            Ok(MockChunk::new(sz))
        })
        .unwrap();

        assert!(
            !alloc_called.get(),
            "free chunk must be reused, not a fresh allocation"
        );
        assert_eq!(core.free.len(), 0, "free list drained");
        assert_eq!(core.active.len(), 1);
    }
}

#[derive(Debug)]
pub struct ShaderDesc<'a> {
    pub device: DeviceHandle,
    pub slang_source: &'a str,
    pub search_paths: &'a [&'a str],
    pub defines: &'a [(&'a str, &'a str)],
    pub optimization_level: OptimizationLevel,
    pub layout_checks: Vec<OwnedLayoutCheck>,
}

impl<'a> ShaderDesc<'a> {
    #[inline]
    pub const fn new(
        device: DeviceHandle,
        slang_source: &'a str,
        search_paths: &'a [&'a str],
        defines: &'a [(&'a str, &'a str)],
        optimization_level: OptimizationLevel,
    ) -> Self {
        Self {
            device,
            slang_source,
            search_paths,
            defines,
            optimization_level,
            layout_checks: Vec::new(),
        }
    }

    #[inline]
    pub fn with_layout_checks(mut self, layout_checks: Vec<OwnedLayoutCheck>) -> Self {
        self.layout_checks = layout_checks;
        self
    }
}

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
#[derive(Debug, Clone, Copy)]
pub struct ShaderStageCompileDesc<'a> {
    pub slang_source: &'a str,
    pub search_paths: &'a [&'a str],
    pub entry_point: &'a str,
    pub stage: crate::slang::SlangStage,
    pub extra_defines: &'a [(&'a str, &'a str)],
    pub layout_checks: &'a [OwnedLayoutCheck],
    pub optimization_level: OptimizationLevel,
}

#[derive(Debug, Clone, Copy)]
pub struct PipelineDesc<'a> {
    pub vertex_layout: &'a VertexBufferLayout,
    pub topology: PrimitiveTopology,
    /// Color targets; `targets[i]` is pass slot `i`.
    pub targets: &'a [ColorTargetState],
    pub depth_stencil: Option<&'a DepthStencilState>,
    pub samples: crate::types::SampleCount,
}

impl<'a> PipelineDesc<'a> {
    #[inline]
    pub const fn new(
        vertex_layout: &'a VertexBufferLayout,
        topology: PrimitiveTopology,
        targets: &'a [ColorTargetState],
    ) -> Self {
        Self {
            vertex_layout,
            topology,
            targets,
            depth_stencil: None,
            samples: crate::types::SampleCount::X1,
        }
    }

    #[inline]
    pub const fn with_depth_stencil(
        mut self,
        depth_stencil: Option<&'a DepthStencilState>,
    ) -> Self {
        self.depth_stencil = depth_stencil;
        self
    }

    #[inline]
    pub const fn with_samples(mut self, samples: crate::types::SampleCount) -> Self {
        self.samples = samples;
        self
    }
}

#[cfg(any(
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    all(feature = "dx12", target_os = "windows"),
))]
#[derive(Debug, Clone, Copy)]
pub struct GraphicsPipelineCreateDesc<'a> {
    pub device_handle: DeviceHandle,
    pub vertex_shader: ShaderHandle,
    pub fragment_shader: ShaderHandle,
    pub raster: &'a PipelineDesc<'a>,
}

pub fn shader_source_with_stage_remap<'a>(
    original: &'a str,
    stage: crate::slang::SlangStage,
    remap: Option<&std::collections::HashMap<String, u32>>,
) -> std::borrow::Cow<'a, str> {
    let Some(remap) = remap.filter(|m| !m.is_empty()) else {
        return std::borrow::Cow::Borrowed(original);
    };
    let Some(vm_stage) = crate::slang::slang_stage_to_virtual_main(stage) else {
        return std::borrow::Cow::Borrowed(original);
    };
    let mut maps = std::collections::HashMap::new();
    maps.insert(vm_stage, remap.clone());
    std::borrow::Cow::Owned(
        crate::slang::virtual_main::transform_virtual_main_with_remaps(original, Some(&maps)),
    )
}
