//! Metal backend internal types.
//!
//! This module contains all the state structs used by the Metal backend.
//!
//! ## Bindless Architecture
//!
//! The Metal backend uses Argument Buffers Tier 2 for bindless resource access:
//! - Resources are allocated from `MTLHeap` for efficient residency management.
//!   Heaps are `Shared` on Apple-family GPUs and `Private` on Intel and
//!   discrete Macs (Shared heaps abort there, including Intel iGPUs that
//!   report unified memory). Host-visible buffers on those GPUs are
//!   standalone Shared allocations; see `crate::backend::metal_storage`.
//! - A global argument buffer stores GPU resource IDs (gpuResourceID)
//! - At render time, `useHeap()` declares residency for all resources
//! - Shaders access resources by index into the argument buffer

use super::super::{
    AccelerationStructureHandle, BufferHandle, ComputePipelineHandle, DeviceHandle, PipelineHandle,
    RenderTargetHandle, SamplerHandle, ShaderHandle, SurfaceHandle, TextureHandle,
};
use super::mtl;
use crate::backend::BufferKind;
use crate::sync::MutexExt;
use crate::timeline::TimelineValue;
use crate::types::{DepthFormat, TextureFormat};
use mtl::{
    CommandQueue, Heap, Library, MTLPrimitiveType, MTLResourceOptions, RenderPipelineState,
    SamplerState, SharedEvent, SyncArgumentEncoder,
};
use mtl::{
    MTLComputeCommandEncoder as _, MTLDevice as _, MTLHeap as _, MTLRenderCommandEncoder as _,
};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Maximum resources per access-pattern category (must match
/// `NGPU_MAX_RESOURCES` in `bindless_resources.slang`).
///
/// Raised from 4,096 to 16,384 so long-lived workloads can retain more than
/// 4,096 storage buffers. The six-category argument buffer occupies 768 KiB,
/// while Metal Argument Buffers Tier 2 supports at least 500,000 resources per
/// argument buffer.
pub const MAX_RESOURCES_PER_CATEGORY: u32 = 16_384;

/// Maximum size of the six-category argument buffer.
pub const ARGUMENT_BUFFER_SIZE: u64 =
    6 * MAX_RESOURCES_PER_CATEGORY as u64 * std::mem::size_of::<u64>() as u64;

/// Buffer slot for resource binding indices in shaders.
/// Slang assigns uniform entry-point params to [[buffer(1)]] (gNgpu `ParameterBlock` takes [[buffer(0)]]).
pub const RESOURCE_SLOT_BUFFER: u64 = 1;

/// Starting Metal buffer index for vertex attributes.
/// Slots 0 and 1 are reserved for the argument buffer (gNgpu) and resource slots.
/// Vertex data must use higher indices to avoid collisions.
pub const VERTEX_BUFFER_START_SLOT: u64 = 2;

pub use super::super::shared::PushLayout;

/// Minimum primary heap size (64 MB).
const MIN_HEAP_SIZE: u64 = 64 * 1024 * 1024;

/// Minimum overflow heap size (16 MB).
const MIN_OVERFLOW_HEAP_SIZE: u64 = 16 * 1024 * 1024;

/// Maximum number of overflow heaps per allocator. Prevents runaway heap
/// creation when frames are submitted faster than the GPU retires resources
/// (e.g. vsync off). Beyond this limit, allocations return `None` and the
/// caller must wait for GPU progress or reduce pipelining depth.
const MAX_OVERFLOW_HEAPS: usize = 16;

/// Upper bound on any single heap allocation. Metal can nominally create
/// heaps up to the device's `maxBufferLength` (tens of GB on Apple Silicon),
/// but in practice a request that large always reflects an upstream bug:
/// a stale bump counter fed into `RenderConfig::with_bump_estimates`, a
/// `u32` wraparound, or similar. Creating the heap anyway does not usually
/// succeed, and when it does it bakes a pathological memory footprint into
/// a process that will then be OOM-killed. Failing fast here instead turns
/// the symptom (hours-long hangs, crash spirals logging tens of thousands
/// of 12 GB allocation attempts) into a single clean error the caller can
/// handle. Raise this if a legitimate workload needs it.
pub(super) const MAX_HEAP_SIZE: u64 = 1024 * 1024 * 1024;

/// Multi-heap allocator for Metal buffer allocations.
///
/// Uses a long-lived primary heap that is right-sized between frames, plus
/// ephemeral overflow heaps created on demand when the primary fills up.
/// Fragmentation is not a concern within a frame because transient allocation
/// pattern is strictly monotonic (all frees are deferred until after recording).
pub struct HeapAllocator {
    device: mtl::Device,
    primary: Heap,
    overflow: Vec<Heap>,
    high_water_mark: u64,
    primary_size: u64,
    buffer_count: u32,
}

impl HeapAllocator {
    pub const fn new(device: mtl::Device, primary: Heap, primary_size: u64) -> Self {
        Self {
            device,
            primary,
            overflow: Vec::new(),
            high_water_mark: 0,
            primary_size,
            buffer_count: 0,
        }
    }

    /// Allocate a buffer from the heap hierarchy.
    ///
    /// Tries primary, then recent overflow heaps, then creates a new overflow.
    /// Overflow heap creation is capped to prevent runaway growth when the GPU
    /// hasn't yet freed resources from retired command buffers.
    /// Returns `None` if the requested size is larger than [`MAX_HEAP_SIZE`]
    /// (see rationale there — we'd rather fail this one allocation than let
    /// a corrupt size request wedge the whole process).
    pub fn allocate(&mut self, size: u64, options: MTLResourceOptions) -> Option<mtl::Buffer> {
        if resource_storage_mode(options) != self.primary.storageMode() {
            return None;
        }
        if size > MAX_HEAP_SIZE {
            tracing::error!(
                "Refusing buffer allocation of {}MB (cap={}MB); this usually indicates \
                 a stale bump counter or similar upstream corruption",
                size / 1024 / 1024,
                MAX_HEAP_SIZE / 1024 / 1024,
            );
            return None;
        }
        if let Some(buf) = self
            .primary
            .newBufferWithLength_options(mtl::ns_uint(size), options)
            .map(mtl::Buffer::from)
        {
            self.buffer_count += 1;
            self.update_high_water_mark();
            return Some(buf);
        }

        if tracing::enabled!(target: "ngpu::diag::alloc", tracing::Level::INFO) {
            tracing::info!(
                target: "ngpu::diag::alloc",
                size_mb = size / (1024 * 1024),
                primary_used_mb = mtl::u64_from_ns(self.primary.usedSize()) / (1024 * 1024),
                primary_total_mb = self.primary_size / (1024 * 1024),
                overflow_count = self.overflow.len(),
                "heap.primary_full"
            );
        }

        for (idx, heap) in self.overflow.iter().rev().enumerate() {
            if let Some(buf) = heap
                .newBufferWithLength_options(mtl::ns_uint(size), options)
                .map(mtl::Buffer::from)
            {
                if tracing::enabled!(target: "ngpu::diag::alloc", tracing::Level::INFO) {
                    tracing::info!(
                        target: "ngpu::diag::alloc",
                        size_mb = size / (1024 * 1024),
                        heap_idx = self.overflow.len() - 1 - idx,
                        overflow_count = self.overflow.len(),
                        "heap.alloc_from_overflow"
                    );
                }
                self.buffer_count += 1;
                self.update_high_water_mark();
                return Some(buf);
            }
        }

        if self.overflow.len() >= MAX_OVERFLOW_HEAPS {
            return None;
        }

        let overflow_size = (size * 2).clamp(MIN_OVERFLOW_HEAP_SIZE, MAX_HEAP_SIZE);
        let new_heap = self.create_heap(overflow_size)?;
        tracing::info!(
            target: "ngpu::diag::alloc",
            "Created overflow buffer heap (size={}MB, overflow_count={}, request_mb={}, primary_used_mb={}/{}MB, hwm_mb={})",
            overflow_size / 1024 / 1024,
            self.overflow.len() + 1,
            size / (1024 * 1024),
            mtl::u64_from_ns(self.primary.usedSize()) / (1024 * 1024),
            self.primary_size / (1024 * 1024),
            self.high_water_mark / (1024 * 1024),
        );
        let buf = new_heap
            .newBufferWithLength_options(mtl::ns_uint(size), options)
            .map(mtl::Buffer::from);
        self.overflow.push(new_heap);

        if buf.is_some() {
            self.buffer_count += 1;
            self.update_high_water_mark();
        }
        buf
    }

    pub const fn has_buffers(&self) -> bool {
        self.buffer_count > 0
    }

    /// Number of live buffers allocated from this heap hierarchy.
    pub const fn buffer_count(&self) -> u32 {
        self.buffer_count
    }

    /// Number of overflow heaps currently alive.
    pub const fn overflow_count(&self) -> usize {
        self.overflow.len()
    }

    /// Peak total bytes used since last reset.
    pub const fn high_water_mark(&self) -> u64 {
        self.high_water_mark
    }

    /// Size of the primary heap in bytes.
    pub const fn primary_size(&self) -> u64 {
        self.primary_size
    }

    /// Declare all buffer heaps resident for a compute encoder.
    pub fn use_heaps_for_compute(&self, encoder: &mtl::ComputeCommandEncoderRef) {
        if !self.has_buffers() {
            return;
        }
        encoder.useHeap(&self.primary);
        for heap in &self.overflow {
            encoder.useHeap(heap);
        }
    }

    /// Declare all buffer heaps resident for a render encoder at the given stages.
    pub fn use_heaps_for_render(
        &self,
        encoder: &mtl::RenderCommandEncoderRef,
        stages: mtl::MTLRenderStages,
    ) {
        if !self.has_buffers() {
            return;
        }
        encoder.useHeap_stages(&self.primary, stages);
        for heap in &self.overflow {
            encoder.useHeap_stages(heap, stages);
        }
    }

    /// Right-size the primary heap after a frame completes.
    ///
    /// If overflow heaps were used, the primary is replaced with a larger one
    /// sized to 1.5x the peak usage (rounded up to a power of two). Overflow
    /// heaps are dropped since all buffers have been freed by this point.
    pub fn reset_for_frame(&mut self) {
        if !self.overflow.is_empty() {
            let recommended_max = self.device.recommendedMaxWorkingSetSize();
            let new_size = (self.high_water_mark * 3 / 2)
                .next_power_of_two()
                .max(MIN_HEAP_SIZE)
                .min(recommended_max / 2);

            if new_size > self.primary_size
                && let Some(new_primary) = self.create_heap(new_size)
            {
                tracing::info!(
                    target: "ngpu::diag::alloc",
                    "Resized primary buffer heap: {}MB -> {}MB (high_water_mark={}MB)",
                    self.primary_size / 1024 / 1024,
                    new_size / 1024 / 1024,
                    self.high_water_mark / 1024 / 1024,
                );
                self.primary = new_primary;
                self.primary_size = new_size;
            }

            let overflow_count = self.overflow.len();
            self.overflow.clear();
            if tracing::enabled!(target: "ngpu::diag::alloc", tracing::Level::INFO) {
                tracing::info!(
                    target: "ngpu::diag::alloc",
                    overflow_cleared = overflow_count,
                    primary_size_mb = self.primary_size / (1024 * 1024),
                    "heap.reset_for_frame"
                );
            } else {
                tracing::debug!("Cleared {} overflow buffer heaps", overflow_count);
            }
        }
        self.high_water_mark = 0;
    }

    /// Drop overflow heaps that are completely empty (all buffers freed).
    /// Lighter than `reset_for_frame` (no GPU idle required) — safe to call
    /// after frame cleanup has dropped retired buffers.
    pub fn compact_overflow(&mut self) {
        let before = self.overflow.len();
        self.overflow
            .retain(|heap| mtl::u64_from_ns(heap.usedSize()) > 0);
        let dropped = before - self.overflow.len();
        if dropped > 0 {
            if tracing::enabled!(target: "ngpu::diag::alloc", tracing::Level::INFO) {
                tracing::info!(
                    target: "ngpu::diag::alloc",
                    freed = dropped,
                    overflow_remaining = self.overflow.len(),
                    "heap.compact"
                );
            } else {
                tracing::debug!(
                    "Compacted {} empty overflow buffer heaps ({} remaining)",
                    dropped,
                    self.overflow.len()
                );
            }
        }
    }

    /// Ensure the primary heap is right-sized for `min_capacity` bytes.
    /// Grows the heap if it's too small. Also shrinks if it's more than 4x
    /// the requested capacity (avoids holding a 1 GB heap when 64 MB suffices).
    /// Call *after* all old buffers have been freed and the GPU is idle, but
    /// *before* allocating the next large buffer.
    pub fn ensure_primary_capacity(&mut self, min_capacity: u64) {
        let min_capacity = min_capacity.min(MAX_HEAP_SIZE);
        let recommended_max = self.device.recommendedMaxWorkingSetSize();
        let target = min_capacity
            .next_power_of_two()
            .max(MIN_HEAP_SIZE)
            .min(recommended_max / 2);

        let too_small = self.primary_size < min_capacity;
        let too_large = self.primary_size > target.saturating_mul(4);

        if (too_small || too_large)
            && let Some(new_primary) = self.create_heap(target)
        {
            tracing::info!(
                target: "ngpu::diag::alloc",
                "{} primary buffer heap: {}MB -> {}MB (requested={}MB)",
                if too_small { "Grew" } else { "Shrank" },
                self.primary_size / 1024 / 1024,
                target / 1024 / 1024,
                min_capacity / 1024 / 1024,
            );
            self.primary = new_primary;
            self.primary_size = target;
        }
    }

    fn update_high_water_mark(&mut self) {
        let mut total = mtl::u64_from_ns(self.primary.usedSize());
        for heap in &self.overflow {
            total += mtl::u64_from_ns(heap.usedSize());
        }
        self.high_water_mark = self.high_water_mark.max(total);
    }

    /// Storage mode of the live primary heap (`Shared` or `Private`).
    #[cfg(test)]
    pub fn heap_storage_mode(&self) -> mtl::MTLStorageMode {
        self.primary.storageMode()
    }

    fn create_heap(&self, size: u64) -> Option<Heap> {
        new_tracked_heap(&self.device, size, self.primary.storageMode())
    }
}

/// Multi-heap allocator for Metal texture allocations.
///
/// Textures come from size-class blocks first ([`super::texture_class_heap`]), so equal-size
/// render targets and intermediates reuse each other's memory without fragmentation. A texture
/// the class blocks cannot hold falls back to the buffer-style hierarchy: a long-lived primary
/// heap plus ephemeral overflow heaps created on demand when the primary fills up.
pub struct TextureHeapAllocator {
    device: mtl::Device,
    classes: super::texture_class_heap::TextureClassHeaps,
    primary: Heap,
    overflow: Vec<Heap>,
    /// Recorded for telemetry / future heap resize decisions.
    /// Not read in production paths; suppress `dead_code` since
    /// it exists for observability, not active logic.
    #[expect(dead_code)]
    primary_size: u64,
    texture_count: u32,
}

impl TextureHeapAllocator {
    pub fn new(device: mtl::Device, primary: Heap, primary_size: u64) -> Self {
        Self {
            device,
            classes: super::texture_class_heap::TextureClassHeaps::default(),
            primary,
            overflow: Vec::new(),
            primary_size,
            texture_count: 0,
        }
    }

    /// Allocate a texture from the heap hierarchy.
    ///
    /// Tries primary, then all overflow heaps (newest first), then creates a
    /// new overflow. Overflow heap creation is capped to prevent runaway growth.
    pub fn allocate(&mut self, descriptor: &mtl::TextureDescriptorRef) -> Option<mtl::Texture> {
        let storage = self.primary.storageMode();
        if descriptor.storageMode() != storage {
            return None;
        }
        if let Some(tex) = self.classes.allocate(&self.device, descriptor, storage) {
            self.texture_count += 1;
            return Some(tex);
        }
        if let Some(tex) = self
            .primary
            .newTextureWithDescriptor(descriptor)
            .map(mtl::Texture::from)
        {
            self.texture_count += 1;
            return Some(tex);
        }

        for heap in self.overflow.iter().rev() {
            if let Some(tex) = heap
                .newTextureWithDescriptor(descriptor)
                .map(mtl::Texture::from)
            {
                self.texture_count += 1;
                return Some(tex);
            }
        }

        if self.overflow.len() >= MAX_OVERFLOW_HEAPS {
            return None;
        }

        let alloc_size = mtl::u64_from_ns(
            self.device
                .heapTextureSizeAndAlignWithDescriptor(descriptor)
                .size,
        );
        let overflow_size = (alloc_size * 2).max(MIN_OVERFLOW_HEAP_SIZE);
        let new_heap = self.create_heap(overflow_size)?;
        tracing::info!(
            target: "ngpu::diag::alloc",
            "Created overflow texture heap (size={}MB, overflow_count={})",
            overflow_size / 1024 / 1024,
            self.overflow.len() + 1
        );
        let tex = new_heap
            .newTextureWithDescriptor(descriptor)
            .map(mtl::Texture::from);
        self.overflow.push(new_heap);

        if tex.is_some() {
            self.texture_count += 1;
        }
        tex
    }

    /// Drop overflow and class heaps that are completely empty (all textures freed).
    /// Called during frame cleanup when the GPU has retired old work.
    pub fn compact_overflow(&mut self) {
        let before = self.overflow.len();
        self.overflow
            .retain(|heap| mtl::u64_from_ns(heap.usedSize()) > 0);
        let dropped = before - self.overflow.len() + self.classes.compact();
        if dropped > 0 {
            tracing::debug!(
                "Compacted {} empty overflow texture heaps ({} remaining)",
                dropped,
                self.overflow.len()
            );
        }
    }

    pub const fn has_textures(&self) -> bool {
        self.texture_count > 0
    }

    /// Number of live textures allocated from this heap hierarchy.
    pub const fn texture_count(&self) -> u32 {
        self.texture_count
    }

    /// Number of overflow heaps currently alive.
    pub const fn overflow_count(&self) -> usize {
        self.overflow.len()
    }

    /// Declare all texture heaps resident for a compute encoder.
    pub fn use_heaps_for_compute(&self, encoder: &mtl::ComputeCommandEncoderRef) {
        if !self.has_textures() {
            return;
        }
        encoder.useHeap(&self.primary);
        for heap in self.overflow.iter().chain(self.classes.heaps()) {
            encoder.useHeap(heap);
        }
    }

    /// Declare all texture heaps resident for a render encoder at the given stages.
    pub fn use_heaps_for_render(
        &self,
        encoder: &mtl::RenderCommandEncoderRef,
        stages: mtl::MTLRenderStages,
    ) {
        if !self.has_textures() {
            return;
        }
        encoder.useHeap_stages(&self.primary, stages);
        for heap in self.overflow.iter().chain(self.classes.heaps()) {
            encoder.useHeap_stages(heap, stages);
        }
    }

    /// Storage mode of the live primary texture heap.
    #[cfg(test)]
    pub fn heap_storage_mode(&self) -> mtl::MTLStorageMode {
        self.primary.storageMode()
    }

    fn create_heap(&self, size: u64) -> Option<Heap> {
        new_tracked_heap(&self.device, size, self.primary.storageMode())
    }
}

const fn resource_storage_mode(options: MTLResourceOptions) -> mtl::MTLStorageMode {
    let bits =
        (options.bits() & mtl::MTLResourceStorageModeMask) >> mtl::MTLResourceStorageModeShift;
    if bits == mtl::MTLStorageMode::Managed.0 {
        mtl::MTLStorageMode::Managed
    } else if bits == mtl::MTLStorageMode::Private.0 {
        mtl::MTLStorageMode::Private
    } else if bits == mtl::MTLStorageMode::Memoryless.0 {
        mtl::MTLStorageMode::Memoryless
    } else {
        mtl::MTLStorageMode::Shared
    }
}

/// Tracked automatic heap. `storage` is Shared on Apple-family GPUs and
/// Private otherwise. Managed is not a heap mode.
pub(super) fn new_tracked_heap(
    device: &mtl::Device,
    size: u64,
    storage: mtl::MTLStorageMode,
) -> Option<Heap> {
    let desc = mtl::MTLHeapDescriptor::new();
    desc.setSize(mtl::ns_uint(size));
    desc.setStorageMode(storage);
    desc.setCpuCacheMode(mtl::MTLCPUCacheMode::DefaultCache);
    desc.setType(mtl::MTLHeapType::Automatic);
    desc.setHazardTrackingMode(mtl::MTLHazardTrackingMode::Tracked);
    let heap = device.newHeapWithDescriptor(&desc).map(mtl::Heap::from);
    if heap.is_none() {
        tracing::warn!(size, ?storage, "newHeapWithDescriptor returned nil");
    }
    heap
}

/// GPU resource retained until [`TimelineValue`] completion on a context [`SharedEvent`].
///
/// Variant payloads are held **only for their `Drop` impl** — once the GPU signals the
/// timeline value, `DeletionQueue::drain` removes the variant so the MTL object is released.
/// Nothing reads the inner fields; `#[allow(dead_code)]` is intentional.
#[expect(dead_code)]
pub enum PendingDeletion {
    Buffer {
        buffer: mtl::Buffer,
    },
    Texture {
        texture: mtl::Texture,
        /// Per-mip storage-image views; the argument buffer references them until retirement.
        views: Vec<mtl::Texture>,
    },
    Sampler {
        sampler: SamplerState,
    },
    Accel {
        accel: mtl::AccelerationStructure,
        scratch: mtl::Buffer,
    },
    /// TLAS instance-descriptor upload, kept until the command buffer completes.
    AccelUpload {
        buffer: mtl::Buffer,
    },
}

pub struct DeletionQueue {
    inner: super::super::shared::DeferredQueue<TimelineValue, PendingDeletion>,
}

impl DeletionQueue {
    pub const fn new() -> Self {
        Self {
            inner: super::super::shared::DeferredQueue::new(),
        }
    }

    pub fn queue(&mut self, barrier: TimelineValue, resource: PendingDeletion) {
        self.inner.push(barrier, resource);
    }

    /// Destroy resources whose `barrier` has been signaled by the GPU (`signaled_value >= barrier`).
    /// The variants are dropped here which releases the MTL objects.
    pub fn process_up_to(&mut self, signaled: TimelineValue) {
        drop(self.inner.drain_up_to(signaled));
    }

    pub fn flush_all(&mut self) {
        drop(self.inner.flush_all().collect::<Vec<_>>());
    }

    pub(crate) const fn pending_len(&self) -> usize {
        self.inner.len()
    }
}

/// CPU-side waiter for GPU timeline completion, driven by `notifyListener:atValue:block:`.
///
/// The inner `Mutex<u64>` tracks the highest timeline value confirmed complete by the GPU.
/// The `Condvar` is signaled from the Metal shared-event listener callback so that
/// `wait_until` can sleep with zero polling overhead.
#[derive(Clone)]
pub struct TimelineWaiter {
    inner: Arc<(Mutex<u64>, Condvar)>,
    signal_queue: Option<Arc<crate::signal::SignalQueue>>,
    last_emitted: Arc<AtomicU64>,
}

impl TimelineWaiter {
    pub fn new_with_signals(signal_queue: Arc<crate::signal::SignalQueue>) -> Self {
        Self {
            inner: Arc::new((Mutex::new(0), Condvar::new())),
            signal_queue: Some(signal_queue),
            last_emitted: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Called from command-buffer completion handlers when the GPU signals a timeline value.
    pub fn signal(&self, value: u64) {
        if let Some(queue) = &self.signal_queue {
            let mut last = self.last_emitted.load(Ordering::Acquire);
            while last < value {
                last += 1;
                queue.push_boundary_crossed(last);
                self.last_emitted.store(last, Ordering::Release);
            }
        }
        let (lock, cvar) = &*self.inner;
        let mut signaled = lock.lock_unpoisoned();
        if value > *signaled {
            *signaled = value;
        }
        drop(signaled);
        cvar.notify_all();
    }

    /// Highest timeline value confirmed complete by completion handlers on this context.
    pub fn completed_value(&self) -> u64 {
        *self.inner.0.lock_unpoisoned()
    }

    /// Block until the signaled value reaches at least `target`, or timeout.
    /// Returns `Ok(true)` if reached, `Ok(false)` on timeout.
    pub fn wait_until(&self, target: u64, timeout: std::time::Duration) -> bool {
        let (lock, cvar) = &*self.inner;
        let mut signaled = lock.lock_unpoisoned();
        if *signaled >= target {
            return true;
        }
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                return *signaled >= target;
            }
            let (guard, result) = cvar
                .wait_timeout(signaled, remaining)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            signaled = guard;
            if *signaled >= target {
                return true;
            }
            if result.timed_out() {
                return *signaled >= target;
            }
        }
    }
}

/// Per-context async submission stream (timeline shared event, in-flight CBs, signals).
pub struct MetalSubmissionContext {
    pub device: super::DeviceHandle,
    pub timeline_event: SharedEvent,
    pub timeline_waiter: TimelineWaiter,
    /// Cumulative non-overlapping hardware GPU execution timing on this context.
    pub gpu_timing: Arc<crate::context::GpuTimingAccumulator>,
    /// How long, in nanoseconds, the last host wait for a command buffer took.
    pub host_wait_estimate_ns: Arc<std::sync::atomic::AtomicU64>,
    pub signal_queue: std::sync::Arc<crate::signal::SignalQueue>,
    /// Last device-global seq value submitted on this context.
    pub last_submitted_seq: u64,
    pub in_flight_command_buffers:
        VecDeque<(crate::timeline::TimelineValue, mtl::CommandBufferWait)>,
    /// Thread-scoped reclamation epoch from [`ContextReclamationScope::set_epoch`].
    pub reclamation_context: Option<(std::thread::ThreadId, u64)>,
    /// Swapchain returns posted from completion handlers; drained on `poll_signals`.
    pub pending_swapchain_returns: Arc<Mutex<Vec<(super::SurfaceHandle, u32)>>>,
    /// Most recently committed timeline on this context (`WriteBuffer` fast-path gate).
    pub last_committed_timeline: Option<crate::timeline::TimelineValue>,
    /// Per-context staging belt for `WriteBuffer` uploads (bump-allocated shared chunks).
    pub staging_belt: super::staging::StagingBelt,
    /// Per-context staging entries for `WriteTexture` / `WriteTextureRegion` uploads.
    pub texture_staging_pool: super::staging::TextureStagingPool,
    /// Per-context deferred GPU resource teardown, drained on this context's own
    /// completed timeline value (not the device-wide `device_retired` horizon).
    /// Resources destroyed while a reclamation context is installed on the current
    /// thread are routed here so they reclaim without blocking on any other context.
    /// See issue #190.
    pub deletion_queue: DeletionQueue,
    /// Context-local residency snapshot slot invalidated by `LogicalDevice::residency`.
    pub residency: super::residency::ContextResidencySlot,
}

/// Bindless slot identity for last-use stamping.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum MetalSlotKey {
    StorageBuffer(u32),
    UniformBuffer(u32),
    Texture(u32),
    StorageImage(u32),
    Accel(u32),
}

impl MetalSlotKey {
    pub(crate) const fn from_buffer(access: BufferKind, local_index: u32) -> Self {
        match access {
            BufferKind::Scattered => Self::StorageBuffer(local_index),
            BufferKind::Broadcast => Self::UniformBuffer(local_index),
        }
    }
}

/// Slot waiting for referencing contexts' timelines to retire before free-list return.
pub struct PendingSlotReclamation {
    pub slot: MetalSlotKey,
    /// `(context_handle, min_seq_that_must_retire)`
    pub requirements: Vec<(super::ContextHandle, u64)>,
}

/// A logical Metal device with associated resources.
///
/// Requires Argument Buffers Tier 2 (Apple Silicon, Intel 2017+, AMD 2015+).
pub struct LogicalDevice {
    pub device: mtl::Device,
    /// The single command queue shared by all contexts on this device.
    ///
    /// Metal guarantees that command buffers committed to the same queue execute
    /// in FIFO order. Bindless slot recycling uses per-slot `slot_last_seen`
    /// epochs (same model as Vulkan/DX12): a slot is freed only after every
    /// context that referenced it has retired that submission. Physical buffer
    /// teardown uses the max of those last-use epochs as its deletion barrier.
    ///
    /// **If this ever changes to per-context `MTLCommandQueue`s**, submissions
    /// from different contexts could race on the same slot; the existing
    /// per-context requirement map already covers that case.
    pub command_queue: CommandQueue,

    /// Heap and host-visible placement for this GPU. Apple silicon keeps Shared
    /// heaps; Intel and discrete Macs use Private heaps.
    pub memory: crate::backend::metal_storage::MetalStoragePlan,

    /// Multi-heap allocator for buffer allocations (grows on demand)
    pub heap_allocator: Mutex<HeapAllocator>,
    /// Multi-heap allocator for texture allocations (grows on demand)
    pub texture_heap: Mutex<TextureHeapAllocator>,
    /// CPU-visible argument buffer. On Apple silicon this is also what the GPU reads.
    pub argument_buffer: mtl::Buffer,
    /// Private copy the GPU reads when placement is discrete. `None` on Apple silicon.
    pub argument_device: Option<mtl::Buffer>,
    /// Encoder for writing buffers to the argument buffer
    pub argument_encoder: SyncArgumentEncoder,
    /// Encoder for writing sampled textures (`ReadOnly`) to the argument buffer
    pub texture_encoder: SyncArgumentEncoder,
    /// Encoder for writing storage images (`ReadWrite`) to the argument buffer
    pub storage_image_encoder: SyncArgumentEncoder,
    /// Encoder for writing samplers to the argument buffer (`MTLDataType::Sampler`).
    /// Its `encoded_length()` is the authoritative per-slot stride for the sampler
    /// category; never hardcode 8 when encoding sampler offsets.
    pub sampler_encoder: SyncArgumentEncoder,
    /// Encoder for writing instance/primitive acceleration structures (when RT is available).
    pub accel_encoder: Option<SyncArgumentEncoder>,
    /// Frame-table selector + device table (arg slots 0–1) and N-frame ring guard.
    pub frame_table: Mutex<super::frame_table::MetalFrameTable>,
    /// Registry tracking resource indices in the argument buffer
    pub descriptors: Arc<Mutex<DescriptorRegistry>>,
    /// Bindless slot allocator and handle maps. Registration paths use it directly
    /// and never take [`Self::descriptors`].
    pub resource_registry: Arc<ResourceRegistry>,
    /// Runtime-global submission sequence (contexts signal their own shared events).
    pub timeline_next: Arc<AtomicU64>,
    /// Highest device-global seq scheduled on the GPU queue (used for idle / flush).
    pub timeline_scheduled_max: AtomicU64,
    /// Minimum completed horizon after a context is destroyed (never lowers `device_retired`).
    pub retired_floor: AtomicU64,
    /// Deferred GPU resource teardown until device timeline reaches the queued barrier.
    /// Wrapped in `Mutex` so `LogicalDevice` can be Arc-shared and `process_deletion_queue_up_to`
    /// can take `&self` — matching the pattern used by the Vulkan and DX12 backends (phase 5).
    pub deletion_queue: Mutex<DeletionQueue>,
    /// Serialises `command_buffer.commit()` across concurrent submits on this device.
    ///
    /// Metal's single `MTLCommandQueue` is thread-safe for `newCommandBuffer()` but
    /// `commit()` must be issued in timeline order.  Holding this lock only for the
    /// commit call (not all of `MetalState`) allows submit prep to overlap while still
    /// serialising the queue-enqueue moment.  Cloned out of `LogicalDevice` before
    /// recording begins so the global backend lock can be dropped before commit.
    pub queue_lock: Arc<Mutex<()>>,
    /// Serialises timeline allocation with submission-worker enqueue.
    ///
    /// Recording runs in parallel (see [`MetalShared`]), so two submissions
    /// can finish encoding in either order. Holding this lock across
    /// `preallocate_device_timeline` + enqueue keeps allocation order,
    /// worker FIFO order, and the per-context shared-event signal order
    /// identical on the single command queue: a later-allocated value can
    /// never be committed (and signaled) before an earlier one. It is held
    /// only for the commit tail, never across recording, and is distinct
    /// from [`Self::queue_lock`] because the inline-commit path executes
    /// the pending submit (which takes `queue_lock`) on the calling thread
    /// while this lock is held.
    ///
    /// Lock order: `commit_order_lock` → `descriptors` / per-context mutex
    /// / `queue_lock`. No path takes it while holding any of those.
    pub commit_order_lock: Mutex<()>,
    /// Async FIFO worker for `command_buffer.commit()` (render thread enqueues, worker runs).
    pub submission_worker: Arc<crate::backend::submission_worker::SubmissionWorker>,
    /// Incrementally maintained `useResources:count:usage:` sets subscribed to resource tables.
    pub residency: super::residency::DeviceResidency,
}

impl LogicalDevice {
    /// Buffer bound as `[[buffer(0)]]`. The Private copy when discrete placement stages uploads.
    pub(crate) fn gpu_argument_buffer(&self) -> &mtl::Buffer {
        self.argument_device
            .as_ref()
            .unwrap_or(&self.argument_buffer)
    }

    /// Drop deferred resources whose barrier is `<= completed`.
    ///
    /// When `completed_by_context` is provided, also reclaim bindless slots whose
    /// per-context last-use epochs have retired. Pass `None` only from paths that
    /// lack a full context snapshot (they must not free slots against a partial view).
    pub(crate) fn process_deletion_queue_up_to(
        &self,
        completed: u64,
        completed_by_context: Option<&HashMap<super::ContextHandle, u64>>,
    ) {
        self.deletion_queue
            .lock_unpoisoned()
            .process_up_to(completed);
        if let Some(map) = completed_by_context {
            self.descriptors
                .lock_unpoisoned()
                .drain_ready_slot_reclamations(map);
        }
    }
}

use super::super::shared::SlotAllocator;

/// LOCAL bindless slots owned by one texture.
#[derive(Default)]
pub struct MetalTextureSlots {
    /// Slot in the sampled-texture pool; covers all mip levels.
    pub sampled: Option<u32>,
    /// Storage-image slots indexed by mip level.
    pub storage: Vec<u32>,
}

impl TextureState {
    /// Extent of `mip_level`.
    ///
    /// # Errors
    /// `mip_level` is not below `mip_levels`.
    pub fn level_extent(&self, mip_level: u32) -> anyhow::Result<(u32, u32)> {
        anyhow::ensure!(
            mip_level < self.mip_levels,
            "mip_level {mip_level} out of range for {} mip levels",
            self.mip_levels
        );
        Ok((
            (self.width >> mip_level).max(1),
            (self.height >> mip_level).max(1),
        ))
    }
}

/// Handle-keyed slot maps owned by one shard of [`ResourceRegistry`].
#[derive(Default)]
struct HandleShard {
    /// (`local_index`, kind) per live buffer handle; the kind selects the free list on release.
    buffers: HashMap<BufferHandle, (u32, BufferKind)>,
    /// Every LOCAL slot a texture owns: one sampled slot and one storage-image slot per mip level.
    textures: HashMap<TextureHandle, MetalTextureSlots>,
    samplers: HashMap<SamplerHandle, u32>,
    accels: HashMap<AccelerationStructureHandle, u32>,
}

/// Slots parked until a GPU timeline barrier retires. Unit-test path only;
/// production reclaim goes through [`DescriptorRegistry::slot_last_seen`].
#[derive(Default)]
struct PendingFree {
    storage_buffer: Vec<(u32, TimelineValue)>,
    uniform_buffer: Vec<(u32, TimelineValue)>,
    texture: Vec<(u32, TimelineValue)>,
    storage_image: Vec<(u32, TimelineValue)>,
}

const REGISTRY_SHARD_BITS: u32 = 4;
const REGISTRY_SHARD_COUNT: usize = 1 << REGISTRY_SHARD_BITS;
/// 2^64 / golden ratio: spreads consecutive handles across shards.
const SHARD_HASH_MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;

/// Registry for tracking bindless resource indices
///
/// The layout matches `NgpuBindlessResources` in `bindless_resources.slang`.
/// Each category occupies [`MAX_RESOURCES_PER_CATEGORY`] slots:
/// - storageBuffers at indices `0..N`   (Scattered access)
/// - uniformBuffers at indices `N..2N`  (Broadcast access)
/// - textures at indices `2N..3N`       (Interpolated / `Texture2D`)
/// - storageImages at indices `3N..4N`  (Direct / `RWTexture2D`)
/// - samplers at indices `4N..5N`       (Filter config)
///
/// where `N = MAX_RESOURCES_PER_CATEGORY`.
///
/// Each category uses a [`SlotAllocator`] that recycles freed LOCAL indices
/// before minting new ones. The global argument-buffer encoding offset
/// is computed by adding the category's base (`*_global_index` helpers).
/// Metal's two-phase recycle (slots parked in `PendingFree` until the
/// GPU timeline advances past the barrier) is layered on top: pending slots are
/// promoted to the `SlotAllocator` free list by `drain_pending_slots_up_to`.
///
/// Handle maps are split into [`REGISTRY_SHARD_COUNT`] shards selected by a
/// multiplicative hash of the handle. All methods take `&self`.
///
/// Lock order: shard locks and the `pending` lock are leaves. No other lock is
/// taken while one is held, and no method holds two of them at once.
#[derive(Default)]
pub struct ResourceRegistry {
    storage_buffer: SlotAllocator,
    uniform_buffer: SlotAllocator,
    texture: SlotAllocator,
    storage_image: SlotAllocator,
    sampler: SlotAllocator,
    accel: SlotAllocator,
    pending: Mutex<PendingFree>,
    shards: [Mutex<HandleShard>; REGISTRY_SHARD_COUNT],
}

impl ResourceRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Lock the shard owning `handle`.
    ///
    /// The index is the top `REGISTRY_SHARD_BITS` bits of the hash, so it is
    /// below `REGISTRY_SHARD_COUNT`; the fallback to shard 0 is unreachable.
    fn shard(&self, handle: u64) -> std::sync::MutexGuard<'_, HandleShard> {
        let hash = handle.wrapping_mul(SHARD_HASH_MULTIPLIER) >> (u64::BITS - REGISTRY_SHARD_BITS);
        let [first, ..] = &self.shards;
        self.shards
            .get(usize::try_from(hash).unwrap_or(0))
            .unwrap_or(first)
            .lock_unpoisoned()
    }

    /// Live (Scattered, Broadcast) buffer counts. Diagnostic only; visits shards one at a time.
    fn live_buffer_counts(&self) -> (usize, usize) {
        self.shards
            .iter()
            .fold((0, 0), |(scattered, broadcast), shard| {
                let guard = shard.lock_unpoisoned();
                let s = guard
                    .buffers
                    .values()
                    .filter(|(_, kind)| *kind == BufferKind::Scattered)
                    .count();
                (scattered + s, broadcast + guard.buffers.len() - s)
            })
    }

    /// Register a storage buffer (Scattered access) - LOCAL indices `0..MAX_RESOURCES_PER_CATEGORY`.
    ///
    /// Reuses a freed slot if available (see `unregister_buffer`). Without
    /// this reuse, long-running apps that churn transient buffers every frame
    /// (e.g. pool views) exhaust the argument-buffer encoder in seconds.
    ///
    /// # Panics on overflow
    ///
    /// If the local index would exceed [`MAX_RESOURCES_PER_CATEGORY`], the
    /// returned slot would silently bleed into the next category's
    /// argument-buffer region (uniform buffers at 64-127). The shader's
    /// `ngpu_buf_ro<T>(slot)` would then read undefined / zero bytes
    /// from a wrong heap entry — observed as binning's
    /// `config.lines_size == 0` and a spurious `STAGE_FLATTEN` overflow.
    /// Reserve low storage-buffer slots (frame-table selector + device table).
    pub fn ensure_storage_start(&self, min: u32) {
        self.storage_buffer.ensure_minimum_next(min);
    }

    /// Failing fast surfaces the leak instead of producing corrupt frames.
    pub fn register_storage_buffer(&self, handle: BufferHandle) -> u32 {
        assert!(
            self.storage_buffer.next_fresh() < MAX_RESOURCES_PER_CATEGORY
                || self.storage_buffer.free_count() > 0,
            "storage-buffer bindless slots exhausted ({MAX_RESOURCES_PER_CATEGORY} max). \
             next_index={} free={} pending_free={} live (Scattered, Broadcast)={:?}. \
             Likely a per-frame leak in bind_map; check that all transient buffers \
             (config_buf, scene_buf, indirect_buf, etc.) are explicitly freed via \
             `recording.free_buffer(...)` and that `run_recording` evicts them at \
             the end of the frame.",
            self.storage_buffer.next_fresh(),
            self.storage_buffer.free_count(),
            self.pending.lock_unpoisoned().storage_buffer.len(),
            self.live_buffer_counts(),
        );
        let local_index = self.storage_buffer.alloc();
        self.shard(handle)
            .buffers
            .insert(handle, (local_index, BufferKind::Scattered));
        local_index
    }

    /// Register a uniform buffer (Broadcast access) — returns a LOCAL index.
    /// The global argument-buffer encoding offset is `uniform_global_index(local)`.
    ///
    /// Reuses a freed slot if available (see `unregister_buffer`).
    ///
    /// # Panics on overflow
    ///
    /// See [`Self::register_storage_buffer`] for the analogous rationale —
    /// a uniform-slot overflow would alias into the texture-index region
    /// and cause silent shader-side garbage reads.
    pub fn register_uniform_buffer(&self, handle: BufferHandle) -> u32 {
        assert!(
            self.uniform_buffer.next_fresh() < MAX_RESOURCES_PER_CATEGORY
                || self.uniform_buffer.free_count() > 0,
            "uniform-buffer bindless slots exhausted ({MAX_RESOURCES_PER_CATEGORY} max). \
             Likely a per-frame leak in bind_map for Broadcast buffers."
        );
        let local_index = self.uniform_buffer.alloc();
        self.shard(handle)
            .buffers
            .insert(handle, (local_index, BufferKind::Broadcast));
        local_index
    }

    /// Returns the global argument buffer index for a uniform buffer
    /// (local + `MAX_RESOURCES_PER_CATEGORY`), needed for encoding offsets.
    pub const fn uniform_global_index(local_index: u32) -> u32 {
        local_index + MAX_RESOURCES_PER_CATEGORY
    }

    /// Register a sampled texture (Interpolated / `Texture2D`) — returns a LOCAL index.
    /// Use `texture_global_index()` to get the argument buffer encoding offset.
    ///
    /// Reuses a freed slot if available (see `release_texture_slot`).
    pub fn register_texture(&self, handle: TextureHandle) -> u32 {
        let local_index = self.texture.alloc();
        self.shard(handle)
            .textures
            .entry(handle)
            .or_default()
            .sampled = Some(local_index);
        local_index
    }

    /// Return a sampled-texture LOCAL index to the free list so it can be
    /// reused by a subsequent `register_texture`.
    ///
    /// Pass `Some(barrier)` when any GPU command buffer is still in-flight
    /// that might still reference this slot's descriptor; the slot parks in
    /// the pending list until `drain_pending_slots_up_to(signaled)` promotes
    /// it. Pass `None` when the GPU is known idle.
    #[cfg_attr(not(test), expect(dead_code))]
    pub fn release_texture_slot(
        &self,
        local_index: u32,
        barrier: Option<TimelineValue>,
        slot_pinned: bool,
    ) {
        release_slot(
            local_index,
            barrier,
            slot_pinned,
            &mut self.pending.lock_unpoisoned().texture,
            &self.texture,
        );
    }

    /// Returns the global argument buffer index for a sampled texture.
    pub const fn texture_global_index(local_index: u32) -> u32 {
        local_index + 2 * MAX_RESOURCES_PER_CATEGORY
    }

    /// Register a storage image (Direct / `RWTexture2D`) — returns a LOCAL index.
    /// Use `storage_image_global_index()` to get the argument buffer encoding offset.
    /// Call once per mip level, in order: the returned slot addresses the next level.
    pub fn register_storage_image(&self, handle: TextureHandle) -> u32 {
        let local_index = self.storage_image.alloc();
        self.shard(handle)
            .textures
            .entry(handle)
            .or_default()
            .storage
            .push(local_index);
        local_index
    }

    /// Reserve a storage-image LOCAL index without binding it to a `TextureHandle`.
    ///
    /// Used for transient bindless slots that outlive any single `TextureHandle`
    /// but belong to a long-lived owner (e.g. a `Surface` that re-encodes a
    /// fresh drawable into the same slot every frame). The owner must release
    /// the slot via [`DescriptorRegistry::release_storage_image_slot`] when destroyed.
    pub fn reserve_storage_image_slot(&self) -> u32 {
        self.storage_image.alloc()
    }

    /// Associate a `TextureHandle` with a previously-reserved storage-image
    /// LOCAL index so `texture_bindless_index()` / `Texture::bindless_index()`
    /// resolves to the right slot. Does not bump any counters.
    pub fn bind_storage_image_slot(&self, handle: TextureHandle, local_index: u32) {
        self.shard(handle)
            .textures
            .entry(handle)
            .or_default()
            .storage = vec![local_index];
    }

    /// Returns the global argument buffer index for a storage image.
    pub const fn storage_image_global_index(local_index: u32) -> u32 {
        local_index + 3 * MAX_RESOURCES_PER_CATEGORY
    }

    /// Register a sampler — returns a LOCAL index for resource slots.
    /// Use `sampler_global_index()` to get the argument buffer encoding offset.
    pub fn register_sampler(&self, handle: SamplerHandle) -> u32 {
        let local_index = self.sampler.alloc();
        self.shard(handle).samplers.insert(handle, local_index);
        local_index
    }

    /// Returns the global argument buffer index for a sampler,
    /// needed for encoding offsets.
    pub const fn sampler_global_index(local_index: u32) -> u32 {
        local_index + 4 * MAX_RESOURCES_PER_CATEGORY
    }

    pub fn register_accel(&self, handle: AccelerationStructureHandle) -> u32 {
        let local_index = self.accel.alloc();
        self.shard(handle).accels.insert(handle, local_index);
        local_index
    }

    pub const fn accel_global_index(local_index: u32) -> u32 {
        local_index + 5 * MAX_RESOURCES_PER_CATEGORY
    }

    pub fn accel_slot_keys(&self, handle: AccelerationStructureHandle) -> Vec<MetalSlotKey> {
        self.shard(handle)
            .accels
            .get(&handle)
            .copied()
            .map_or_default(|index| vec![MetalSlotKey::Accel(index)])
    }

    pub fn extract_accel_slots(&self, handle: AccelerationStructureHandle) -> Vec<MetalSlotKey> {
        self.shard(handle)
            .accels
            .remove(&handle)
            .map_or_default(|index| vec![MetalSlotKey::Accel(index)])
    }

    /// Remove a buffer handle from the registry and return its LOCAL slot
    /// to the appropriate free list so subsequent `register_*_buffer` calls
    /// reuse it. Without this, per-frame buffer churn exhausts the
    /// argument-buffer window and the shader starts reading
    /// into corrupt / out-of-range descriptors.
    ///
    /// Pass `Some(barrier)` when any GPU command buffer that may still reference
    /// this slot's descriptor is still in-flight; the slot parks in the pending
    /// list and is promoted by `drain_pending_slots_up_to(signaled)` once
    /// `signaled >= barrier`. Pass `None` when the GPU is known idle.
    #[cfg_attr(not(test), expect(dead_code))]
    pub fn unregister_buffer(
        &self,
        handle: BufferHandle,
        barrier: Option<TimelineValue>,
        slot_pinned: bool,
    ) {
        let removed = self.shard(handle).buffers.remove(&handle);
        let Some((local_index, access)) = removed else {
            return;
        };
        let mut pending = self.pending.lock_unpoisoned();
        match access {
            BufferKind::Scattered => release_slot(
                local_index,
                barrier,
                slot_pinned,
                &mut pending.storage_buffer,
                &self.storage_buffer,
            ),
            BufferKind::Broadcast => release_slot(
                local_index,
                barrier,
                slot_pinned,
                &mut pending.uniform_buffer,
                &self.uniform_buffer,
            ),
        }
    }

    pub fn unregister_texture(&self, handle: TextureHandle) {
        self.shard(handle).textures.remove(&handle);
    }

    /// Bindless slot keys for every slot `handle` owns, without removing the registry entry.
    pub fn texture_slot_keys(&self, handle: TextureHandle) -> Vec<MetalSlotKey> {
        self.shard(handle)
            .textures
            .get(&handle)
            .map_or_default(|slots| {
                slots
                    .sampled
                    .map(MetalSlotKey::Texture)
                    .into_iter()
                    .chain(
                        slots
                            .storage
                            .iter()
                            .copied()
                            .map(MetalSlotKey::StorageImage),
                    )
                    .collect()
            })
    }

    pub fn unregister_sampler(&self, handle: SamplerHandle) {
        self.shard(handle).samplers.remove(&handle);
    }

    /// Bindless slot keys for `handle` without removing the registry entry.
    pub fn buffer_slot_keys(&self, handle: BufferHandle) -> Vec<MetalSlotKey> {
        self.shard(handle)
            .buffers
            .get(&handle)
            .map_or_default(|&(local_index, access)| {
                vec![MetalSlotKey::from_buffer(access, local_index)]
            })
    }

    /// Remove a buffer's handle mapping and return its slot key without recycling.
    pub fn extract_buffer_slots(&self, handle: BufferHandle) -> Vec<MetalSlotKey> {
        self.shard(handle)
            .buffers
            .remove(&handle)
            .map_or_default(|(local_index, access)| {
                vec![MetalSlotKey::from_buffer(access, local_index)]
            })
    }

    /// Return a slot to its category free list.
    pub fn free_slot(&self, key: MetalSlotKey) {
        match key {
            MetalSlotKey::StorageBuffer(i) => self.storage_buffer.free(i),
            MetalSlotKey::UniformBuffer(i) => self.uniform_buffer.free(i),
            MetalSlotKey::Texture(i) => self.texture.free(i),
            MetalSlotKey::StorageImage(i) => self.storage_image.free(i),
            MetalSlotKey::Accel(i) => self.accel.free(i),
        }
    }

    /// Promote pending slots whose GPU barrier has been signaled.
    ///
    /// Only entries where `barrier <= signaled` are moved to the [`SlotAllocator`]
    /// free list; entries still waiting for a higher timeline value stay pending.
    /// This is the per-frame call path — invoked on every `acquire_frame` /
    /// `present` so slots are recycled as soon as the GPU catches up.
    #[cfg_attr(not(test), expect(dead_code))]
    pub fn drain_pending_slots_up_to<F>(&self, signaled: TimelineValue, can_free: F)
    where
        F: Fn(MetalSlotKey) -> bool,
    {
        let ready = {
            let mut pending = self.pending.lock_unpoisoned();
            [
                take_ready(&mut pending.storage_buffer, signaled, |slot| {
                    can_free(MetalSlotKey::StorageBuffer(slot))
                }),
                take_ready(&mut pending.uniform_buffer, signaled, |slot| {
                    can_free(MetalSlotKey::UniformBuffer(slot))
                }),
                take_ready(&mut pending.texture, signaled, |slot| {
                    can_free(MetalSlotKey::Texture(slot))
                }),
                take_ready(&mut pending.storage_image, signaled, |slot| {
                    can_free(MetalSlotKey::StorageImage(slot))
                }),
            ]
        };
        let allocators = [
            &self.storage_buffer,
            &self.uniform_buffer,
            &self.texture,
            &self.storage_image,
        ];
        for (slots, allocator) in ready.into_iter().zip(allocators) {
            for slot in slots {
                allocator.free(slot);
            }
        }
    }

    /// Promote pending slots whose GPU barrier has been signaled.
    #[cfg(test)]
    pub fn drain_pending_slots_up_to_unpinned(&self, signaled: TimelineValue) {
        self.drain_pending_slots_up_to(signaled, |_| true);
    }

    /// Promote all pending slots unconditionally.
    ///
    /// Only safe to call after `wait_all_in_flight` has confirmed that no
    /// GPU command buffers are in-flight. For the per-frame path use
    /// `drain_pending_slots_up_to(signaled)` instead.
    #[cfg(test)]
    pub fn drain_pending_slots(&self) {
        self.drain_pending_slots_up_to_unpinned(TimelineValue::MAX);
    }

    /// Number of available (allocatable) slots in the given category.
    ///
    /// Includes both recycled free-list entries and not-yet-minted slots up to
    /// [`MAX_RESOURCES_PER_CATEGORY`]. Pending-free slots (awaiting GPU timeline)
    /// are counted as occupied.
    pub fn available_slots(&self, category: crate::types::ResourceCategory) -> u32 {
        let allocator = match category {
            crate::types::ResourceCategory::Scattered => &self.storage_buffer,
            crate::types::ResourceCategory::Broadcast => &self.uniform_buffer,
            crate::types::ResourceCategory::Texture => &self.texture,
            crate::types::ResourceCategory::StorageImage => &self.storage_image,
            crate::types::ResourceCategory::Sampler => &self.sampler,
            crate::types::ResourceCategory::Accel => &self.accel,
        };
        MAX_RESOURCES_PER_CATEGORY.saturating_sub(allocator.live_count())
    }

    /// Number of buffer slots currently waiting for GPU idle before reuse.
    /// Exposed for tests; not part of the public API.
    #[cfg(test)]
    pub fn pending_buffer_slot_count(&self) -> usize {
        let pending = self.pending.lock_unpoisoned();
        pending.storage_buffer.len() + pending.uniform_buffer.len()
    }

    /// Number of free storage-buffer slots ready for immediate reuse.
    /// Exposed for tests to verify recycling without touching internals.
    #[cfg(test)]
    pub fn free_storage_buffer_count(&self) -> usize {
        self.storage_buffer.free_count()
    }

    /// Number of free uniform-buffer slots ready for immediate reuse.
    #[cfg(test)]
    pub fn free_uniform_buffer_count(&self) -> usize {
        self.uniform_buffer.free_count()
    }
}

/// Remove and return the pending slots whose barrier is `<= signaled` and that `can_free` accepts.
#[cfg_attr(not(test), expect(dead_code))]
fn take_ready(
    pending: &mut Vec<(u32, TimelineValue)>,
    signaled: TimelineValue,
    can_free: impl Fn(u32) -> bool,
) -> Vec<u32> {
    let mut ready = Vec::new();
    while let Some(i) = pending
        .iter()
        .position(|&(slot, barrier)| barrier <= signaled && can_free(slot))
    {
        ready.push(pending.swap_remove(i).0);
    }
    ready
}

#[cfg_attr(not(test), expect(dead_code))]
fn release_slot(
    local_index: u32,
    barrier: Option<TimelineValue>,
    slot_pinned: bool,
    pending: &mut Vec<(u32, TimelineValue)>,
    alloc: &SlotAllocator,
) {
    if slot_pinned || barrier.is_some() {
        let b = barrier.unwrap_or(0);
        pending.push((local_index, b));
    } else {
        alloc.free(local_index);
    }
}

/// Runtime-shared descriptor registry.
///
/// Wraps `ResourceRegistry` (the bindless slot allocator) behind an `Arc<Mutex<>>`
/// so submit paths can acquire it independently of the global backend mutex.
///
/// Slot recycling follows the same model as Vulkan/DX12: every submit stamps
/// referenced slots into `slot_last_seen`, destroy queues a
/// [`PendingSlotReclamation`], and slots return to the free list only after
/// each referencing context has retired that epoch. Never recycle from `timeline_scheduled_max` or `TimelineValue::MAX`.
pub struct DescriptorRegistry {
    /// Shared with [`LogicalDevice::resource_registry`]; registration never needs this lock.
    pub resource_registry: Arc<ResourceRegistry>,
    /// Maps bindless slot → per-context last-submitted seq that referenced it.
    pub slot_last_seen: HashMap<MetalSlotKey, HashMap<super::ContextHandle, u64>>,
    /// Slots waiting for referencing contexts to retire before free-list return.
    pub pending_slot_reclamations: Vec<PendingSlotReclamation>,
}

impl DescriptorRegistry {
    pub(crate) fn new(resource_registry: Arc<ResourceRegistry>) -> Self {
        Self {
            resource_registry,
            slot_last_seen: HashMap::new(),
            pending_slot_reclamations: Vec::new(),
        }
    }

    /// Record that `ctx` submitted `seq` referencing each bindless slot in `slots`.
    pub(crate) fn record_slot_usage(
        &mut self,
        ctx: super::ContextHandle,
        seq: u64,
        slots: impl IntoIterator<Item = MetalSlotKey>,
    ) {
        for slot in slots {
            self.slot_last_seen
                .entry(slot)
                .or_default()
                .entry(ctx)
                .and_modify(|v| *v = (*v).max(seq))
                .or_insert(seq);
        }
    }

    /// Queue a slot for deferred reclamation once all referencing contexts retire.
    pub(crate) fn queue_slot_reclamation(&mut self, slot: MetalSlotKey) {
        let requirements: Vec<_> = self
            .slot_last_seen
            .remove(&slot)
            .map_or_default(|m| m.into_iter().collect());
        self.pending_slot_reclamations
            .push(PendingSlotReclamation { slot, requirements });
    }

    /// Reclaim all descriptor slots for a destroyed buffer handle.
    pub(crate) fn reclaim_buffer_slots(&mut self, handle: BufferHandle) {
        let slots = self.resource_registry.extract_buffer_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(slot);
        }
    }

    /// Queue deferred reclamation for a texture / storage-image local index.
    pub(crate) fn reclaim_texture_slot(&mut self, key: MetalSlotKey) {
        self.queue_slot_reclamation(key);
    }

    /// Return pending slots to the free list once every referencing context has retired.
    ///
    /// A missing context entry means the context was destroyed and is treated as retired.
    pub(crate) fn drain_ready_slot_reclamations(
        &mut self,
        completed_values: &HashMap<super::ContextHandle, u64>,
    ) {
        while let Some(i) = self.pending_slot_reclamations.iter().position(|entry| {
            entry.requirements.iter().all(|(ctx_id, required_seq)| {
                completed_values
                    .get(ctx_id)
                    .is_none_or(|&v| v >= *required_seq)
            })
        }) {
            let entry = self.pending_slot_reclamations.swap_remove(i);
            self.resource_registry.free_slot(entry.slot);
        }
    }

    /// Per-context requirements that must retire before a buffer's GPU resource can be
    /// released: `base` merged with every live `slot_last_seen` entry for this buffer's slots.
    pub(crate) fn bindless_retirement_requirements_for_buffer(
        &self,
        handle: BufferHandle,
        base: Vec<(super::ContextHandle, u64)>,
    ) -> Vec<(super::ContextHandle, u64)> {
        let slots = self.resource_registry.buffer_slot_keys(handle);
        let mut merged: HashMap<super::ContextHandle, u64> = base.into_iter().collect();
        for &slot in &slots {
            if let Some(map) = self.slot_last_seen.get(&slot) {
                for (ctx, seq) in map {
                    merged
                        .entry(*ctx)
                        .and_modify(|v| *v = (*v).max(*seq))
                        .or_insert(*seq);
                }
            }
        }
        merged.into_iter().collect()
    }

    /// Promote all pending reclamations unconditionally (GPU known idle).
    pub(crate) fn drain_pending_slots(&mut self) {
        self.drain_ready_slot_reclamations(&HashMap::new());
        #[cfg(test)]
        self.resource_registry.drain_pending_slots();
    }

    #[cfg_attr(not(test), expect(dead_code))]
    pub(crate) fn unregister_buffer(&mut self, handle: BufferHandle) {
        let () = self.reclaim_buffer_slots(handle);
    }

    pub(crate) fn unregister_texture(&self, handle: TextureHandle) {
        self.resource_registry.unregister_texture(handle);
    }

    #[expect(dead_code)]
    pub(crate) fn release_texture_slot(&mut self, local_index: u32) {
        self.reclaim_texture_slot(MetalSlotKey::Texture(local_index));
    }

    pub(crate) fn release_storage_image_slot(&mut self, local_index: u32) {
        self.reclaim_texture_slot(MetalSlotKey::StorageImage(local_index));
    }

    pub(crate) fn reclaim_accel_slots(
        &mut self,
        handle: AccelerationStructureHandle,
    ) -> Vec<MetalSlotKey> {
        let slots = self.resource_registry.extract_accel_slots(handle);
        for slot in slots.iter().copied() {
            self.queue_slot_reclamation(slot);
        }
        slots
    }

    pub(crate) fn bindless_retirement_requirements_for_accel(
        &self,
        handle: AccelerationStructureHandle,
        base: Vec<(super::ContextHandle, u64)>,
    ) -> Vec<(super::ContextHandle, u64)> {
        let slots = self.resource_registry.accel_slot_keys(handle);
        let mut merged: std::collections::HashMap<super::ContextHandle, u64> =
            base.into_iter().collect();
        for &slot in &slots {
            if let Some(map) = self.slot_last_seen.get(&slot) {
                for (ctx, seq) in map {
                    merged
                        .entry(*ctx)
                        .and_modify(|v| *v = (*v).max(*seq))
                        .or_insert(*seq);
                }
            }
        }
        merged.into_iter().collect()
    }
}

/// GPU buffer state.
#[derive(Clone)]
pub struct BufferState {
    pub device_handle: DeviceHandle,
    pub buffer: mtl::Buffer,
    /// Logical byte size (API-visible).
    pub size: u64,
    /// `true` when created via `MTLDevice.newBuffer` (jumbo) rather than a heap.
    #[cfg(test)]
    pub is_device_allocated: bool,
    /// Resolved once at allocation. `host_mapped()` is the CPU `contents()` check.
    pub placement: crate::backend::metal_storage::MetalBufferPlacement,
    /// Index in the global argument buffer (always present — heap required).
    pub arg_buffer_index: u32,
    pub flags: crate::types::BufferFlags,
    /// Structured-buffer element stride from buffer creation (for stride validation).
    pub element_stride: Option<u32>,
    /// Access pattern at creation (for argument-buffer re-encoding on resize).
    pub access: BufferKind,
    /// Grant-read staging buffer (shared storage, CPU-readable; no shader binding).
    pub is_withdraw_staging: bool,
    pub texture_copy_footprint: Option<crate::backend::TextureCopyFootprint>,
}

/// Shader module state with cached compiled stages.
pub struct ShaderState {
    pub device_handle: DeviceHandle,
    pub slang_source: String,
    /// Search paths for Slang module resolution
    pub search_paths: Vec<String>,
    /// Extra preprocessor defines (e.g. msaa, msaa8)
    pub defines: Vec<(String, String)>,
    /// Per-shader Slang optimization level
    pub optimization_level: crate::types::OptimizationLevel,
    /// Compiled vertex shader library
    pub vertex_library: Option<Library>,
    /// Compiled fragment shader library
    pub fragment_library: Option<Library>,
    /// Compiled compute shader library
    pub compute_library: Option<Library>,
    /// Compiled libraries for ray-tracing / mesh / amplification stages.
    pub extra_libraries: HashMap<crate::slang::SlangStage, Library>,
    /// Reflection data for bindless rendering (`ParameterBlock` layouts)
    pub reflection: Option<crate::slang::ShaderReflection>,
    /// Pending struct layout validation on first stage compile; cleared after success.
    pub layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    pub stage_slot_remaps: HashMap<crate::slang::SlangStage, HashMap<String, u32>>,
    pub remapped_libraries: HashMap<(u32, u64), Library>,
}

/// Graphics pipeline state.
pub struct PipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline: RenderPipelineState,
    pub depth_stencil: Option<mtl::DepthStencilState>,
    pub primitive_type: MTLPrimitiveType,
    /// Per push-constant slot category expectations from shader analysis.
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    /// Per push-constant slot expected element stride (bytes) from reflection.
    pub binding_element_strides: Vec<Option<u32>>,
    /// Human-readable identifier for debugging.
    pub shader_debug_name: String,
    /// Mesh (+ optional object) pipeline created from [`MTLMeshRenderPipelineDescriptor`].
    pub is_mesh: bool,
    /// `threadsPerObjectThreadgroup` for [`draw_mesh_threadgroups`] (`0,0,0` if no object shader).
    pub object_threadgroup: mtl::MTLSize,
    /// `threadsPerMeshThreadgroup` from `[numthreads]` on the mesh entry.
    pub mesh_threadgroup: mtl::MTLSize,
}

/// Compute pipeline state.
pub struct ComputePipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline: mtl::ComputePipelineState,
    /// Thread group size from [numthreads(x, y, z)] attribute
    pub workgroup_size: [u32; 3],
    /// Per push-constant slot category expectations from shader analysis.
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    /// Per push-constant slot expected element stride (bytes) from reflection.
    pub binding_element_strides: Vec<Option<u32>>,
    /// Human-readable identifier for debugging.
    pub shader_debug_name: String,
}

/// GPU render target state.
pub struct RenderTargetState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    /// Color attachments as sampled textures in the texture table, in attachment order.
    /// Owned by this render target; destroyed with it.
    pub colors: Vec<TextureHandle>,
    /// Multisampled textures rendered into and resolved to `colors`; empty without MSAA.
    pub msaa: Vec<mtl::Texture>,
    /// Depth buffer (optional)
    pub depth_texture: Option<mtl::Texture>,
}

/// GPU texture state.
pub struct TextureState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub texture: mtl::Texture,
    /// Number of mip levels in the texture.
    pub mip_levels: u32,
    /// LOCAL storage-image slots (`storageImages[]`) indexed by mip level.
    /// Empty for sampled-only textures.
    pub storage_arg_indices: Vec<u32>,
    /// Texture views backing `storage_arg_indices` when `mip_levels > 1`
    /// (a single-level texture encodes `texture` itself, so this is empty).
    pub storage_views: Vec<mtl::Texture>,
    /// LOCAL index in the sampled-texture pool (`textures[]`), covering all mip levels.
    pub sampled_arg_buffer_index: Option<u32>,
    /// `true` when the texture has storage-image slots (read/write residency).
    pub is_storage_image: bool,
    /// When true, the slot is owned by a long-lived entity (e.g. a `Surface`
    /// that re-encodes its drawable each frame) and should NOT be released
    /// when this `TextureState` is dropped. The owner manages slot lifetime.
    pub slot_owned_externally: bool,
    /// `true` when allocated from a Ngpu-owned `MTLHeap` (`texture_heap` or
    /// transient heap). Heap-resident textures are already covered by
    /// `use_heap` and don't need individual `use_resource` calls.
    #[cfg_attr(not(test), expect(dead_code))]
    pub is_heap_allocated: bool,
}

/// GPU sampler state.
pub struct SamplerState_ {
    pub device_handle: DeviceHandle,
    /// Held so the GPU sampler stays resident in memory while its resource ID is
    /// encoded in the argument buffer. The field is never read after construction;
    /// Dropping it early would invalidate
    /// the GPU-side binding.
    pub sampler: SamplerState,
    /// Index in the global argument buffer (always present).
    pub arg_buffer_index: u32,
}

pub struct AccelState {
    pub device_handle: DeviceHandle,
    pub is_tlas: bool,
    pub accel: mtl::AccelerationStructure,
    pub scratch: mtl::Buffer,
    pub max_primitives: u32,
    pub max_vertices: u32,
    pub vertex_stride: u32,
    pub arg_buffer_index: u32,
}

/// Maximum number of frames that can be in-flight at once.
pub const MAX_FRAMES_IN_FLIGHT: usize = 3;

/// Surface (`CAMetalLayer`) state for window presentation.
pub struct SurfaceState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    /// Depth buffer (optional)
    pub depth_format: Option<DepthFormat>,
    pub depth_texture: Option<mtl::Texture>,
    /// Current frame index (`0..MAX_FRAMES_IN_FLIGHT`)
    pub current_frame: usize,
    /// The `CAMetalLayer` (stored as raw pointer for objc interop)
    pub layer: *mut std::ffi::c_void,
    /// iOS: layer was `addSublayer`'d onto a non-Metal UIView layer and must
    /// follow the view bounds (winit's UIKit view is often a plain `CALayer`).
    #[cfg(target_os = "ios")]
    pub ios_hosted_as_sublayer: bool,
    /// Per-slot acquired `CAMetalDrawables` (set during acquire, cleared on present).
    pub drawable_slots: [Option<*mut std::ffi::c_void>; MAX_FRAMES_IN_FLIGHT],
    /// Texture handle for each slot's drawable (registered for bindless access).
    pub drawable_texture_handles: [Option<TextureHandle>; MAX_FRAMES_IN_FLIGHT],
    /// Texture handle for the most recently acquired frame (for `frame_texture()`).
    pub current_texture_handle: Option<TextureHandle>,
    /// Triple-buffered storage-image LOCAL indices reserved at surface create.
    /// Each frame uses `bindless_storage_slots[current_frame]` so the CPU never
    /// re-encodes a slot that the GPU is still reading from a previous frame.
    /// Released back to the device's `ResourceRegistry` free list on surface destroy.
    pub bindless_storage_slots: [u32; MAX_FRAMES_IN_FLIGHT],
    /// Device timeline value of the last present that used each slot's drawable.
    /// `acquire` must wait for it before re-encoding the slot: cheap-to-record frames can
    /// put the CPU more than `MAX_FRAMES_IN_FLIGHT` frames ahead of the GPU.
    pub bindless_slot_last_use: [TimelineValue; MAX_FRAMES_IN_FLIGHT],
    /// Current present mode
    pub present_mode: crate::types::PresentMode,
    /// Frame-scoped GPU commands submitted with the surface frame.
    pub frame_pending_gpu_commands: Vec<crate::backend::GpuCommand>,
    pub pending_acquire_count: u32,
    pub last_acquired_image_index: Option<u32>,
}

unsafe impl Send for SurfaceState {}
unsafe impl Sync for SurfaceState {}

/// Physical Metal GPU adapter (the `MTLDevice` is both adapter and device substrate).
pub struct MetalAdapterInfo {
    pub device: mtl::Device,
    pub adapter_id: u32,
}

/// `Arc`-wrapped logical device — cloned out of `MetalState` before the global backend
/// lock is dropped so submit paths can hold per-device state independently (phase 5).
pub type SharedLogicalDevice = Arc<LogicalDevice>;

/// `Arc<Mutex>`-wrapped per-context state — allows submit paths to lock only the
/// submitting context rather than all of `MetalState` (phase 5).
pub type SharedMetalSubmissionContext = Arc<Mutex<MetalSubmissionContext>>;

/// Device table.
pub(super) struct DeviceState {
    pub logical: HashMap<DeviceHandle, SharedLogicalDevice>,
    pub next_handle: DeviceHandle,
}

/// Submission-context table.
pub(super) struct ContextState {
    pub map: HashMap<super::ContextHandle, SharedMetalSubmissionContext>,
    pub next_id: super::ContextHandle,
}

/// Handle-keyed resource tables.
///
/// Bindless slots live per device in [`LogicalDevice::resource_registry`] and
/// [`LogicalDevice::descriptors`]; upload staging lives per context in
/// [`MetalSubmissionContext::staging_belt`] and
/// [`MetalSubmissionContext::texture_staging_pool`].
pub(super) struct ResourceTables {
    pub buffers: crate::observer::ObservableTable<BufferHandle, BufferState, DeviceHandle>,
    pub next_buffer_handle: BufferHandle,
    pub shaders: HashMap<ShaderHandle, ShaderState>,
    pub next_shader_handle: ShaderHandle,
    pub pipelines: HashMap<PipelineHandle, PipelineState>,
    pub next_pipeline_handle: PipelineHandle,
    pub compute_pipelines: HashMap<ComputePipelineHandle, ComputePipelineState>,
    pub next_compute_pipeline_handle: ComputePipelineHandle,
    pub render_targets: HashMap<RenderTargetHandle, RenderTargetState>,
    pub next_render_target_handle: RenderTargetHandle,
    pub surfaces: HashMap<SurfaceHandle, SurfaceState>,
    pub next_surface_handle: SurfaceHandle,
    pub textures: crate::observer::ObservableTable<TextureHandle, TextureState, DeviceHandle>,
    pub next_texture_handle: TextureHandle,
    pub samplers: HashMap<SamplerHandle, SamplerState_>,
    pub next_sampler_handle: SamplerHandle,
    pub accels:
        crate::observer::ObservableTable<AccelerationStructureHandle, AccelState, DeviceHandle>,
    pub next_accel_handle: AccelerationStructureHandle,
}

impl ResourceTables {
    pub(super) fn new() -> Self {
        Self {
            buffers: crate::observer::ObservableTable::with_scope(|b| b.device_handle),
            next_buffer_handle: 1,
            shaders: HashMap::new(),
            next_shader_handle: 1,
            pipelines: HashMap::new(),
            next_pipeline_handle: 1,
            compute_pipelines: HashMap::new(),
            next_compute_pipeline_handle: 1,
            render_targets: HashMap::new(),
            next_render_target_handle: 1,
            surfaces: HashMap::new(),
            next_surface_handle: 1,
            textures: crate::observer::ObservableTable::with_scope(|t| t.device_handle),
            next_texture_handle: 1,
            samplers: HashMap::new(),
            next_sampler_handle: 1,
            accels: crate::observer::ObservableTable::with_scope(|a| a.device_handle),
            next_accel_handle: 1,
        }
    }
}

impl DeviceState {
    pub(super) fn new() -> Self {
        Self {
            logical: HashMap::new(),
            next_handle: 1,
        }
    }
}

impl ContextState {
    pub(super) fn new() -> Self {
        Self {
            map: HashMap::new(),
            next_id: 1,
        }
    }
}

/// Backend tables shared between [`super::MetalBackend`] and every
/// per-context submit session (mirrors the mock backend's `MockShared`).
///
/// Sessions clone this handle at context creation and record under a read
/// guard, so submissions encode in parallel without the global backend
/// mutex. Table mutation (resource create/destroy, surface state, shader
/// compilation) takes the write guard through `MetalBackend` and therefore
/// still excludes in-flight recording, as the global mutex did before.
/// Per-device and per-context state reached through the tables already has
/// its own interior synchronisation (`Arc<LogicalDevice>` fields,
/// `Arc<Mutex<MetalSubmissionContext>>`, [`super::mtl::SyncArgumentEncoder`]);
/// the `Exclusive` command buffer of a submission is created, encoded, and
/// handed to the submission worker on the recording thread and is never
/// shared. See [`crate::sync::SharedState`] for the lock contract.
pub(super) type MetalShared = crate::sync::SharedState<MetalState>;

/// Consolidated Metal backend state.
pub(super) struct MetalState {
    /// Physical adapters discovered at backend init.
    pub adapters: Vec<MetalAdapterInfo>,
    /// Set once any GPU wait has timed out (the GPU has wedged in a compute
    /// shader without the driver watchdog noticing). Subsequent waits fail
    /// fast instead of burning the full timeout budget per frame, letting
    /// the app cascade errors quickly and exit cleanly rather than appearing
    /// frozen for tens of seconds while each frame times out.
    pub device_lost: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub devices: DeviceState,
    pub contexts: ContextState,
    pub resources: ResourceTables,
    /// `None` after release via [`crate::runtime::Runtime::release_idle_shader_compiler`].
    /// Re-created automatically on demand when a shader must be lazily compiled.
    pub slang_compiler: Option<crate::slang::SlangCompiler>,
    pub validation: crate::validation_env::Validation,
}

impl MetalState {
    #[inline]
    pub(super) fn slang_compiler_mut_or_init(
        &mut self,
    ) -> anyhow::Result<&mut crate::slang::SlangCompiler> {
        use anyhow::Context;
        let compiler = match self.slang_compiler.take() {
            Some(compiler) => compiler,
            None => {
                crate::slang::SlangCompiler::new().context("Failed to create Slang compiler")?
            }
        };
        Ok(self.slang_compiler.insert(compiler))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argument_buffer_layout_matches_category_capacity() {
        assert_eq!(MAX_RESOURCES_PER_CATEGORY, 16_384);
        assert_eq!(
            ARGUMENT_BUFFER_SIZE,
            6 * u64::from(MAX_RESOURCES_PER_CATEGORY) * std::mem::size_of::<u64>() as u64
        );
    }

    #[test]
    fn storage_registry_can_cross_previous_capacity() {
        let reg = ResourceRegistry::new();
        for index in 0..=8192_u32 {
            assert_eq!(reg.register_storage_buffer(u64::from(index)), index);
        }
    }

    /// Regression test for the "black screen after ~540 frames" bug.
    ///
    /// Before the free-list fix, `register_storage_buffer` bumped a monotonic
    /// counter with every call and `unregister_buffer` merely deleted the
    /// `HashMap` entry — the LOCAL slot was leaked. Per-frame pool-view churn
    /// blew through the 64-slot storage-buffer window in ~9 s and subsequent
    /// slots bled into the uniform/texture/storage-image categories, which
    /// corrupted the surface drawable and wedged the GPU.
    ///
    /// This test would have failed: after 64 register+unregister cycles, the
    /// 65th registration would have returned slot 64 instead of recycling 0.
    #[test]
    fn storage_buffer_slots_are_reused_after_unregister() {
        let reg = ResourceRegistry::new();
        let mut all_indices = Vec::new();

        for handle in 0..(u64::from(MAX_RESOURCES_PER_CATEGORY) * 4) {
            let idx = reg.register_storage_buffer(handle);
            all_indices.push(idx);
            reg.unregister_buffer(handle, None, false);
        }

        assert!(
            all_indices.iter().all(|&i| i < MAX_RESOURCES_PER_CATEGORY),
            "storage buffer slots escaped the 0..{} window: {:?}",
            MAX_RESOURCES_PER_CATEGORY,
            all_indices
                .iter()
                .filter(|&&i| i >= MAX_RESOURCES_PER_CATEGORY)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn uniform_buffer_slots_are_reused_after_unregister() {
        let reg = ResourceRegistry::new();
        let mut all_indices = Vec::new();
        for handle in 0..(u64::from(MAX_RESOURCES_PER_CATEGORY) * 4) {
            let idx = reg.register_uniform_buffer(handle);
            all_indices.push(idx);
            reg.unregister_buffer(handle, None, false);
        }
        assert!(
            all_indices.iter().all(|&i| i < MAX_RESOURCES_PER_CATEGORY),
            "uniform buffer slots escaped the 0..{} window: {:?}",
            MAX_RESOURCES_PER_CATEGORY,
            all_indices
                .iter()
                .filter(|&&i| i >= MAX_RESOURCES_PER_CATEGORY)
                .collect::<Vec<_>>()
        );
    }

    /// Ensure a Broadcast handle freed via `unregister_buffer` goes to the
    /// uniform free list (not the storage list), so a subsequent Scattered
    /// registration can't accidentally re-hand out a uniform-local index
    /// that isn't actually free in the storage category.
    #[test]
    fn unregister_routes_slot_to_correct_category() {
        let reg = ResourceRegistry::new();
        let h_uni: BufferHandle = 10;
        let h_sto: BufferHandle = 20;

        let _ = reg.register_uniform_buffer(h_uni);
        let _ = reg.register_storage_buffer(h_sto);
        reg.unregister_buffer(h_uni, None, false);
        reg.unregister_buffer(h_sto, None, false);

        assert_eq!(
            reg.free_uniform_buffer_count(),
            1,
            "uniform free list should have reclaimed the uniform slot"
        );
        assert_eq!(
            reg.free_storage_buffer_count(),
            1,
            "storage free list should have reclaimed the storage slot"
        );
    }

    /// Slots recycled via the free list must hand back the most recently
    /// freed index first (LIFO) — primarily to make behavior deterministic
    /// for tests, and to keep hot slots warm.
    #[test]
    fn freed_storage_buffer_slot_is_reused_lifo() {
        let reg = ResourceRegistry::new();
        let h0: BufferHandle = 1;
        let h1: BufferHandle = 2;

        let i0 = reg.register_storage_buffer(h0);
        let i1 = reg.register_storage_buffer(h1);
        assert_eq!(i0, 0);
        assert_eq!(i1, 1);

        reg.unregister_buffer(h0, None, false);
        reg.unregister_buffer(h1, None, false);

        let h2: BufferHandle = 3;
        let i2 = reg.register_storage_buffer(h2);
        assert_eq!(i2, 1, "expected LIFO reuse of freed slot");
    }

    /// Deferred release: slots freed while `defer=true` must not be reused by
    /// the next `register_*` call — they stay in the pending list until
    /// `drain_pending_slots()` promotes them. This is the core mechanism
    /// protecting against descriptor-aliasing with in-flight GPU work.
    #[test]
    fn deferred_buffer_slot_is_not_reused_until_drain() {
        let reg = ResourceRegistry::new();
        let h0: BufferHandle = 1;

        let i0 = reg.register_storage_buffer(h0);
        assert_eq!(i0, 0);

        reg.unregister_buffer(h0, Some(1), false);
        assert_eq!(
            reg.pending_buffer_slot_count(),
            1,
            "expected slot to land in pending"
        );

        let h1: BufferHandle = 2;
        let i1 = reg.register_storage_buffer(h1);
        assert_eq!(
            i1, 1,
            "register_storage_buffer must not recycle a still-pending slot"
        );

        reg.drain_pending_slots();
        assert_eq!(reg.pending_buffer_slot_count(), 0);

        reg.unregister_buffer(h1, None, false);
        let h2: BufferHandle = 3;
        let i2 = reg.register_storage_buffer(h2);
        assert_eq!(i2, 1, "LIFO pick from free list after drain");
    }

    /// Drain must route pending slots back to the right category (storage vs
    /// uniform). A bug here would let a pending uniform slot show up as a
    /// "free" storage slot and vice versa.
    #[test]
    fn drain_pending_routes_to_correct_category() {
        let reg = ResourceRegistry::new();
        let h_sto: BufferHandle = 10;
        let h_uni: BufferHandle = 20;
        let _ = reg.register_storage_buffer(h_sto);
        let _ = reg.register_uniform_buffer(h_uni);

        reg.unregister_buffer(h_sto, Some(1), false);
        reg.unregister_buffer(h_uni, Some(1), false);
        reg.drain_pending_slots();

        assert_eq!(reg.free_storage_buffer_count(), 1);
        assert_eq!(reg.free_uniform_buffer_count(), 1);
        assert_eq!(reg.pending_buffer_slot_count(), 0);
    }

    /// Texture slots must honor the same deferred-release pattern. In the
    /// pre-fix behaviour, a font-atlas texture slot could be recycled while
    /// the previous frame's compute shader was still reading it, producing
    /// the "glitchy stats-overlay text" symptom.
    #[test]
    fn deferred_texture_slot_is_not_reused_until_drain() {
        let reg = ResourceRegistry::new();
        let h0: TextureHandle = 100;
        let i0 = reg.register_texture(h0);
        reg.release_texture_slot(i0, Some(1), false);

        let h1: TextureHandle = 101;
        let i1 = reg.register_texture(h1);
        assert_ne!(
            i1, i0,
            "texture slot must not be recycled while still pending"
        );

        reg.drain_pending_slots();
        reg.release_texture_slot(i1, None, false);
        let h2: TextureHandle = 102;
        let i2 = reg.register_texture(h2);
        assert!(
            i2 == i0 || i2 == i1,
            "expected texture slot reuse after drain, got {i2}"
        );
    }

    /// LIFO slot reuse resumes once last-use epochs retire.
    #[test]
    fn lifo_slot_reuse_after_last_use_retires() {
        let mut dr = DescriptorRegistry::new(Arc::default());
        let h0: BufferHandle = 3;
        let i0 = dr.resource_registry.register_storage_buffer(h0);
        let key = MetalSlotKey::StorageBuffer(i0);
        let ctx = 1u64;

        dr.record_slot_usage(ctx, 1, [key]);
        dr.unregister_buffer(h0);
        let mut completed = HashMap::new();
        completed.insert(ctx, 1);
        dr.drain_ready_slot_reclamations(&completed);

        let h1: BufferHandle = 4;
        let i1 = dr.resource_registry.register_storage_buffer(h1);
        assert_eq!(i1, i0, "LIFO reuse after drain");
    }

    #[test]
    fn slot_last_seen_gates_reclaim_until_context_retires() {
        let mut dr = DescriptorRegistry::new(Arc::default());
        let h0: BufferHandle = 5;
        let i0 = dr.resource_registry.register_storage_buffer(h0);
        let key = MetalSlotKey::StorageBuffer(i0);
        let ctx_a = 10u64;
        let ctx_b = 11u64;

        dr.record_slot_usage(ctx_a, 5, [key]);
        dr.record_slot_usage(ctx_b, 7, [key]);
        dr.unregister_buffer(h0);

        let mut completed = HashMap::new();
        completed.insert(ctx_a, 5);
        completed.insert(ctx_b, 6);
        dr.drain_ready_slot_reclamations(&completed);
        assert_eq!(dr.resource_registry.free_storage_buffer_count(), 0);

        completed.insert(ctx_b, 7);
        dr.drain_ready_slot_reclamations(&completed);
        assert_eq!(dr.resource_registry.free_storage_buffer_count(), 1);
        assert_eq!(
            dr.resource_registry.register_storage_buffer(6),
            i0,
            "reclaimed slot must be reusable"
        );
    }
}
