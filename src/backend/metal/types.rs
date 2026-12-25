//! Bindless via Argument Buffers Tier 2: resources in `MTLHeap`s (Shared on
//! Apple-family, Private on Intel/discrete where Shared heaps abort), GPU IDs in
//! a global argument buffer, residency via `useHeap()`.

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

/// Per-category cap; must match `NGPU_MAX_RESOURCES` in `bindless_resources.slang`.
pub const MAX_RESOURCES_PER_CATEGORY: u32 = 16_384;

pub const ARGUMENT_BUFFER_SIZE: u64 =
    6 * MAX_RESOURCES_PER_CATEGORY as u64 * std::mem::size_of::<u64>() as u64;

/// Slang: entry-point params at `[[buffer(1)]]`, `gNgpu` block at `[[buffer(0)]]`.
pub const RESOURCE_SLOT_BUFFER: u64 = 1;

/// Slots 0-1 reserved (argument buffer, resource slots); vertex data above.
pub const VERTEX_BUFFER_START_SLOT: u64 = 2;

pub use super::super::shared::PushLayout;

const MIN_HEAP_SIZE: u64 = 64 * 1024 * 1024;

const MIN_OVERFLOW_HEAP_SIZE: u64 = 16 * 1024 * 1024;

/// Overflow cap: beyond it allocation returns `None`; caller waits or pipelines less.
const MAX_OVERFLOW_HEAPS: usize = 16;

/// Heap size cap: larger requests indicate an upstream bug (stale estimate,
/// wraparound); fail cleanly instead of OOM. Raise if a workload needs it.
pub(super) const MAX_HEAP_SIZE: u64 = 1024 * 1024 * 1024;

/// Primary heap right-sized between frames plus on-demand overflow heaps.
/// No fragmentation concern: transient allocation is monotonic within a frame.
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

    /// Primary, then overflow, then new overflow; `None` above [`MAX_HEAP_SIZE`].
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

    pub const fn buffer_count(&self) -> u32 {
        self.buffer_count
    }

    pub const fn overflow_count(&self) -> usize {
        self.overflow.len()
    }

    /// Peak bytes since last reset.
    pub const fn high_water_mark(&self) -> u64 {
        self.high_water_mark
    }

    pub const fn primary_size(&self) -> u64 {
        self.primary_size
    }

    pub fn use_heaps_for_compute(&self, encoder: &mtl::ComputeCommandEncoderRef) {
        if !self.has_buffers() {
            return;
        }
        encoder.useHeap(&self.primary);
        for heap in &self.overflow {
            encoder.useHeap(heap);
        }
    }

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

    /// After a frame: grow primary to 1.5x peak (pow2) if overflow was used; drop overflow.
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

    /// Drop empty overflow heaps; no GPU idle required.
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

    /// Right-size primary (grow, or shrink past 4x). Call after old buffers are
    /// freed and GPU idle, before the next large allocation.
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

    #[cfg(test)]
    pub fn heap_storage_mode(&self) -> mtl::MTLStorageMode {
        self.primary.storageMode()
    }

    fn create_heap(&self, size: u64) -> Option<Heap> {
        new_tracked_heap(&self.device, size, self.primary.storageMode())
    }
}

/// Size-class blocks first ([`super::texture_class_heap`]); fallback is the
/// primary + overflow hierarchy.
pub struct TextureHeapAllocator {
    device: mtl::Device,
    classes: super::texture_class_heap::TextureClassHeaps,
    primary: Heap,
    overflow: Vec<Heap>,
    /// Telemetry only; not read in production.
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

    /// Class blocks, then primary/overflow; overflow creation capped.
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

    /// Drop empty overflow/class heaps after GPU retirement.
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

    pub const fn texture_count(&self) -> u32 {
        self.texture_count
    }

    pub const fn overflow_count(&self) -> usize {
        self.overflow.len()
    }

    pub fn use_heaps_for_compute(&self, encoder: &mtl::ComputeCommandEncoderRef) {
        if !self.has_textures() {
            return;
        }
        encoder.useHeap(&self.primary);
        for heap in self.overflow.iter().chain(self.classes.heaps()) {
            encoder.useHeap(heap);
        }
    }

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

/// Tracked heap; Shared on Apple-family, Private otherwise (never Managed).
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

/// Payloads held only for `Drop`: dropped once the timeline signals, releasing
/// the MTL object. Nothing reads the fields.
#[expect(dead_code)]
pub enum PendingDeletion {
    Buffer {
        buffer: mtl::Buffer,
    },
    Texture {
        texture: mtl::Texture,
        /// Argument buffer references these until retirement.
        views: Vec<mtl::Texture>,
    },
    Sampler {
        sampler: SamplerState,
    },
    Accel {
        accel: mtl::AccelerationStructure,
        scratch: mtl::Buffer,
    },
    /// Kept until the command buffer completes.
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

    /// Drop resources whose barrier signaled, releasing MTL objects.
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

/// Waiter signaled from the shared-event listener; no polling.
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

    pub fn completed_value(&self) -> u64 {
        *self.inner.0.lock_unpoisoned()
    }

    /// Block until `target` signals; `false` on timeout.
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

pub struct MetalSubmissionContext {
    pub device: super::DeviceHandle,
    pub timeline_event: SharedEvent,
    pub timeline_waiter: TimelineWaiter,
    pub gpu_timing: Arc<crate::context::GpuTimingAccumulator>,
    /// Nanoseconds the last host wait took.
    pub host_wait_estimate_ns: Arc<std::sync::atomic::AtomicU64>,
    pub signal_queue: std::sync::Arc<crate::signal::SignalQueue>,
    pub last_submitted_seq: u64,
    pub in_flight_command_buffers:
        VecDeque<(crate::timeline::TimelineValue, mtl::CommandBufferWait)>,
    pub reclamation_context: Option<(std::thread::ThreadId, u64)>,
    /// Drained on `poll_signals`.
    pub pending_swapchain_returns: Arc<Mutex<Vec<(super::SurfaceHandle, u32)>>>,
    /// `WriteBuffer` fast-path gate.
    pub last_committed_timeline: Option<crate::timeline::TimelineValue>,
    pub staging_belt: super::staging::StagingBelt,
    pub texture_staging_pool: super::staging::TextureStagingPool,
    /// Drained on this context's timeline, not the device horizon; deletions under
    /// an installed reclamation context route here. See issue #190.
    pub deletion_queue: DeletionQueue,
    pub residency: super::residency::ContextResidencySlot,
}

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

pub struct PendingSlotReclamation {
    pub slot: MetalSlotKey,
    pub requirements: Vec<(super::ContextHandle, u64)>,
}

/// Requires Argument Buffers Tier 2.
pub struct LogicalDevice {
    pub device: mtl::Device,
    /// Single queue for all contexts: FIFO commit order. Slot recycling uses
    /// per-slot `slot_last_seen` epochs; teardown barrier is their max.
    pub command_queue: CommandQueue,

    /// Shared heaps on Apple silicon; Private on Intel/discrete.
    pub memory: crate::backend::metal_storage::MetalStoragePlan,

    pub heap_allocator: Mutex<HeapAllocator>,
    pub texture_heap: Mutex<TextureHeapAllocator>,
    /// CPU staging for slot encodes; never bound to the GPU directly.
    pub argument_buffer: mtl::Buffer,
    /// Private GPU-read snapshot, blit-copied per command buffer.
    pub argument_device: mtl::Buffer,
    /// Orders the snapshot blit before the encoder that reads it; hazard
    /// tracking alone left first-use dispatches reading stale slots.
    pub snapshot_fence: mtl::Fence,
    pub argument_encoder: SyncArgumentEncoder,
    pub texture_encoder: SyncArgumentEncoder,
    pub storage_image_encoder: SyncArgumentEncoder,
    /// Samplers; `encoded_length()` is the authoritative slot stride, never 8.
    pub sampler_encoder: SyncArgumentEncoder,
    pub accel_encoder: Option<SyncArgumentEncoder>,
    pub frame_table: Mutex<super::frame_table::MetalFrameTable>,
    pub descriptors: Arc<Mutex<DescriptorRegistry>>,
    /// Registration uses this directly, never [`Self::descriptors`].
    pub resource_registry: Arc<ResourceRegistry>,
    /// Contexts signal their own shared events.
    pub timeline_next: Arc<AtomicU64>,
    /// Idle/flush horizon.
    pub timeline_scheduled_max: AtomicU64,
    /// Never lowers `device_retired`.
    pub retired_floor: AtomicU64,
    /// `Mutex` so `process_deletion_queue_up_to` can take `&self` on the shared device.
    pub deletion_queue: Mutex<DeletionQueue>,
    /// Serializes `commit()` in timeline order; held only for the commit call.
    /// Cloned out before recording so the backend lock can drop first.
    pub queue_lock: Arc<Mutex<()>>,
    /// Serializes timeline allocation with worker enqueue, so allocation, FIFO, and
    /// signal order agree. Held only for the commit tail; distinct from
    /// [`Self::queue_lock`], which the inline path takes while this is held.
    /// Lock order: this, then `descriptors`/context mutex/`queue_lock`.
    pub commit_order_lock: Mutex<()>,
    pub submission_worker: Arc<crate::backend::submission_worker::SubmissionWorker>,
    pub residency: super::residency::DeviceResidency,
}

impl LogicalDevice {
    /// `[[buffer(0)]]` copy: the Private snapshot, never CPU staging.
    pub(crate) fn gpu_argument_buffer(&self) -> &mtl::Buffer {
        &self.argument_device
    }

    /// `completed_by_context: None` must not free slots against a partial view.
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

#[derive(Default)]
pub struct MetalTextureSlots {
    /// Covers all mip levels.
    pub sampled: Option<u32>,
    pub storage: Vec<u32>,
}

impl TextureState {
    /// Extent of `mip_level`.
    ///
    /// # Errors
    /// `mip_level >= mip_levels`.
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

#[derive(Default)]
struct HandleShard {
    /// Kind selects the free list on release.
    buffers: HashMap<BufferHandle, (u32, BufferKind)>,
    textures: HashMap<TextureHandle, MetalTextureSlots>,
    samplers: HashMap<SamplerHandle, u32>,
    accels: HashMap<AccelerationStructureHandle, u32>,
}

/// Test path only; production uses [`DescriptorRegistry::slot_last_seen`].
#[derive(Default)]
struct PendingFree {
    storage_buffer: Vec<(u32, TimelineValue)>,
    uniform_buffer: Vec<(u32, TimelineValue)>,
    texture: Vec<(u32, TimelineValue)>,
    storage_image: Vec<(u32, TimelineValue)>,
}

const REGISTRY_SHARD_BITS: u32 = 4;
const REGISTRY_SHARD_COUNT: usize = 1 << REGISTRY_SHARD_BITS;
/// 2^64 / golden ratio, spreading handles across shards.
const SHARD_HASH_MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;

/// Bindless registry; layout matches `NgpuBindlessResources` in
/// `bindless_resources.slang`: six categories of [`MAX_RESOURCES_PER_CATEGORY`]
/// slots (storage, uniform, sampled, storage-image, sampler, accel), LOCAL
/// indices recycled via free lists, global offset = category base + local.
/// Sharded by handle hash; shard/`pending` locks are leaves, never nested.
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

    /// Top hash bits index the shard; fallback to shard 0 is unreachable.
    fn shard(&self, handle: u64) -> std::sync::MutexGuard<'_, HandleShard> {
        let hash = handle.wrapping_mul(SHARD_HASH_MULTIPLIER) >> (u64::BITS - REGISTRY_SHARD_BITS);
        let [first, ..] = &self.shards;
        self.shards
            .get(usize::try_from(hash).unwrap_or(0))
            .unwrap_or(first)
            .lock_unpoisoned()
    }

    /// Diagnostic only; visits shards one at a time.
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

    /// Reserve low storage slots (frame-table selector + device table).
    pub fn ensure_storage_start(&self, min: u32) {
        self.storage_buffer.ensure_minimum_next(min);
    }

    /// LOCAL storage index, reusing freed slots.
    ///
    /// # Panics
    /// On exhaustion: overflow would bleed into the next category and corrupt
    /// shader reads, so fail fast instead.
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

    /// LOCAL uniform index; global offset via `uniform_global_index`.
    ///
    /// # Panics
    /// On exhaustion, as in [`Self::register_storage_buffer`].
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

    pub const fn uniform_global_index(local_index: u32) -> u32 {
        local_index + MAX_RESOURCES_PER_CATEGORY
    }

    /// LOCAL sampled index; global offset via `texture_global_index`.
    pub fn register_texture(&self, handle: TextureHandle) -> u32 {
        let local_index = self.texture.alloc();
        self.shard(handle)
            .textures
            .entry(handle)
            .or_default()
            .sampled = Some(local_index);
        local_index
    }

    /// `Some(barrier)` parks the slot until `drain_pending_slots_up_to` promotes it;
    /// `None` only when the GPU is idle.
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

    pub const fn texture_global_index(local_index: u32) -> u32 {
        local_index + 2 * MAX_RESOURCES_PER_CATEGORY
    }

    /// LOCAL storage-image index; call once per mip level, in order.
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

    /// Reserve a slot owned by a long-lived entity (e.g. surface drawable); owner
    /// releases via [`DescriptorRegistry::release_storage_image_slot`].
    pub fn reserve_storage_image_slot(&self) -> u32 {
        self.storage_image.alloc()
    }

    /// Bind handle to a reserved slot; bumps no counters.
    pub fn bind_storage_image_slot(&self, handle: TextureHandle, local_index: u32) {
        self.shard(handle)
            .textures
            .entry(handle)
            .or_default()
            .storage = vec![local_index];
    }

    pub const fn storage_image_global_index(local_index: u32) -> u32 {
        local_index + 3 * MAX_RESOURCES_PER_CATEGORY
    }

    pub fn register_sampler(&self, handle: SamplerHandle) -> u32 {
        let local_index = self.sampler.alloc();
        self.shard(handle).samplers.insert(handle, local_index);
        local_index
    }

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

    /// Return the slot for reuse; `Some(barrier)` parks it pending GPU retirement,
    /// `None` only when idle.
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

    pub fn buffer_slot_keys(&self, handle: BufferHandle) -> Vec<MetalSlotKey> {
        self.shard(handle)
            .buffers
            .get(&handle)
            .map_or_default(|&(local_index, access)| {
                vec![MetalSlotKey::from_buffer(access, local_index)]
            })
    }

    pub fn extract_buffer_slots(&self, handle: BufferHandle) -> Vec<MetalSlotKey> {
        self.shard(handle)
            .buffers
            .remove(&handle)
            .map_or_default(|(local_index, access)| {
                vec![MetalSlotKey::from_buffer(access, local_index)]
            })
    }

    pub fn free_slot(&self, key: MetalSlotKey) {
        match key {
            MetalSlotKey::StorageBuffer(i) => self.storage_buffer.free(i),
            MetalSlotKey::UniformBuffer(i) => self.uniform_buffer.free(i),
            MetalSlotKey::Texture(i) => self.texture.free(i),
            MetalSlotKey::StorageImage(i) => self.storage_image.free(i),
            MetalSlotKey::Accel(i) => self.accel.free(i),
        }
    }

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

    #[cfg(test)]
    pub fn drain_pending_slots_up_to_unpinned(&self, signaled: TimelineValue) {
        self.drain_pending_slots_up_to(signaled, |_| true);
    }

    /// Only after GPU idle is confirmed; per-frame path drains by signal instead.
    #[cfg(test)]
    pub fn drain_pending_slots(&self) {
        self.drain_pending_slots_up_to_unpinned(TimelineValue::MAX);
    }

    /// Allocatable slots; pending-free counts as occupied.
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

    #[cfg(test)]
    pub fn pending_buffer_slot_count(&self) -> usize {
        let pending = self.pending.lock_unpoisoned();
        pending.storage_buffer.len() + pending.uniform_buffer.len()
    }

    #[cfg(test)]
    pub fn free_storage_buffer_count(&self) -> usize {
        self.storage_buffer.free_count()
    }

    #[cfg(test)]
    pub fn free_uniform_buffer_count(&self) -> usize {
        self.uniform_buffer.free_count()
    }
}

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

/// Slot recycling: submits stamp `slot_last_seen`, destroy queues reclamation,
/// slots free only after every referencing context retires. Never recycle
/// from `timeline_scheduled_max` or `TimelineValue::MAX`.
pub struct DescriptorRegistry {
    /// Registration never needs this lock.
    pub resource_registry: Arc<ResourceRegistry>,
    /// Slot to per-context last referencing seq.
    pub slot_last_seen: HashMap<MetalSlotKey, HashMap<super::ContextHandle, u64>>,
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

    pub(crate) fn queue_slot_reclamation(&mut self, slot: MetalSlotKey) {
        let requirements: Vec<_> = self
            .slot_last_seen
            .remove(&slot)
            .map_or_default(|m| m.into_iter().collect());
        self.pending_slot_reclamations
            .push(PendingSlotReclamation { slot, requirements });
    }

    pub(crate) fn reclaim_buffer_slots(&mut self, handle: BufferHandle) {
        let slots = self.resource_registry.extract_buffer_slots(handle);
        for slot in slots {
            self.queue_slot_reclamation(slot);
        }
    }

    pub(crate) fn reclaim_texture_slot(&mut self, key: MetalSlotKey) {
        self.queue_slot_reclamation(key);
    }

    /// Missing context entry means destroyed, treated as retired.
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

    /// `base` merged with live `slot_last_seen` entries for this buffer's slots.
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

    /// GPU known idle.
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

#[derive(Clone)]
pub struct BufferState {
    pub device_handle: DeviceHandle,
    pub buffer: mtl::Buffer,
    /// API-visible size, not allocation size.
    pub size: u64,
    /// `true` if standalone `newBuffer` (jumbo), not heap.
    #[cfg(test)]
    pub is_device_allocated: bool,
    /// Resolved at allocation; `host_mapped()` checks `contents()`.
    pub placement: crate::backend::metal_storage::MetalBufferPlacement,
    pub arg_buffer_index: u32,
    pub flags: crate::types::BufferFlags,
    /// For stride validation.
    pub element_stride: Option<u32>,
    /// For re-encoding on resize.
    pub access: BufferKind,
    /// Shared, CPU-readable, no shader binding.
    pub is_withdraw_staging: bool,
    pub texture_copy_footprint: Option<crate::backend::TextureCopyFootprint>,
}

pub struct ShaderState {
    pub device_handle: DeviceHandle,
    pub slang_source: String,
    pub search_paths: Vec<String>,
    pub defines: Vec<(String, String)>,
    pub optimization_level: crate::types::OptimizationLevel,
    pub vertex_library: Option<Library>,
    pub fragment_library: Option<Library>,
    pub compute_library: Option<Library>,
    /// Ray-tracing / mesh / amplification libraries.
    pub extra_libraries: HashMap<crate::slang::SlangStage, Library>,
    /// `ParameterBlock` layouts.
    pub reflection: Option<crate::slang::ShaderReflection>,
    /// Cleared after first successful compile.
    pub layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    pub stage_slot_remaps: HashMap<crate::slang::SlangStage, HashMap<String, u32>>,
    pub remapped_libraries: HashMap<(u32, u64), Library>,
}

pub struct PipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline: RenderPipelineState,
    pub depth_stencil: Option<mtl::DepthStencilState>,
    pub primitive_type: MTLPrimitiveType,
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
    /// Created from [`MTLMeshRenderPipelineDescriptor`].
    pub is_mesh: bool,
    /// `threadsPerObjectThreadgroup`; `0,0,0` without object shader.
    pub object_threadgroup: mtl::MTLSize,
    /// `threadsPerMeshThreadgroup` from `[numthreads]`.
    pub mesh_threadgroup: mtl::MTLSize,
}

pub struct ComputePipelineState {
    pub device_handle: DeviceHandle,
    pub pipeline: mtl::ComputePipelineState,
    /// From `[numthreads(x, y, z)]`.
    pub workgroup_size: [u32; 3],
    pub push_constant_categories: Vec<Option<crate::types::ResourceCategory>>,
    pub binding_element_strides: Vec<Option<u32>>,
    pub shader_debug_name: String,
}

pub struct RenderTargetState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    /// Sampled textures in attachment order; owned, destroyed with target.
    pub colors: Vec<TextureHandle>,
    /// Resolved into `colors`; empty without MSAA.
    pub msaa: Vec<mtl::Texture>,
    pub depth_texture: Option<mtl::Texture>,
}

pub struct TextureState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub texture: mtl::Texture,
    pub mip_levels: u32,
    /// Indexed by mip; empty for sampled-only.
    pub storage_arg_indices: Vec<u32>,
    /// Views when mipped; single-level encodes the texture itself.
    pub storage_views: Vec<mtl::Texture>,
    /// Covers all mip levels.
    pub sampled_arg_buffer_index: Option<u32>,
    /// Read/write residency.
    pub is_storage_image: bool,
    /// Slot owned externally (e.g. surface); not released on drop.
    pub slot_owned_externally: bool,
    /// Heap-resident: covered by `use_heap`, no per-resource declaration.
    #[cfg_attr(not(test), expect(dead_code))]
    pub is_heap_allocated: bool,
}

pub struct SamplerState_ {
    pub device_handle: DeviceHandle,
    /// Held only to keep the sampler alive for its encoded resource ID.
    pub sampler: SamplerState,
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

pub const MAX_FRAMES_IN_FLIGHT: usize = 3;

pub struct SurfaceState {
    pub device_handle: DeviceHandle,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub depth_format: Option<DepthFormat>,
    pub depth_texture: Option<mtl::Texture>,
    /// `0..MAX_FRAMES_IN_FLIGHT`.
    pub current_frame: usize,
    /// Raw pointer for objc interop.
    pub layer: *mut std::ffi::c_void,
    /// iOS sublayer case: must follow view bounds.
    #[cfg(target_os = "ios")]
    pub ios_hosted_as_sublayer: bool,
    /// Set on acquire, cleared on present.
    pub drawable_slots: [Option<*mut std::ffi::c_void>; MAX_FRAMES_IN_FLIGHT],
    pub drawable_texture_handles: [Option<TextureHandle>; MAX_FRAMES_IN_FLIGHT],
    /// For `frame_texture()`.
    pub current_texture_handle: Option<TextureHandle>,
    /// Rotating slots: CPU never re-encodes a slot the GPU still reads.
    /// Released on surface destroy.
    pub bindless_storage_slots: [u32; MAX_FRAMES_IN_FLIGHT],
    /// Last present per slot; `acquire` waits for it (CPU can run 3+ frames ahead).
    pub bindless_slot_last_use: [TimelineValue; MAX_FRAMES_IN_FLIGHT],
    pub present_mode: crate::types::PresentMode,
    pub frame_pending_gpu_commands: Vec<crate::backend::GpuCommand>,
    pub pending_acquire_count: u32,
    pub last_acquired_image_index: Option<u32>,
}

unsafe impl Send for SurfaceState {}
unsafe impl Sync for SurfaceState {}

/// The `MTLDevice` is both adapter and device.
pub struct MetalAdapterInfo {
    pub device: mtl::Device,
    pub adapter_id: u32,
}

/// Cloned out before the backend lock drops, for independent submit paths.
pub type SharedLogicalDevice = Arc<LogicalDevice>;

/// Lock only the submitting context, not all of `MetalState`.
pub type SharedMetalSubmissionContext = Arc<Mutex<MetalSubmissionContext>>;

pub(super) struct DeviceState {
    pub logical: HashMap<DeviceHandle, SharedLogicalDevice>,
    pub next_handle: DeviceHandle,
}

pub(super) struct ContextState {
    pub map: HashMap<super::ContextHandle, SharedMetalSubmissionContext>,
    pub next_id: super::ContextHandle,
}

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

/// Shared by backend and submit sessions: sessions record under the read guard
/// in parallel, mutation takes the write guard. Per-device/context interior
/// locks and the recording-thread-owned command buffer make this sound; see
/// [`crate::sync::SharedState`].
pub(super) type MetalShared = crate::sync::SharedState<MetalState>;

pub(super) struct MetalState {
    pub adapters: Vec<MetalAdapterInfo>,
    /// Set on GPU wait timeout (wedged shader); later waits fail fast instead of
    /// burning the full timeout per frame.
    pub device_lost: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub devices: DeviceState,
    pub contexts: ContextState,
    pub resources: ResourceTables,
    /// `None` after compiler release; re-created on demand.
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

    /// Regression: leaked slots bled into other categories after ~540 frames.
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

    /// Freed Broadcast slot must return to the uniform list, not storage.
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

    /// LIFO reuse: deterministic, keeps hot slots warm.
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

    /// Deferred slots must not be reused before drain promotes them.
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

    /// Drain routes pending slots to the correct category.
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

    /// Texture slots defer like buffers, else in-flight reads alias.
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
