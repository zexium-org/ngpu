use super::{
    Arc, AtomicU64, BufferKind, CommandQueue, DeletionQueue, DescriptorRegistry, HashMap,
    HeapAllocator, Mutex, MutexExt, ResourceRegistry, SharedEvent, SyncArgumentEncoder,
    TextureHeapAllocator, TextureState, TimelineWaiter, VecDeque, mtl,
};

pub struct MetalSubmissionContext {
    pub device: super::super::DeviceHandle,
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
    pub pending_swapchain_returns: Arc<Mutex<Vec<(super::super::SurfaceHandle, u32)>>>,
    /// `WriteBuffer` fast-path gate.
    pub last_committed_timeline: Option<crate::timeline::TimelineValue>,
    pub staging_belt: super::super::staging::StagingBelt,
    pub texture_staging_pool: super::super::staging::TextureStagingPool,
    /// Drained on this context's timeline, not the device horizon; deletions under
    /// an installed reclamation context route here. See issue #190.
    pub deletion_queue: DeletionQueue,
    pub residency: super::super::residency::ContextResidencySlot,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum MetalSlotKey {
    StorageBuffer(u32),
    UniformBuffer(u32),
    Texture(u32),
    StorageImage(u32),
    Sampler(u32),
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
    /// Effective per-category bindless capacity for this device.
    pub bindless_capacity: u32,
    /// Argument-buffer bytes: six categories of `bindless_capacity`
    /// 8-byte slots.
    pub argument_buffer_size: u64,
    /// Device retained-memory budget each staging/heap pool trims
    /// against (per pool; see `shared::RetainedBudget`).
    pub retained_budget: u64,
    /// CPU staging for slot encodes; never bound to the GPU directly.
    pub argument_buffer: mtl::Buffer,
    /// Private GPU-read snapshot; the dirty range of
    /// `argument_buffer` is blit-copied into it per command buffer.
    pub argument_device: mtl::Buffer,
    /// Byte range `[start, end)` of `argument_buffer` encoded since
    /// the last staged copy; starts full so the first copy publishes
    /// the whole buffer. Encoders widen it via
    /// [`Self::mark_argument_dirty`]; the prologue takes it.
    pub argument_dirty: Mutex<Option<(u64, u64)>>,
    pub argument_encoder: SyncArgumentEncoder,
    pub texture_encoder: SyncArgumentEncoder,
    pub storage_image_encoder: SyncArgumentEncoder,
    /// Samplers; `encoded_length()` is the authoritative slot stride, never 8.
    pub sampler_encoder: SyncArgumentEncoder,
    pub accel_encoder: Option<SyncArgumentEncoder>,
    pub frame_table: Mutex<super::super::frame_table::MetalFrameTable>,
    pub descriptors: Arc<Mutex<DescriptorRegistry>>,
    /// Live contexts' timeline waiters, for completed snapshots without
    /// the backend state (slot-exhaustion reclaim hook). Waiter values
    /// lag `context_gpu_progress` (no command-buffer scan), so drains
    /// through this snapshot are conservative, never early.
    pub context_waiters: Mutex<HashMap<super::super::ContextHandle, TimelineWaiter>>,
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
    pub residency: super::super::residency::DeviceResidency,
    /// Per-device, never backend-wide: one device's command-buffer error
    /// must not refuse work on another. Set only by an actual GPU error
    /// (command buffer `Error` status), never by a wait timeout.
    pub device_lost: Arc<std::sync::atomic::AtomicBool>,
    /// First command-buffer error, consumed by exactly one caller via
    /// [`Self::take_cb_error`]; `device_lost` stays set after consumption.
    pub cb_error: Mutex<Option<String>>,
}

impl LogicalDevice {
    pub(crate) fn is_device_lost(&self) -> bool {
        self.device_lost.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Record a command-buffer GPU error: mark this device lost and keep
    /// the first message for one caller to surface. Completion handlers
    /// call this before signaling their timeline waiter, so a woken waiter
    /// can observe the failure instead of seeing plain success.
    pub(crate) fn latch_cb_error(&self, message: String) {
        self.device_lost
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let mut slot = self.cb_error.lock_unpoisoned();
        if slot.is_none() {
            *slot = Some(message);
        }
    }

    /// Consume the latched command-buffer error, if any.
    pub(crate) fn take_cb_error(&self) -> Option<anyhow::Error> {
        self.cb_error
            .lock_unpoisoned()
            .take()
            .map(|message| anyhow::anyhow!(message))
    }

    /// Reject new GPU work on a lost device, surfacing the latched
    /// command-buffer error to the first caller that asks.
    pub(crate) fn ensure_alive(&self) -> anyhow::Result<()> {
        if let Some(error) = self.take_cb_error() {
            return Err(error);
        }
        anyhow::ensure!(
            !self.is_device_lost(),
            "Metal device is lost (earlier command buffer error); refusing new GPU work"
        );
        Ok(())
    }

    /// `[[buffer(0)]]` copy: the Private snapshot, never CPU staging.
    pub(crate) fn gpu_argument_buffer(&self) -> &mtl::Buffer {
        &self.argument_device
    }

    /// Widen the argument-buffer dirty range after encoding a slot at
    /// `[offset, offset + length)`.
    pub(crate) fn mark_argument_dirty(&self, offset: u64, length: u64) {
        let mut dirty = self.argument_dirty.lock_unpoisoned();
        let end = offset.saturating_add(length);
        *dirty = Some(match *dirty {
            Some((start, held_end)) => (start.min(offset), held_end.max(end)),
            None => (offset, end),
        });
    }

    /// Take the dirty range for one staged copy. Encodes after this
    /// call widen a fresh range for the next copy; if they land
    /// before this copy's blit executes they may also be copied now,
    /// which the next copy then repeats harmlessly.
    pub(crate) fn take_argument_dirty(&self) -> Option<(u64, u64)> {
        self.argument_dirty.lock_unpoisoned().take()
    }

    /// Slot-exhaustion reclaim: snapshot every live context's waiter
    /// before locking descriptors, then free retired slots. Device
    /// deletion queue processing stays on submit/present/acquire.
    pub(crate) fn drain_slot_reclamations(&self) {
        let completed: HashMap<super::super::ContextHandle, u64> = self
            .context_waiters
            .lock_unpoisoned()
            .iter()
            .map(|(&ctx, waiter)| (ctx, waiter.completed_value()))
            .collect();
        self.descriptors
            .lock_unpoisoned()
            .drain_ready_slot_reclamations(&completed);
    }

    /// Exhaustion blockers: unfulfilled slot-reclamation
    /// requirements. The device deletion queue is not included: it
    /// holds only the MTL objects, while destroy queues slot
    /// reclamation immediately, so it never gates slot reuse.
    /// `completed` snapshots every live context's waiter.
    pub(crate) fn slot_exhaustion_blockers(
        &self,
        completed: &HashMap<super::super::ContextHandle, u64>,
    ) -> Vec<(super::super::ContextHandle, u64)> {
        self.descriptors
            .lock_unpoisoned()
            .pending_slot_requirements(completed)
    }

    /// `completed_by_context: None` must not free slots against a partial view.
    pub(crate) fn process_deletion_queue_up_to(
        &self,
        completed: u64,
        completed_by_context: Option<&HashMap<super::super::ContextHandle, u64>>,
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
