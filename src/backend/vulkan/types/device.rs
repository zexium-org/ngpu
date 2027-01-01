use super::deletion::{DeletionQueue, DeviceDeletionQueue};
use super::registry::{DescriptorRegistry, ResourceRegistry, snapshot_context_completed_values};
use super::state::{
    ExternalImageOwner, PendingBufferGpuRelease, SharedContextFrameTable, SharedContextMap,
};
use crate::backend::vulkan::sys;
use crate::checked::sat_u32;
use crate::sync::MutexExt;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub struct PhysicalDeviceInfo {
    pub handle: sys::PhysicalDevice,
    pub properties: sys::VkPhysicalDeviceProperties,
    pub adapter_id: u32,
    /// Fixed at enumeration.
    pub supports_sparse_buffer: bool,
    pub vk_timestamp_compute_and_graphics: bool,
    pub vk_timestamp_period_ns: f32,
    pub rt_mesh: super::super::device::RtMeshFeatures,
    /// All four dma-buf import extensions available.
    pub external_texture: bool,
    pub subgroup_width: Option<u32>,
    pub sample_support: crate::types::SampleSupport,
    /// Queried once at enumeration; copied into the logical device.
    pub limits: super::limits::DeviceLimits,
}

pub struct SubmissionContext {
    pub device: super::super::DeviceHandle,
    /// Synthetic owner context; no compute queue.
    pub is_device_owner: bool,
    /// Compute queue, or the graphics queue for the device owner.
    pub queue: sys::Queue,
    #[expect(dead_code)]
    pub queue_family: u32,
    /// `None` for the device owner.
    pub queue_index: Option<usize>,
    /// Serialises submits on this context's queue.
    pub queue_lock: std::sync::Arc<std::sync::Mutex<()>>,
    pub timeline_semaphore: sys::Semaphore,
    pub last_submitted_seq: u64,
    /// `VkQueue` and timeline value of the latest submission. Submissions of
    /// one context alternate between its compute queue and the device graphics
    /// queue, which are unordered without a semaphore wait.
    pub last_queue_submit: Option<(sys::Queue, u64)>,
    pub signal_queue: std::sync::Arc<crate::signal::SignalQueue>,
    pub fence_shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub fence_thread: Option<std::thread::JoinHandle<()>>,
    pub command_pool: sys::CommandPool,
    pub free_cmd_buffers: Vec<sys::CommandBuffer>,
    pub timeline_cmd_buffers: std::collections::HashMap<u64, Vec<sys::CommandBuffer>>,
    /// Runtime-queue render buffers, keyed by timeline value.
    pub graphics_timeline_cmd_buffers: std::collections::HashMap<u64, Vec<sys::CommandBuffer>>,
    /// Pooled chunks are never reused before their GPU copy finishes.
    pub staging_belt: super::super::staging::StagingBelt,
    pub texture_staging_pool: super::super::staging::TextureStagingPool,
    /// Only this context's timeline bounds these lifetimes; drained by it, never
    /// via `device_retired`, so other contexts cannot block reclaim.
    pub deletion_queue: DeletionQueue,
    /// Frame-table resources (bindless slots 0/1).
    pub frame_table: SharedContextFrameTable,
    pub pending_gpu_profiles: Vec<(u64, super::super::pending_submit::VulkanGpuProfileWork)>,
}

/// Which semaphore must reach a global value before it counts as retired;
/// per-context queues share no single completion horizon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimelineWaitTarget {
    Context(super::super::ContextHandle),
    DeviceOwner,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeQueueTopology {
    /// Contexts own queues distinct from the graphics queue.
    Dedicated,
    /// One graphics-family queue: contexts share it and its lock.
    SharedWithGraphics,
}

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct EnabledDeviceExtensions: u8 {
        /// Presentation is refused without it.
        const SWAPCHAIN = 1 << 0;
    }
}

pub struct LogicalDevice {
    pub device: sys::Device,
    pub physical_device: sys::PhysicalDevice,
    pub adapter_id: u32,
    pub queue: sys::Queue,
    pub queue_family: u32,
    /// May equal the graphics family.
    pub compute_queue_family: u32,
    /// When shared with graphics, every entry is the graphics queue handle.
    pub compute_queues: Vec<sys::Queue>,
    pub free_compute_queue_indices: std::sync::Mutex<std::collections::VecDeque<usize>>,
    /// One submit lock per compute queue, parallel to `compute_queues`
    /// (the graphics `queue_lock` itself when shared with graphics).
    /// Contexts beyond the queue count share a queue and its lock, so
    /// context creation is never capped by the queue count.
    pub compute_queue_locks: Vec<Arc<Mutex<()>>>,
    /// Round-robin cursor for contexts sharing a compute queue.
    pub next_shared_compute_queue: std::sync::atomic::AtomicUsize,
    /// Measured sparse-buffer block size (`VkMemoryRequirements`
    /// alignment of a sparse-residency buffer); `None` without sparse.
    pub sparse_buffer_block_size: Option<u64>,
    /// Also serialises allocate/free against the shared command pool.
    pub free_device_cmd_buffers: std::sync::Mutex<Vec<sys::CommandBuffer>>,
    pub sparse_binding_queue: sys::Queue,
    /// Externally synchronised via the free-list mutex.
    pub command_pool: sys::CommandPool,

    pub enabled_extensions: EnabledDeviceExtensions,

    pub rt_mesh: super::super::device::RtMeshFeatures,
    /// dma-buf import extensions enabled (import is unix-only).
    #[cfg(unix)]
    pub external_texture: bool,
    pub accel_khr: Option<sys::ext::AccelerationStructure>,
    pub rtp_khr: Option<sys::ext::RayTracingPipeline>,
    pub mesh_ext: Option<sys::ext::MeshShader>,
    /// Enumeration-time device limits (including the anisotropy ceiling
    /// and `independentBlend`); creation entry points check against these.
    pub limits: super::limits::DeviceLimits,
    pub rt_shader_group_handle_size: u32,
    pub rt_shader_group_handle_alignment: u32,
    pub rt_shader_group_base_alignment: u32,

    pub bindless_descriptor_pool: Option<sys::DescriptorPool>,
    pub bindless_descriptor_set_layout: Option<sys::DescriptorSetLayout>,
    pub bindless_descriptor_set: Option<sys::DescriptorSet>,
    /// Bytes one storage descriptor addresses; larger buffers bind by windows.
    pub storage_binding_range: std::sync::atomic::AtomicU64,
    pub bindless_pipeline_layout: Option<sys::PipelineLayout>,
    /// `Arc` so submit paths can clone it out from under the global lock.
    pub descriptors: Arc<Mutex<DescriptorRegistry>>,
    /// Registration uses this directly and never takes the descriptors lock.
    pub resource_registry: Arc<ResourceRegistry>,
    /// Destroys that may span contexts, keyed by requirement snapshots.
    pub deletion_queue: Mutex<DeviceDeletionQueue>,
    pub image_heaps: super::super::image_heap::ImageHeaps,
    /// Device retained-memory budget each staging/heap pool trims
    /// against (per pool; see `shared::RetainedBudget`).
    pub retained_budget: u64,
    /// Run after the descriptor registry lock is dropped.
    pub pending_buffer_gpu_releases: Mutex<Vec<PendingBufferGpuRelease>>,
    /// External owners whose last plane view retired; the ownership
    /// release submits and waits for every queue, so it runs after the
    /// descriptor registry lock is dropped, like buffer releases.
    pub pending_external_releases: Mutex<Vec<Arc<ExternalImageOwner>>>,
    /// Shared value space; contexts signal their own semaphores. `Arc` lets submit
    /// paths clone it out before dropping borrows.
    pub timeline_next: Arc<AtomicU64>,
    /// Never lowers `device_retired`; updated with `fetch_max`.
    pub retired_floor: AtomicU64,
    pub timeline_wait_targets: Mutex<BTreeMap<u64, TimelineWaitTarget>>,
    /// Cached contiguous retired value, at least the floor.
    pub timeline_retired: AtomicU64,

    /// Persisted under `~/.cache/ngpu/`.
    pub pipeline_cache: sys::PipelineCache,

    /// Graphics/present queue only; compute contexts have their own locks.
    pub queue_lock: Arc<Mutex<()>>,
    /// Idle calls acquire these with the graphics lock, avoiding submit races.
    pub active_context_queue_locks: Mutex<Vec<Arc<Mutex<()>>>>,

    pub vk_timestamp_compute_and_graphics: bool,
    pub vk_timestamp_period_ns: f32,

    /// Legacy `render_to_target` only (no submission context).
    pub legacy_frame_table: Mutex<Option<SharedContextFrameTable>>,
    /// Render thread enqueues; the worker runs submits.
    pub submission_worker: Arc<super::super::super::submission_worker::SubmissionWorker>,
    /// Set on `VK_ERROR_DEVICE_LOST` for this device only; polled lock-free.
    pub device_lost: AtomicBool,
    /// Serialises timeline-value allocation with worker enqueue (and with
    /// direct synchronous submits), so signal order on every queue matches
    /// allocation order. Held only across enqueue, never across GPU waits
    /// except the synchronous direct paths, which stall submits anyway.
    pub submit_order_lock: Mutex<()>,
    /// Timeline values whose retire submit also failed; sliced waits error
    /// on these instead of hanging. Empty in normal operation.
    pub burned_timeline_values: Mutex<HashSet<u64>>,
    /// Storage textures created in `UNDEFINED` layout whose initial
    /// transition to `GENERAL` has not been claimed by a submission
    /// prologue yet. Creation is pure CPU; the first submit on this
    /// device records the transition (see recorder `begin`). Entries
    /// stay listed until a later prologue observes a non-`UNDEFINED`
    /// layout, so a recording/submit failure that rolls the layout
    /// back to `UNDEFINED` re-claims on the next submit.
    pub pending_texture_inits: Mutex<Vec<super::super::TextureHandle>>,
}

impl LogicalDevice {
    /// Frees slots whose referencing submissions retired. Runs on submit
    /// and from the slot allocator's exhaustion hook, never speculatively
    /// before creation. The completed snapshot is taken before the
    /// descriptors lock, so no semaphore query happens under it.
    pub(crate) fn drain_slot_reclamations(
        &self,
        contexts: &SharedContextMap,
        device_handle: super::super::DeviceHandle,
    ) {
        let completed_values =
            snapshot_context_completed_values(&self.device, contexts, device_handle);
        self.descriptors
            .lock_unpoisoned()
            .drain_ready_slot_reclamations(&completed_values);
    }

    /// Exhaustion blockers: unfulfilled requirements of the slot
    /// queue plus the device deletion queue (its entries hold slots
    /// until they drain into the slot queue). Locks taken
    /// sequentially, never nested; `completed` is snapshotted by the
    /// caller before either lock.
    pub(crate) fn slot_exhaustion_blockers(
        &self,
        completed: &HashMap<super::super::ContextHandle, u64>,
    ) -> Vec<(super::super::ContextHandle, u64)> {
        let slots = self
            .descriptors
            .lock_unpoisoned()
            .pending_slot_requirements(completed);
        let deletions = self
            .deletion_queue
            .lock_unpoisoned()
            .pending_requirements(completed);
        crate::backend::shared::union_requirements([slots, deletions])
    }

    /// Cross-family resources are `CONCURRENT`, so timeline waits alone order
    /// access; `None` when one family suffices (`EXCLUSIVE`).
    pub(crate) const fn concurrent_queue_families(&self) -> Option<[u32; 2]> {
        if self.compute_queue_family == self.queue_family {
            None
        } else {
            Some([self.queue_family, self.compute_queue_family])
        }
    }

    pub unsafe fn map_memory2(
        &self,
        memory: sys::DeviceMemory,
        offset: sys::VkDeviceSize,
        size: sys::VkDeviceSize,
    ) -> sys::Result<*mut core::ffi::c_void> {
        let info = sys::vk_struct!(sys::VkMemoryMapInfo {
            memory: memory.raw(),
            offset: offset,
            size: size
        });
        unsafe { self.device.map_memory2(&info) }
    }

    pub unsafe fn unmap_memory2(&self, memory: sys::DeviceMemory) -> sys::Result<()> {
        let info = sys::vk_struct!(sys::VkMemoryUnmapInfo {
            memory: memory.raw()
        });
        unsafe { self.device.unmap_memory2(&info) }
    }

    /// Externally synchronized like queue submits, under all queue locks.
    pub(crate) fn device_wait_idle_locked(&self) -> sys::Result<()> {
        let _graphics_guard = self.queue_lock.lock_unpoisoned();
        let arcs = {
            let mut locks = self.active_context_queue_locks.lock_unpoisoned().clone();
            locks.sort_by_key(|l| Arc::as_ptr(l) as usize);
            locks
        };
        let _compute_guards: Vec<_> = arcs
            .iter()
            .filter(|arc| !Arc::ptr_eq(arc, &self.queue_lock))
            .map(|arc| arc.lock_unpoisoned())
            .collect();
        unsafe { self.device.device_wait_idle() }
    }

    /// Prefer over graphics-only idle when per-context work may reference resources.
    pub(crate) fn queues_wait_idle_locked(&self) -> sys::Result<()> {
        let _graphics_guard = self.queue_lock.lock_unpoisoned();
        let arcs = {
            let mut locks = self.active_context_queue_locks.lock_unpoisoned().clone();
            locks.sort_by_key(|l| Arc::as_ptr(l) as usize);
            locks
        };
        let _compute_guards: Vec<_> = arcs
            .iter()
            .filter(|arc| !Arc::ptr_eq(arc, &self.queue_lock))
            .map(|arc| arc.lock_unpoisoned())
            .collect();
        unsafe {
            self.device.queue_wait_idle(self.queue)?;
            for &q in &self.compute_queues {
                self.device.queue_wait_idle(q)?;
            }
        }
        Ok(())
    }

    pub(crate) fn is_device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Relaxed)
    }

    /// Latch device-lost from any Vulkan call result on this device.
    pub(crate) fn note_sys_result<T>(&self, result: &sys::Result<T>) {
        if matches!(result, Err(sys::Error::ERROR_DEVICE_LOST)) {
            self.device_lost.store(true, Ordering::Relaxed);
        }
    }

    fn sys_result<T>(&self, result: sys::Result<T>) -> anyhow::Result<T> {
        self.note_sys_result(&result);
        result.map_err(|e| anyhow::anyhow!("{e:?}"))
    }

    /// Whether `value` was burned: its retire submit also failed, so
    /// it will never signal and waits on it must error, not hang.
    pub(crate) fn is_burned_timeline_value(&self, value: u64) -> bool {
        value != 0
            && self
                .burned_timeline_values
                .lock_unpoisoned()
                .contains(&value)
    }

    /// Timeline wait in slices: a burned value or a lost device must surface
    /// as an error instead of an unbounded `u64::MAX` wait. Long kernels are
    /// not failed; slices only re-check the lost/burned latches. The
    /// slice is a re-check interval, never a total timeout.
    pub(crate) fn wait_timeline_sliced(
        &self,
        semaphore: sys::Semaphore,
        value: u64,
    ) -> anyhow::Result<()> {
        const SLICE_NS: u64 = 5_000_000_000;
        if value == 0 {
            return Ok(());
        }
        // Already-completed wins over the latches; otherwise a
        // burned/lost value errors immediately instead of after a
        // slice. A failed counter query falls through to the wait,
        // which reports the real error.
        if unsafe { self.device.get_semaphore_counter_value(semaphore) }
            .is_ok_and(|completed| completed >= value)
        {
            return Ok(());
        }
        if self.is_burned_timeline_value(value) {
            anyhow::bail!("submission for timeline value {value} failed before signalling");
        }
        if self.is_device_lost() {
            anyhow::bail!("device lost while waiting for timeline value {value}");
        }
        let wait = sys::vk_struct!(sys::VkSemaphoreWaitInfo {
            semaphoreCount: sys::slice_len(std::slice::from_ref(&semaphore)),
            pSemaphores: sys::slice_ptr(std::slice::from_ref(&semaphore)).cast(),
            pValues: sys::slice_ptr(std::slice::from_ref(&value))
        });
        loop {
            match unsafe { self.device.wait_semaphores(&wait, SLICE_NS) } {
                Ok(()) => return Ok(()),
                Err(sys::Error::TIMEOUT) => {
                    if self.is_device_lost() {
                        anyhow::bail!("device lost while waiting for timeline value {value}");
                    }
                    if self.is_burned_timeline_value(value) {
                        anyhow::bail!(
                            "submission for timeline value {value} failed before signalling"
                        );
                    }
                }
                Err(e) => {
                    self.note_sys_result(&Err::<(), _>(e));
                    anyhow::bail!("wait_semaphores: {e:?}");
                }
            }
        }
    }

    pub(crate) fn note_burned_timeline_value(&self, value: u64) {
        if value != 0 {
            self.burned_timeline_values.lock_unpoisoned().insert(value);
        }
    }

    /// Fence wait in slices; the slice is a lost-latch re-check
    /// interval, never a total timeout.
    pub(crate) fn wait_fences_sliced(&self, fences: &[sys::Fence]) -> anyhow::Result<()> {
        const SLICE_NS: u64 = 5_000_000_000;
        loop {
            match unsafe { self.device.wait_for_fences(fences, true, SLICE_NS) } {
                Ok(()) => return Ok(()),
                Err(sys::Error::TIMEOUT) => {
                    if self.is_device_lost() {
                        anyhow::bail!("device lost while waiting for fence");
                    }
                }
                Err(e) => {
                    self.note_sys_result(&Err::<(), _>(e));
                    anyhow::bail!("wait_for_fences: {e:?}");
                }
            }
        }
    }

    pub(crate) fn synchronized_device_wait_idle(&self) -> anyhow::Result<()> {
        let _order = self.submit_order_lock.lock_unpoisoned();
        // Idle must be attempted even when a prior submit latched an error,
        // so destroy paths can still release resources; the latched error is
        // surfaced afterwards instead of being swallowed.
        let flush_result = self.submission_worker.flush();
        let idle_result = self.sys_result(self.device_wait_idle_locked());
        idle_result?;
        flush_result
    }

    pub(crate) fn synchronized_queue_wait_idle(&self) -> anyhow::Result<()> {
        let _order = self.submit_order_lock.lock_unpoisoned();
        let flush_result = self.submission_worker.flush();
        // All queues, not just graphics: prior compute-queue work is
        // unordered with graphics work without a semaphore wait.
        let idle_result = self.sys_result(self.queues_wait_idle_locked());
        idle_result?;
        flush_result
    }

    /// Direct synchronous submit: flush the worker and drain every queue
    /// first so prior compute-queue work cannot race this graphics copy,
    /// then submit and wait before releasing the order lock so a parallel
    /// submit cannot overtake it on another queue. Latched worker errors
    /// surface instead of being swallowed.
    pub(crate) fn synchronized_queue_submit(
        &self,
        submit_infos: &[sys::VkSubmitInfo],
        fence: sys::Fence,
    ) -> anyhow::Result<()> {
        let _order = self.submit_order_lock.lock_unpoisoned();
        self.submission_worker.flush()?;
        self.sys_result(self.queues_wait_idle_locked())?;
        {
            let _guard = self.queue_lock.lock_unpoisoned();
            self.sys_result(unsafe { self.device.queue_submit(self.queue, submit_infos, fence) })?;
        }
        self.sys_result(self.queues_wait_idle_locked())
    }

    pub(crate) fn synchronized_queue_submit2(
        &self,
        submit_infos: &[sys::VkSubmitInfo2],
        fence: sys::Fence,
    ) -> anyhow::Result<()> {
        let _order = self.submit_order_lock.lock_unpoisoned();
        self.submission_worker.flush()?;
        self.sys_result(self.queues_wait_idle_locked())?;
        {
            let _guard = self.queue_lock.lock_unpoisoned();
            self.sys_result(unsafe { self.device.queue_submit2(self.queue, submit_infos, fence) })?;
        }
        self.sys_result(self.queues_wait_idle_locked())
    }

    /// Free-list and allocation share one mutex, so one-shot paths cannot race
    /// allocate/free on the shared pool (Vulkan external synchronisation).
    pub(crate) fn acquire_device_cmd_buffer(&self) -> anyhow::Result<sys::CommandBuffer> {
        let mut out = self.allocate_device_cmd_buffers(1)?;
        out.pop()
            .ok_or_else(|| anyhow::anyhow!("command buffer allocation returned no buffer"))
    }

    pub(crate) fn allocate_device_cmd_buffers(
        &self,
        count: u32,
    ) -> anyhow::Result<Vec<sys::CommandBuffer>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut free = self.free_device_cmd_buffers.lock_unpoisoned();
        let mut out = Vec::with_capacity(count as usize);
        while out.len() < count as usize {
            if let Some(cb) = free.pop() {
                out.push(cb);
            } else {
                break;
            }
        }
        let need = count as usize - out.len();
        if need > 0 {
            let alloc_info = sys::vk_struct!(sys::VkCommandBufferAllocateInfo {
                commandPool: self.command_pool.raw(),
                level: sys::VkCommandBufferLevel::COMMAND_BUFFER_LEVEL_PRIMARY,
                commandBufferCount: sat_u32(need)
            });
            let cbs = match unsafe { self.device.allocate_command_buffers(&alloc_info) } {
                Ok(cbs) => cbs,
                Err(error) => {
                    free.extend(out);
                    drop(free);
                    return Err(anyhow::anyhow!(
                        "Failed to allocate device command buffers: {error:?}"
                    ));
                }
            };
            out.extend(cbs);
        }
        drop(free);
        Ok(out)
    }

    /// Pool has `RESET_COMMAND_BUFFER`.
    pub(crate) fn recycle_device_cmd_buffer(&self, cb: sys::CommandBuffer) {
        self.free_device_cmd_buffers.lock_unpoisoned().push(cb);
    }

    pub(crate) fn recycle_device_cmd_buffers(&self, cbs: &[sys::CommandBuffer]) {
        self.free_device_cmd_buffers
            .lock_unpoisoned()
            .extend_from_slice(cbs);
    }

    /// Under the same lock as allocate/recycle.
    pub(crate) fn free_device_cmd_buffers_now(&self, cbs: &[sys::CommandBuffer]) {
        if cbs.is_empty() {
            return;
        }
        let _guard = self.free_device_cmd_buffers.lock_unpoisoned();
        unsafe {
            self.device.free_command_buffers(self.command_pool, cbs);
        }
    }
}
