use super::deletion::{DeletionQueue, DeviceDeletionQueue};
use super::registry::{DescriptorRegistry, ResourceRegistry};
use super::state::{PendingBufferGpuRelease, SharedContextFrameTable};
use crate::backend::vulkan::sys;
use crate::checked::sat_u32;
use crate::sync::MutexExt;
use std::collections::BTreeMap;
use std::sync::atomic::AtomicU64;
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
}

pub const MAX_CONTEXT_COMPUTE_QUEUES: u32 = 8;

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
        /// Robustness info is chained only when set.
        const PIPELINE_ROBUSTNESS = 1 << 1;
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
    pub compute_queue_topology: ComputeQueueTopology,
    pub free_compute_queue_indices: std::sync::Mutex<std::collections::VecDeque<usize>>,
    /// Also serialises allocate/free against the shared command pool.
    pub free_device_cmd_buffers: std::sync::Mutex<Vec<sys::CommandBuffer>>,
    pub sparse_binding_queue: sys::Queue,
    /// Externally synchronised via the free-list mutex.
    pub command_pool: sys::CommandPool,

    pub enabled_extensions: EnabledDeviceExtensions,

    pub map_memory2: sys::ext::MapMemory2,
    pub rt_mesh: super::super::device::RtMeshFeatures,
    /// dma-buf import extensions enabled (import is unix-only).
    #[cfg(unix)]
    pub external_texture: bool,
    pub accel_khr: Option<sys::ext::AccelerationStructure>,
    pub rtp_khr: Option<sys::ext::RayTracingPipeline>,
    pub mesh_ext: Option<sys::ext::MeshShader>,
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
    /// Run after the descriptor registry lock is dropped.
    pub pending_buffer_gpu_releases: Mutex<Vec<PendingBufferGpuRelease>>,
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
}

impl LogicalDevice {
    /// Cross-family resources are `CONCURRENT`, so timeline waits alone order
    /// access; `None` when one family suffices (`EXCLUSIVE`).
    pub(crate) const fn concurrent_queue_families(&self) -> Option<[u32; 2]> {
        if self.compute_queue_family == self.queue_family {
            None
        } else {
            Some([self.queue_family, self.compute_queue_family])
        }
    }

    pub(crate) fn register_active_compute_queue_lock(&self, lock: Arc<Mutex<()>>) {
        self.active_context_queue_locks.lock_unpoisoned().push(lock);
    }

    pub(crate) fn unregister_active_compute_queue_lock(&self, lock: &Arc<Mutex<()>>) {
        let mut locks = self.active_context_queue_locks.lock_unpoisoned();
        if let Some(i) = locks.iter().position(|l| Arc::ptr_eq(l, lock)) {
            locks.swap_remove(i);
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
        unsafe { self.map_memory2.map_memory2(&info) }
    }

    /// Returns a result, unlike legacy `vkUnmapMemory`.
    pub unsafe fn unmap_memory2(&self, memory: sys::DeviceMemory) -> sys::Result<()> {
        let info = sys::vk_struct!(sys::VkMemoryUnmapInfo {
            memory: memory.raw()
        });
        unsafe { self.map_memory2.unmap_memory2(&info) }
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

    pub(crate) fn synchronized_device_wait_idle(&self) -> sys::Result<()> {
        let _ = self.submission_worker.flush();
        let _ = self.submission_worker.check_error();
        self.device_wait_idle_locked()
    }

    pub(crate) fn synchronized_queue_wait_idle(&self) -> sys::Result<()> {
        let _ = self.submission_worker.flush();
        let _ = self.submission_worker.check_error();
        let _guard = self.queue_lock.lock_unpoisoned();
        unsafe { self.device.queue_wait_idle(self.queue) }
    }

    pub(crate) fn synchronized_queue_submit(
        &self,
        submit_infos: &[sys::VkSubmitInfo],
        fence: sys::Fence,
    ) -> sys::Result<()> {
        let _ = self.submission_worker.flush();
        let _ = self.submission_worker.check_error();
        let _guard = self.queue_lock.lock_unpoisoned();
        unsafe { self.device.queue_submit(self.queue, submit_infos, fence) }
    }

    pub(crate) fn synchronized_queue_submit2(
        &self,
        submit_infos: &[sys::VkSubmitInfo2],
        fence: sys::Fence,
    ) -> sys::Result<()> {
        let _ = self.submission_worker.flush();
        let _ = self.submission_worker.check_error();
        let _guard = self.queue_lock.lock_unpoisoned();
        unsafe { self.device.queue_submit2(self.queue, submit_infos, fence) }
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
            let cbs = unsafe { self.device.allocate_command_buffers(&alloc_info) }
                .map_err(|e| anyhow::anyhow!("Failed to allocate device command buffers: {e:?}"))?;
            out.extend(cbs);
        }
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
