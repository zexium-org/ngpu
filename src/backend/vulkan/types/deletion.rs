use super::super::super::{AccelerationStructureHandle, BufferHandle, TextureHandle};
use super::device::LogicalDevice;
use super::registry::{DescriptorRegistry, snapshot_context_completed_values};
use super::resource_state::{MsaaAttachment, TextureViews};
use super::state::{
    ExternalImageOwner, PendingBufferGpuRelease, SharedContextMap, SparseBufferTeardown,
};
use crate::backend::vulkan::sys;
use crate::sync::MutexExt;
use crate::timeline::TimelineValue;
use std::collections::HashMap;
use std::sync::Arc;

/// Kept alive until the timeline reaches the queued barrier.
#[expect(dead_code)]
pub enum PendingDeletion {
    /// Plane view; the owner's last reference destroys image and memory.
    ExternalTexture {
        texture_handle: TextureHandle,
        views: TextureViews,
        owner: std::sync::Arc<ExternalImageOwner>,
    },
    Buffer {
        buffer_handle: BufferHandle,
        buffer: sys::Buffer,
        memory: sys::DeviceMemory,
        staging_buffer: Option<sys::Buffer>,
        staging_memory: Option<sys::DeviceMemory>,
        /// Unbind and recycle sparse tiles before destroying.
        sparse_teardown: Option<SparseBufferTeardown>,
    },
    /// Parent owns the Vk resources; only the descriptor index deregisters.
    BufferView {
        buffer_handle: BufferHandle,
    },
    /// Logical handle stays registered; destroy GPU objects only.
    ReplacedBufferGpu {
        buffer: sys::Buffer,
        memory: sys::DeviceMemory,
        staging_buffer: Option<sys::Buffer>,
        staging_memory: Option<sys::DeviceMemory>,
    },
    /// Unbind pages, recycle pool memory, destroy.
    ReplacedSparseBufferGpu {
        buffer: sys::Buffer,
        allocation_size: u64,
        block_size: u64,
        binds: Vec<(u64, sys::DeviceMemory, sys::VkDeviceSize)>,
        staging_buffer: Option<sys::Buffer>,
        staging_memory: Option<sys::DeviceMemory>,
    },
    Texture {
        texture_handle: TextureHandle,
        image: sys::Image,
        views: TextureViews,
        memory: sys::DeviceMemory,
        heap_slot: Option<super::super::image_heap::Slot>,
        staging_buffer: Option<sys::Buffer>,
        staging_memory: Option<sys::DeviceMemory>,
    },
    Sampler {
        sampler: sys::Sampler,
    },
    /// MSAA/depth attachments and the legacy command buffer; color
    /// textures retire through their own `Texture` deletions. The
    /// command buffer recycles into the device pool, never freed here.
    RenderTarget {
        msaa: Vec<MsaaAttachment>,
        depth_image: Option<sys::Image>,
        depth_memory: Option<sys::DeviceMemory>,
        depth_view: Option<sys::ImageView>,
        command_buffer: sys::CommandBuffer,
    },
    Accel {
        accel_handle: AccelerationStructureHandle,
        as_handle: sys::AccelerationStructureHandle,
        buffer: sys::Buffer,
        memory: sys::DeviceMemory,
        scratch: sys::Buffer,
        scratch_memory: sys::DeviceMemory,
    },
}

pub struct DeletionQueue {
    inner: super::super::super::shared::DeferredQueue<TimelineValue, PendingDeletion>,
}

impl DeletionQueue {
    pub const fn new() -> Self {
        Self {
            inner: super::super::super::shared::DeferredQueue::new(),
        }
    }

    pub fn queue(&mut self, barrier: TimelineValue, resource: PendingDeletion) {
        self.inner.push(barrier, resource);
    }

    pub const fn pending_bytes(&self) -> u64 {
        self.inner.pending_bytes()
    }

    pub fn oldest_epoch(&self) -> Option<TimelineValue> {
        self.inner.oldest_epoch().copied()
    }

    pub fn drain_up_to(&mut self, completed: TimelineValue) -> Vec<PendingDeletion> {
        self.inner.drain_up_to(&completed)
    }

    pub fn flush_all_drain(&mut self) -> Vec<PendingDeletion> {
        self.inner.flush_all()
    }

    pub const fn len(&self) -> usize {
        self.inner.len()
    }
}

/// Destroys that may touch more than one context. Epoch-bucketed with a
/// remaining-context counter per entry: draining costs `O(retired)`,
/// never a scan over everything still pending.
pub struct DeviceDeletionQueue {
    inner:
        super::super::super::shared::RequirementQueue<super::super::ContextHandle, PendingDeletion>,
}

impl DeviceDeletionQueue {
    pub fn new() -> Self {
        Self {
            // Empty requirements retire immediately, as before.
            inner: super::super::super::shared::RequirementQueue::new(false),
        }
    }

    pub fn queue(
        &mut self,
        requirements: Vec<(super::super::ContextHandle, u64)>,
        resource: PendingDeletion,
    ) {
        self.inner.push(requirements, resource);
    }

    pub fn queue_sized(
        &mut self,
        requirements: Vec<(super::super::ContextHandle, u64)>,
        resource: PendingDeletion,
        estimated_bytes: u64,
    ) {
        self.inner
            .push_sized(requirements, resource, estimated_bytes);
    }

    pub(crate) const fn pending_bytes(&self) -> u64 {
        self.inner.pending_bytes()
    }

    pub(crate) fn drain_ready(
        &mut self,
        completed_values: &HashMap<super::super::ContextHandle, u64>,
    ) -> Vec<PendingDeletion> {
        self.inner
            .drain_ready(completed_values)
            .into_iter()
            .map(|(_, resource)| resource)
            .collect()
    }

    pub(crate) fn drain_everything(&mut self) -> Vec<PendingDeletion> {
        self.inner
            .drain_everything()
            .into_iter()
            .map(|(_, resource)| resource)
            .collect()
    }

    pub(crate) const fn pending_len(&self) -> usize {
        self.inner.len()
    }

    /// Unfulfilled deletion requirements; exhaustion scan only. Slots
    /// held by these entries reach the slot queue only when the entry
    /// drains, so exhaustion blockers must include them.
    pub(crate) fn pending_requirements(
        &self,
        completed_values: &HashMap<super::super::ContextHandle, u64>,
    ) -> Vec<(super::super::ContextHandle, u64)> {
        self.inner.pending_requirements(completed_values)
    }
}

/// `registry` is the already-locked registry; passing it separately avoids
/// re-locking it (double-lock hazard).
pub fn destroy_pending_deletion(
    ld: &LogicalDevice,
    registry: &mut DescriptorRegistry,
    resource: PendingDeletion,
) {
    match resource {
        PendingDeletion::Buffer {
            buffer_handle,
            buffer,
            memory,
            staging_buffer,
            staging_memory,
            sparse_teardown,
        } => {
            registry.reclaim_buffer_slots(buffer_handle, &[]);
            ld.pending_buffer_gpu_releases
                .lock_unpoisoned()
                .push(PendingBufferGpuRelease {
                    buffer,
                    memory,
                    staging_buffer,
                    staging_memory,
                    sparse_teardown,
                });
        }
        PendingDeletion::BufferView { buffer_handle } => {
            registry.reclaim_buffer_slots(buffer_handle, &[]);
        }
        PendingDeletion::Texture { texture_handle, .. }
        | PendingDeletion::ExternalTexture { texture_handle, .. } => {
            registry.reclaim_texture_slots(texture_handle, &[]);
            destroy_pending_deletion_gpu(ld, resource);
        }
        PendingDeletion::Accel { accel_handle, .. } => {
            registry.reclaim_accel_slots(accel_handle, &[]);
            destroy_pending_deletion_gpu(ld, resource);
        }
        other => destroy_pending_deletion_gpu(ld, other),
    }
}

/// # Safety
/// Handles were created on `device`, are unused by pending work, and are not
/// destroyed elsewhere.
unsafe fn destroy_staging(
    device: &sys::Device,
    staging_buffer: Option<sys::Buffer>,
    staging_memory: Option<sys::DeviceMemory>,
) {
    unsafe {
        if let Some(buf) = staging_buffer {
            device.destroy_buffer(buf);
        }
        if let Some(mem) = staging_memory {
            device.free_memory(mem);
        }
    }
}

/// View, then image, then memory; the command buffer recycles.
fn destroy_render_target_gpu(
    ld: &LogicalDevice,
    msaa: &[MsaaAttachment],
    depth_image: Option<sys::Image>,
    depth_memory: Option<sys::DeviceMemory>,
    depth_view: Option<sys::ImageView>,
    command_buffer: sys::CommandBuffer,
) {
    let device = &ld.device;
    unsafe {
        for attachment in msaa {
            device.destroy_image_view(attachment.view);
            device.destroy_image(attachment.image);
            device.free_memory(attachment.memory);
        }
        if let Some(view) = depth_view {
            device.destroy_image_view(view);
        }
        if let Some(image) = depth_image {
            device.destroy_image(image);
        }
        if let Some(memory) = depth_memory {
            device.free_memory(memory);
        }
    }
    ld.recycle_device_cmd_buffer(command_buffer);
}

fn destroy_accel_gpu(
    ld: &LogicalDevice,
    as_handle: sys::AccelerationStructureHandle,
    buffer: sys::Buffer,
    memory: sys::DeviceMemory,
    scratch: sys::Buffer,
    scratch_memory: sys::DeviceMemory,
) {
    let device = &ld.device;
    unsafe {
        if let Some(khr) = ld.accel_khr.as_ref() {
            khr.destroy_acceleration_structure(as_handle);
        }
        device.destroy_buffer(buffer);
        device.free_memory(memory);
        device.destroy_buffer(scratch);
        device.free_memory(scratch_memory);
    }
}

fn destroy_pending_deletion_gpu(ld: &LogicalDevice, resource: PendingDeletion) {
    let device = &ld.device;
    let bind_queue = ld.sparse_binding_queue;

    unsafe {
        match resource {
            PendingDeletion::Buffer { .. } | PendingDeletion::BufferView { .. } => {}
            PendingDeletion::ReplacedBufferGpu {
                buffer,
                memory,
                staging_buffer,
                staging_memory,
            } => {
                device.destroy_buffer(buffer);
                device.free_memory(memory);
                destroy_staging(device, staging_buffer, staging_memory);
            }
            PendingDeletion::ReplacedSparseBufferGpu {
                buffer,
                allocation_size: _,
                block_size,
                binds,
                staging_buffer,
                staging_memory,
            } => {
                if !binds.is_empty() {
                    let mut sparse_binds = Vec::with_capacity(binds.len());
                    for (res_off, _mem, _mem_off) in &binds {
                        sparse_binds.push(sys::vk_plain!(sys::VkSparseMemoryBind {
                            resourceOffset: *res_off,
                            size: block_size,
                            memory: (sys::DeviceMemory::default()).raw(),
                            memoryOffset: 0,
                            flags: (sys::SparseMemoryBind::empty()).bits()
                        }));
                    }
                    if let Err(e) = super::super::sparse::queue_bind_sparse_sync(
                        ld,
                        &ld.queue_lock,
                        bind_queue,
                        buffer,
                        &sparse_binds,
                    ) {
                        tracing::warn!(?e, "sparse unbind on replaced buffer failed");
                    }
                }
                device.destroy_buffer(buffer);
                destroy_staging(device, staging_buffer, staging_memory);
            }
            PendingDeletion::ExternalTexture { views, owner, .. } => {
                views.destroy_all(device);
                // Last plane: queue the ownership release for after the
                // registry lock drops (it submits and waits for idle).
                // Sibling planes still holding the owner release later,
                // when their own retirement drops the count to one.
                if Arc::strong_count(&owner) == 1 {
                    ld.pending_external_releases.lock_unpoisoned().push(owner);
                }
            }
            PendingDeletion::Texture {
                texture_handle: _,
                image,
                views,
                memory,
                heap_slot,
                staging_buffer,
                staging_memory,
            } => {
                views.destroy_all(device);
                device.destroy_image(image);
                ld.image_heaps.release_memory(device, memory, heap_slot);
                destroy_staging(device, staging_buffer, staging_memory);
            }
            PendingDeletion::Sampler { sampler } => {
                device.destroy_sampler(sampler);
            }
            PendingDeletion::RenderTarget {
                msaa,
                depth_image,
                depth_memory,
                depth_view,
                command_buffer,
            } => {
                destroy_render_target_gpu(
                    ld,
                    &msaa,
                    depth_image,
                    depth_memory,
                    depth_view,
                    command_buffer,
                );
            }
            PendingDeletion::Accel {
                accel_handle: _,
                as_handle,
                buffer,
                memory,
                scratch,
                scratch_memory,
            } => destroy_accel_gpu(ld, as_handle, buffer, memory, scratch, scratch_memory),
        }
    }
}

fn release_buffer_gpu_resources(ld: &LogicalDevice, entry: PendingBufferGpuRelease) {
    let PendingBufferGpuRelease {
        buffer,
        memory,
        staging_buffer,
        staging_memory,
        sparse_teardown,
    } = entry;
    let device = &ld.device;
    let bind_queue = ld.sparse_binding_queue;

    unsafe {
        if let Some(td) = sparse_teardown {
            if !td.binds.is_empty() {
                let mut sparse_binds = Vec::with_capacity(td.binds.len());
                for (res_off, _mem, _mem_off) in &td.binds {
                    sparse_binds.push(sys::vk_plain!(sys::VkSparseMemoryBind {
                        resourceOffset: *res_off,
                        size: td.block_size,
                        memory: (sys::DeviceMemory::default()).raw(),
                        memoryOffset: 0,
                        flags: (sys::SparseMemoryBind::empty()).bits()
                    }));
                }
                if let Err(e) = super::super::sparse::queue_bind_sparse_sync(
                    ld,
                    &ld.queue_lock,
                    bind_queue,
                    buffer,
                    &sparse_binds,
                ) {
                    tracing::warn!(?e, "sparse unbind on buffer destroy failed");
                }
            }
            device.destroy_buffer(buffer);
        } else {
            device.destroy_buffer(buffer);
            device.free_memory(memory);
        }
        if let Some(buf) = staging_buffer {
            device.destroy_buffer(buf);
        }
        if let Some(mem) = staging_memory {
            device.free_memory(mem);
        }
    }
}

impl LogicalDevice {
    /// Without locking the descriptor registry.
    pub(crate) fn drain_deletion_queue_ready(
        &self,
        completed_values: &HashMap<super::super::ContextHandle, u64>,
    ) -> Vec<PendingDeletion> {
        self.deletion_queue
            .lock_unpoisoned()
            .drain_ready(completed_values)
    }

    /// Locks queue and registry internally; callable through `Arc<LogicalDevice>`.
    pub(crate) fn process_deletion_queue_up_to(
        &self,
        completed_values: &HashMap<super::super::ContextHandle, u64>,
    ) {
        let drained = self.drain_deletion_queue_ready(completed_values);
        if !drained.is_empty() {
            let descriptors_arc = Arc::clone(&self.descriptors);
            let mut registry = descriptors_arc.lock_unpoisoned();
            for r in drained {
                destroy_pending_deletion(self, &mut registry, r);
            }
        }
        let pending = std::mem::take(&mut *self.pending_buffer_gpu_releases.lock_unpoisoned());
        for entry in pending {
            release_buffer_gpu_resources(self, entry);
        }
        self.drain_pending_external_releases();
    }

    /// Ownership release for retired external images, then owner drop
    /// (image/memory destroy). Callers must not hold the descriptor
    /// registry lock or `submit_order_lock`: the release flushes the
    /// worker and waits for every queue to idle. Retirement paths
    /// holding those locks only queue; the next drain point (deletion
    /// processing, timeline wait, device destroy flush) releases.
    pub(crate) fn drain_pending_external_releases(&self) {
        let pending = std::mem::take(&mut *self.pending_external_releases.lock_unpoisoned());
        for owner in pending {
            if self.is_device_lost() {
                owner.disarm();
            } else if owner.try_mark_released() {
                super::super::external::release_to_external(self, &owner);
            }
            drop(owner);
        }
    }

    pub(crate) fn process_deletion_queue_for_device(
        &self,
        contexts: &SharedContextMap,
        device_handle: super::super::DeviceHandle,
    ) {
        let completed_values =
            snapshot_context_completed_values(&self.device, contexts, device_handle);
        self.process_deletion_queue_up_to(&completed_values);
    }

    pub(crate) fn flush_deletion_queue(&self) {
        let batch = self.deletion_queue.lock_unpoisoned().drain_everything();
        if !batch.is_empty() {
            let descriptors_arc = Arc::clone(&self.descriptors);
            let mut registry = descriptors_arc.lock_unpoisoned();
            for r in batch {
                destroy_pending_deletion(self, &mut registry, r);
            }
        }
        let all = std::mem::take(&mut *self.pending_buffer_gpu_releases.lock_unpoisoned());
        for entry in all {
            release_buffer_gpu_resources(self, entry);
        }
        // Device destroy flushes before destroying the device, so a
        // queued external release always runs first.
        self.drain_pending_external_releases();
    }
}
