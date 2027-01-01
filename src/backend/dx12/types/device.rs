use super::{
    Arc, AtomicU64, ContextFenceEntry, DescriptorRegistry, DeviceDeletionQueue, Direct3D12,
    Dx12SubmissionContext, HashMap, Mutex, MutexExt, Ordering, PendingBufferGpuRelease,
    PendingDeletion, PsoCache, RTV_DSV_HEAP_CAPACITY, ResourceRegistry, RtvDsvSlots, RwLock,
    RwLockExt, SharedContextFences, device_deletion_requirements_met,
};

pub struct DeviceDirectSlot {
    pub allocator: Direct3D12::ID3D12CommandAllocator,
    pub command_list: Direct3D12::ID3D12GraphicsCommandList,
    pub fence_value: u64,
}

#[expect(dead_code)]
pub struct LogicalDevice {
    pub device: Direct3D12::ID3D12Device10,
    pub adapter_id: u32,
    pub command_queue: Direct3D12::ID3D12CommandQueue,
    pub command_allocator: Direct3D12::ID3D12CommandAllocator,
    pub rtv_heap: Direct3D12::ID3D12DescriptorHeap,
    pub rtv_descriptor_size: u32,
    pub dsv_heap: Direct3D12::ID3D12DescriptorHeap,
    pub dsv_descriptor_size: u32,
    /// Lock order: leaf lock.
    pub(in crate::backend::dx12) rtv_dsv: Mutex<RtvDsvSlots>,
    pub cbv_srv_uav_heap: Direct3D12::ID3D12DescriptorHeap,
    pub cbv_srv_uav_descriptor_size: u32,
    pub sampler_heap: Direct3D12::ID3D12DescriptorHeap,
    pub sampler_descriptor_size: u32,
    pub fence: Direct3D12::ID3D12Fence,
    pub timeline_next: Arc<AtomicU64>,
    pub retired_floor: AtomicU64,

    pub supports_reserved_buffers: bool,
    pub tile_heap_pool: Mutex<Option<super::super::tiles::TileHeapPool>>,
    pub texture_heaps: super::super::texture_heap::TextureHeaps,
    pub bindless_root_signature: Option<Direct3D12::ID3D12RootSignature>,
    pub compute_dispatch_indirect_signature: Option<Direct3D12::ID3D12CommandSignature>,
    /// Argument entry: `[push constants][wg_x][wg_y][wg_z]`; needs the root signature.
    pub compute_batch_dispatch_signature: Option<Direct3D12::ID3D12CommandSignature>,
    /// Source for chunked `CopyBufferRegion` clears; avoids the shared-descriptor
    /// aliasing hazard of `ClearUnorderedAccessViewUint` (silent WARP corruption).
    pub zero_buffer: Direct3D12::ID3D12Resource,
    /// Dropped after every context in the requirement snapshot retires.
    pub deletion_queue: Mutex<DeviceDeletionQueue>,
    pub pending_buffer_gpu_releases: Mutex<Vec<PendingBufferGpuRelease>>,
    pub device_removed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub descriptors: Arc<Mutex<DescriptorRegistry>>,
    /// Registration uses this directly, never [`Self::descriptors`].
    pub resource_registry: Arc<ResourceRegistry>,
    pub pso_cache: Arc<RwLock<PsoCache>>,
    /// Held only across GPU enqueue (queue is externally synchronized).
    pub queue_lock: Arc<Mutex<()>>,
    pub device_last_submitted_seq: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub device_direct_pool: std::sync::Mutex<Vec<DeviceDirectSlot>>,
    pub legacy_frame_table: Mutex<Option<SharedContextFrameTable>>,
    pub submission_worker: std::sync::Arc<super::super::super::submission_worker::SubmissionWorker>,
}

impl Drop for LogicalDevice {
    fn drop(&mut self) {
        super::super::device_diag_dropped(self.adapter_id);
    }
}

pub type SharedLogicalDevice = Arc<LogicalDevice>;

pub type SharedSubmissionContext = Arc<Mutex<Dx12SubmissionContext>>;

pub type SharedContextMap =
    Arc<std::sync::RwLock<HashMap<super::super::ContextHandle, SharedSubmissionContext>>>;

pub type SharedContextFrameTable = Arc<super::super::frame_table::ContextFrameTable>;

impl LogicalDevice {
    pub(crate) fn alloc_rtv_slot(&self) -> anyhow::Result<u32> {
        self.rtv_dsv.lock_unpoisoned().rtv.alloc().ok_or_else(|| {
            anyhow::anyhow!(
                "DX12 RTV descriptor heap exhausted ({RTV_DSV_HEAP_CAPACITY} slots); \
                 offscreen RenderTargets were likely dropped without destroy_render_target"
            )
        })
    }

    pub(crate) fn alloc_dsv_slot(&self) -> anyhow::Result<u32> {
        self.rtv_dsv.lock_unpoisoned().dsv.alloc().ok_or_else(|| {
            anyhow::anyhow!("DX12 DSV descriptor heap exhausted ({RTV_DSV_HEAP_CAPACITY} slots)")
        })
    }

    pub(crate) fn free_rtv_slots(&self, slots: impl IntoIterator<Item = u32>) {
        self.rtv_dsv.lock_unpoisoned().rtv.free.extend(slots);
    }

    pub(crate) fn free_dsv_slot(&self, slot: u32) {
        self.rtv_dsv.lock_unpoisoned().dsv.free.push(slot);
    }

    /// Recycle slots whose reclamation requirements have retired. Create
    /// paths call this so create/destroy churn recycles without a submit.
    /// Lock order: fences read, then descriptors.
    pub(crate) fn drain_slot_reclamations(&self, context_fences: &SharedContextFences) {
        let fences = context_fences.read_unpoisoned();
        self.descriptors
            .lock_unpoisoned()
            .drain_ready_slot_reclamations(&fences);
    }

    pub(crate) fn process_deletion_queue_up_to(&self, context_fences: &SharedContextFences) {
        let batch = {
            let fences = context_fences.read_unpoisoned();
            self.deletion_queue.lock_unpoisoned().drain_ready(&fences)
        };

        if !batch.is_empty() {
            let descriptors_arc = Arc::clone(&self.descriptors);
            let mut registry = descriptors_arc.lock_unpoisoned();
            for (requirements, resource) in batch {
                destroy_pending_deletion(self, &mut registry, resource, requirements);
            }
        }

        let ready = {
            let fences = context_fences.read_unpoisoned();
            self.take_ready_buffer_gpu_releases(&fences)
        };
        for entry in ready {
            release_buffer_gpu_resources(self, entry);
        }
    }

    /// Release the `context_fences` lock before freeing (tile path may block).
    pub(crate) fn take_ready_buffer_gpu_releases(
        &self,
        context_fences: &HashMap<super::super::ContextHandle, ContextFenceEntry>,
    ) -> Vec<PendingBufferGpuRelease> {
        let mut pending = self.pending_buffer_gpu_releases.lock_unpoisoned();
        let ready: Vec<_> = pending
            .extract_if(.., |release| {
                device_deletion_requirements_met(&release.requirements, context_fences)
            })
            .collect();
        drop(pending);
        ready
    }

    pub(crate) fn drain_pending_buffer_gpu_releases(
        &self,
        context_fences: &HashMap<super::super::ContextHandle, ContextFenceEntry>,
    ) {
        let ready = self.take_ready_buffer_gpu_releases(context_fences);
        for entry in ready {
            release_buffer_gpu_resources(self, entry);
        }
    }

    pub(crate) fn flush_deletion_queue(
        &self,
        context_fences: &HashMap<super::super::ContextHandle, ContextFenceEntry>,
    ) {
        let batch = self.deletion_queue.lock_unpoisoned().drain_everything();
        if !batch.is_empty() {
            let descriptors_arc = Arc::clone(&self.descriptors);
            let mut registry = descriptors_arc.lock_unpoisoned();
            for (requirements, resource) in batch {
                destroy_pending_deletion(self, &mut registry, resource, requirements);
            }
        }
        self.drain_pending_buffer_gpu_releases(context_fences);
    }
}

/// Reserved buffers need a queue flush after unmap before `Release`, or the
/// driver can remove the device.
fn release_buffer_gpu_resources(ld: &LogicalDevice, entry: PendingBufferGpuRelease) {
    let PendingBufferGpuRelease {
        requirements: _,
        resource,
        upload_buffer,
        coherent_readback,
        reserved_tiles,
        ..
    } = entry;
    if let Some(tiles) = reserved_tiles {
        {
            let mut pool = ld.tile_heap_pool.lock_unpoisoned();
            super::super::tiles::teardown_reserved_mappings(
                &ld.command_queue,
                &mut pool,
                &resource,
                &tiles,
            );
        }
        let fv = ld.timeline_next.fetch_add(1, Ordering::Relaxed);
        let signaled = super::super::utils::with_queue_lock(ld, || {
            unsafe { ld.command_queue.Signal(&ld.fence, fv) }.map_err(|e| {
                anyhow::anyhow!("Failed to signal device fence for reserved buffer deletion: {e:?}")
            })
        });
        if signaled.is_ok() {
            let _ = super::super::utils::wait_for_fence_on_device(&ld.fence, fv, Some(ld));
        }
    }
    drop(resource);
    drop(upload_buffer);
    drop(coherent_readback);
}

/// `queue_requirements` propagate into [`PendingBufferGpuRelease`]: re-snapshotting
/// `slot_last_seen` alone would miss non-bindless uses such as `CopyBuffer`.
pub fn destroy_pending_deletion(
    ld: &LogicalDevice,
    registry: &mut DescriptorRegistry,
    resource: PendingDeletion,
    queue_requirements: Vec<(super::super::ContextHandle, u64)>,
) {
    match resource {
        PendingDeletion::Buffer {
            buffer_handle,
            resource,
            upload_buffer,
            coherent_readback,
            reserved_tiles,
        } => {
            registry.reclaim_buffer_slots(buffer_handle, &queue_requirements);
            let release = PendingBufferGpuRelease {
                requirements: queue_requirements,
                resource,
                upload_buffer,
                coherent_readback,
                reserved_tiles,
            };
            ld.pending_buffer_gpu_releases
                .lock_unpoisoned()
                .push(release);
        }
        PendingDeletion::BufferView { buffer_handle } => {
            registry.reclaim_buffer_slots(buffer_handle, &queue_requirements);
        }
        PendingDeletion::ReplacedBufferGpu {
            resource,
            upload_buffer,
            coherent_readback,
        } => drop((resource, upload_buffer, coherent_readback)),
        PendingDeletion::ReplacedReservedBufferGpu {
            resource,
            tiles,
            upload_buffer,
            coherent_readback,
        } => {
            let _ = queue_requirements;
            {
                let mut pool = ld.tile_heap_pool.lock_unpoisoned();
                super::super::tiles::teardown_reserved_mappings(
                    &ld.command_queue,
                    &mut pool,
                    &resource,
                    &tiles,
                );
            }
            let fv = ld.timeline_next.fetch_add(1, Ordering::Relaxed);
            let signaled = super::super::utils::with_queue_lock(ld, || {
                unsafe { ld.command_queue.Signal(&ld.fence, fv) }.map_err(|e| {
                    anyhow::anyhow!("Failed to signal device fence for buffer deletion: {e:?}")
                })
            });
            if signaled.is_ok() {
                let _ = super::super::utils::wait_for_fence(&ld.fence, fv);
            }
            drop(resource);
            drop(upload_buffer);
            drop(coherent_readback);
        }
        PendingDeletion::Texture {
            texture_handle,
            resource,
            heap_slot,
        } => {
            registry.reclaim_texture_slots(texture_handle, &queue_requirements);
            drop(resource);
            ld.texture_heaps.release(heap_slot);
        }
        PendingDeletion::StandaloneResource(resource) => drop(resource),
        PendingDeletion::Accel {
            accel_handle,
            resource,
            scratch,
        } => {
            registry.reclaim_accel_slots(accel_handle, &queue_requirements);
            drop(resource);
            drop(scratch);
        }
        PendingDeletion::Pipeline {
            pso,
            root_signature,
        } => drop((pso, root_signature)),
        PendingDeletion::RayTracingPipeline {
            state_object,
            root_signature,
            sbt,
        } => drop((state_object, root_signature, sbt)),
        PendingDeletion::RenderTarget {
            msaa,
            depth_texture,
            command_list,
            rtv_offsets,
            dsv_offset,
        } => {
            ld.free_rtv_slots(rtv_offsets);
            if let Some(dsv) = dsv_offset {
                ld.free_dsv_slot(dsv);
            }
            drop((msaa, depth_texture, command_list));
        }
    }
}
