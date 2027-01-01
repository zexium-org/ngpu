use super::super::types;
use super::super::{DeviceHandle, VulkanState};
use super::query::RtMeshFeatures;
use crate::backend::vulkan::sys;
use crate::checked::{CheckedAt, sat_u32};
use crate::sync::RwLockExt;
use anyhow::{Context, Result};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

/// Destroys a not-yet-published device and the objects created on it, in
/// reverse creation order, unless disarmed once setup fully succeeds.
/// The bindless descriptor set needs no entry: destroying its pool frees it
/// (the pool is created without `FREE_DESCRIPTOR_SET`).
struct DeviceSetupGuard {
    device: sys::Device,
    command_pool: Option<sys::CommandPool>,
    descriptor_set_layout: Option<sys::DescriptorSetLayout>,
    descriptor_pool: Option<sys::DescriptorPool>,
    pipeline_layout: Option<sys::PipelineLayout>,
    pipeline_cache: Option<sys::PipelineCache>,
    armed: bool,
}

impl DeviceSetupGuard {
    const fn new(device: sys::Device) -> Self {
        Self {
            device,
            command_pool: None,
            descriptor_set_layout: None,
            descriptor_pool: None,
            pipeline_layout: None,
            pipeline_cache: None,
            armed: true,
        }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for DeviceSetupGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        // Nothing here was published or submitted to, so immediate
        // destruction needs no idle wait.
        unsafe {
            if let Some(cache) = self.pipeline_cache {
                self.device.destroy_pipeline_cache(cache);
            }
            if let Some(layout) = self.pipeline_layout {
                self.device.destroy_pipeline_layout(layout);
            }
            if let Some(pool) = self.descriptor_pool {
                self.device.destroy_descriptor_pool(pool);
            }
            if let Some(layout) = self.descriptor_set_layout {
                self.device.destroy_descriptor_set_layout(layout);
            }
            if let Some(pool) = self.command_pool {
                self.device.destroy_command_pool(pool);
            }
            self.device.destroy_device();
        }
    }
}

#[expect(clippy::struct_excessive_bools)]
pub(super) struct FinishParams<'a> {
    pub(super) adapter_id: u32,
    pub(super) device: sys::Device,
    pub(super) physical_device_handle: sys::PhysicalDevice,
    pub(super) queue_family_index: u32,
    pub(super) compute_queue_family: u32,
    pub(super) compute_pool_size: u32,
    pub(super) compute_queue_topology: types::ComputeQueueTopology,
    pub(super) sparse_queue_family_index: u32,
    pub(super) supports_sparse: bool,
    pub(super) available_device_exts: &'a std::collections::HashSet<String>,
    pub(super) enable_accel: bool,
    pub(super) enable_rtp: bool,
    pub(super) enable_mesh: bool,
    pub(super) rt_mesh: RtMeshFeatures,
    #[cfg_attr(not(unix), expect(dead_code))]
    pub(super) external_texture: bool,
    pub(super) limits: types::DeviceLimits,
    pub(super) bindless_capacity: Option<std::num::NonZeroU32>,
    pub(super) vk_timestamp_compute_and_graphics: bool,
    pub(super) vk_timestamp_period_ns: f32,
    pub(super) retained_budget: u64,
}

#[expect(clippy::too_many_lines)]
pub(super) fn finish(state: &mut VulkanState, params: FinishParams<'_>) -> Result<DeviceHandle> {
    let FinishParams {
        adapter_id,
        device,
        physical_device_handle,
        queue_family_index,
        compute_queue_family,
        compute_pool_size,
        compute_queue_topology,
        sparse_queue_family_index,
        supports_sparse,
        available_device_exts,
        enable_accel,
        enable_rtp,
        enable_mesh,
        rt_mesh,
        limits,
        bindless_capacity,
        vk_timestamp_compute_and_graphics,
        vk_timestamp_period_ns,
        retained_budget,
        ..
    } = params;
    // Armed until the device and its owner context are fully set up; any
    // `?` below (sparse probe, pools, layouts, cache, extension loaders,
    // submission worker, owner context) tears down what was created.
    let mut guard = DeviceSetupGuard::new(device.clone());
    // Resolve the effective per-category capacity against every
    // update-after-bind ceiling before creating layout/pool: `None`
    // lowers the portable default to a smaller device, a request
    // above the device maximum errors explicitly.
    let bindless_capacity = limits.bindless_capacity(bindless_capacity, enable_accel)?;
    let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

    let mut compute_queues = Vec::with_capacity(compute_pool_size as usize);
    if compute_queue_topology == types::ComputeQueueTopology::SharedWithGraphics {
        for _ in 0..compute_pool_size {
            compute_queues.push(queue);
        }
    } else if compute_queue_family == queue_family_index {
        for i in 1..=compute_pool_size {
            compute_queues.push(unsafe { device.get_device_queue(compute_queue_family, i) });
        }
    } else {
        for i in 0..compute_pool_size {
            compute_queues.push(unsafe { device.get_device_queue(compute_queue_family, i) });
        }
    }
    let free_compute_queue_indices: VecDeque<usize> = (0..compute_queues.len()).collect();

    let sparse_binding_queue = if supports_sparse {
        unsafe { device.get_device_queue(sparse_queue_family_index, 0) }
    } else {
        sys::Queue::default()
    };

    // Measured, not assumed: exposed as the runtime's
    // `buffer_page_size` (the adapter-level value predates any
    // logical device to probe with).
    let sparse_buffer_block_size = if supports_sparse {
        Some(
            super::super::sparse::query_sparse_buffer_block_size(&device)
                .context("query_sparse_buffer_block_size")?,
        )
    } else {
        None
    };

    let pool_info = sys::vk_struct!(sys::VkCommandPoolCreateInfo {
        queueFamilyIndex: queue_family_index,
        flags: sys::CommandPoolCreate::RESET_COMMAND_BUFFER.bits()
    });

    let command_pool = unsafe { device.create_command_pool(&pool_info) }
        .context("Failed to create command pool")?;
    guard.command_pool = Some(command_pool);

    let (
        bindless_descriptor_pool,
        bindless_descriptor_set_layout,
        bindless_descriptor_set,
        bindless_pipeline_layout,
    ) = {
        let mut binding_flags = vec![
            sys::DescriptorBinding::PARTIALLY_BOUND | sys::DescriptorBinding::UPDATE_AFTER_BIND,
            sys::DescriptorBinding::PARTIALLY_BOUND | sys::DescriptorBinding::UPDATE_AFTER_BIND,
            sys::DescriptorBinding::PARTIALLY_BOUND | sys::DescriptorBinding::UPDATE_AFTER_BIND,
            sys::DescriptorBinding::PARTIALLY_BOUND | sys::DescriptorBinding::UPDATE_AFTER_BIND,
            sys::DescriptorBinding::PARTIALLY_BOUND | sys::DescriptorBinding::UPDATE_AFTER_BIND,
        ];
        if enable_accel {
            binding_flags.push(
                sys::DescriptorBinding::PARTIALLY_BOUND | sys::DescriptorBinding::UPDATE_AFTER_BIND,
            );
        }

        let mut binding_flags_info =
            sys::vk_struct!(sys::VkDescriptorSetLayoutBindingFlagsCreateInfo {
                bindingCount: sys::slice_len(&binding_flags),
                pBindingFlags: sys::slice_ptr(&binding_flags).cast()
            });

        let mut bindings = vec![
            sys::vk_plain!(sys::VkDescriptorSetLayoutBinding {
                binding: types::bindless_bindings::STORAGE_BUFFERS,
                descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: bindless_capacity,
                stageFlags: sys::ShaderStage::ALL.bits()
            }),
            sys::vk_plain!(sys::VkDescriptorSetLayoutBinding {
                binding: types::bindless_bindings::UNIFORM_BUFFERS,
                descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptorCount: bindless_capacity,
                stageFlags: sys::ShaderStage::ALL.bits()
            }),
            sys::vk_plain!(sys::VkDescriptorSetLayoutBinding {
                binding: types::bindless_bindings::SAMPLED_IMAGES,
                descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptorCount: bindless_capacity,
                stageFlags: sys::ShaderStage::ALL.bits()
            }),
            sys::vk_plain!(sys::VkDescriptorSetLayoutBinding {
                binding: types::bindless_bindings::STORAGE_IMAGES,
                descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptorCount: bindless_capacity,
                stageFlags: sys::ShaderStage::ALL.bits()
            }),
            sys::vk_plain!(sys::VkDescriptorSetLayoutBinding {
                binding: types::bindless_bindings::SAMPLERS,
                descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_SAMPLER,
                descriptorCount: bindless_capacity,
                stageFlags: sys::ShaderStage::ALL.bits()
            }),
        ];
        if enable_accel {
            bindings.push(sys::vk_plain!(sys::VkDescriptorSetLayoutBinding {
                binding: types::bindless_bindings::ACCEL,
                descriptorType: sys::VkDescriptorType::DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptorCount: bindless_capacity,
                stageFlags: sys::ShaderStage::ALL.bits()
            }));
        }

        let layout_info = sys::chain!(sys::vk_struct!(sys::VkDescriptorSetLayoutCreateInfo { bindingCount: sys::slice_len(&bindings), pBindings: sys::slice_ptr(&bindings), flags: sys::DescriptorSetLayoutCreate::UPDATE_AFTER_BIND_POOL.bits() }); &mut binding_flags_info);

        let descriptor_set_layout = unsafe { device.create_descriptor_set_layout(&layout_info) }
            .context("Failed to create bindless descriptor set layout")?;
        guard.descriptor_set_layout = Some(descriptor_set_layout);

        let mut pool_sizes = vec![
            sys::vk_plain!(sys::VkDescriptorPoolSize {
                r#type: sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: bindless_capacity
            }),
            sys::vk_plain!(sys::VkDescriptorPoolSize {
                r#type: sys::VkDescriptorType::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                descriptorCount: bindless_capacity
            }),
            sys::vk_plain!(sys::VkDescriptorPoolSize {
                r#type: sys::VkDescriptorType::DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                descriptorCount: bindless_capacity
            }),
            sys::vk_plain!(sys::VkDescriptorPoolSize {
                r#type: sys::VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_IMAGE,
                descriptorCount: bindless_capacity
            }),
            sys::vk_plain!(sys::VkDescriptorPoolSize {
                r#type: sys::VkDescriptorType::DESCRIPTOR_TYPE_SAMPLER,
                descriptorCount: bindless_capacity
            }),
        ];
        if enable_accel {
            pool_sizes.push(sys::vk_plain!(sys::VkDescriptorPoolSize {
                r#type: sys::VkDescriptorType::DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                descriptorCount: bindless_capacity
            }));
        }

        let pool_info = sys::vk_struct!(sys::VkDescriptorPoolCreateInfo {
            poolSizeCount: sys::slice_len(&pool_sizes),
            pPoolSizes: sys::slice_ptr(&pool_sizes),
            maxSets: 1,
            flags: sys::DescriptorPoolCreate::UPDATE_AFTER_BIND.bits()
        });

        let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info) }
            .context("Failed to create bindless descriptor pool")?;
        guard.descriptor_pool = Some(descriptor_pool);

        let set_layouts = [descriptor_set_layout];
        let alloc_info = sys::vk_struct!(sys::VkDescriptorSetAllocateInfo {
            descriptorPool: descriptor_pool.raw(),
            descriptorSetCount: sys::slice_len(&set_layouts),
            pSetLayouts: sys::slice_ptr(&set_layouts).cast()
        });

        let descriptor_sets = unsafe { device.allocate_descriptor_sets(&alloc_info) }
            .context("Failed to allocate bindless descriptor set")?;

        let descriptor_set = *descriptor_sets.at(0)?;

        let layouts = [descriptor_set_layout];

        let slot_range = sys::vk_plain!(sys::VkPushConstantRange {
            stageFlags: sys::ShaderStage::ALL.bits(),
            offset: 0,
            size: sat_u32(types::TOTAL_PUSH_BYTES)
        });

        let pipeline_layout_info = sys::vk_struct!(sys::VkPipelineLayoutCreateInfo {
            setLayoutCount: sys::slice_len(&layouts),
            pSetLayouts: sys::slice_ptr(&layouts).cast(),
            pushConstantRangeCount: sys::slice_len(std::slice::from_ref(&slot_range)),
            pPushConstantRanges: sys::slice_ptr(std::slice::from_ref(&slot_range))
        });

        let pipeline_layout = unsafe { device.create_pipeline_layout(&pipeline_layout_info) }
            .context("Failed to create bindless pipeline layout")?;
        guard.pipeline_layout = Some(pipeline_layout);

        tracing::info!(
            "Pipeline layout includes {} bytes of push constants for resource slot indices",
            slot_range.size
        );

        tracing::info!("Created descriptor infrastructure: pool, layout, set, pipeline layout");

        (
            Some(descriptor_pool),
            Some(descriptor_set_layout),
            Some(descriptor_set),
            Some(pipeline_layout),
        )
    };

    let initial_pipeline_cache_bytes = dirs::cache_dir()
        .map(|d| {
            d.join("ngpu")
                .join(format!("pipeline_cache_{adapter_id}.bin"))
        })
        .and_then(|path| std::fs::read(path).ok())
        .unwrap_or_default();
    let pipeline_cache_ci = sys::vk_struct!(sys::VkPipelineCacheCreateInfo {
        initialDataSize: sys::slice_bytes(&initial_pipeline_cache_bytes),
        pInitialData: sys::slice_ptr(&initial_pipeline_cache_bytes).cast()
    });
    let pipeline_cache = unsafe { device.create_pipeline_cache(&pipeline_cache_ci) }
        .context("Failed to create VkPipelineCache")?;
    guard.pipeline_cache = Some(pipeline_cache);

    let handle = state.devices.next_handle;
    state.devices.next_handle += 1;

    let accel_khr = enable_accel
        .then(|| sys::ext::AccelerationStructure::new(&device))
        .transpose()
        .context("Failed to load VK_KHR_acceleration_structure")?;
    let rtp_khr = enable_rtp
        .then(|| sys::ext::RayTracingPipeline::new(&device))
        .transpose()
        .context("Failed to load VK_KHR_ray_tracing_pipeline")?;
    let mesh_ext = enable_mesh
        .then(|| sys::ext::MeshShader::new(&device))
        .transpose()
        .context("Failed to load VK_EXT_mesh_shader")?;
    let (
        rt_shader_group_handle_size,
        rt_shader_group_handle_alignment,
        rt_shader_group_base_alignment,
    ) = if enable_rtp {
        let mut rtp_props =
            sys::vk_struct!(sys::VkPhysicalDeviceRayTracingPipelinePropertiesKHR {});
        let mut props2 =
            sys::chain!(sys::vk_struct!(sys::VkPhysicalDeviceProperties2 {  }); &mut rtp_props);
        unsafe {
            state
                .instance
                .get_physical_device_properties2(physical_device_handle, &mut props2);
        }
        (
            rtp_props.shaderGroupHandleSize,
            rtp_props.shaderGroupHandleAlignment.max(1),
            rtp_props.shaderGroupBaseAlignment.max(1),
        )
    } else {
        (0, 1, 1)
    };

    let resource_registry = Arc::new(types::ResourceRegistry::new(bindless_capacity));
    let queue_lock = Arc::new(Mutex::new(()));
    let compute_queue_locks: Vec<Arc<Mutex<()>>> =
        if compute_queue_topology == types::ComputeQueueTopology::SharedWithGraphics {
            vec![Arc::clone(&queue_lock)]
        } else {
            compute_queues
                .iter()
                .map(|_| Arc::new(Mutex::new(())))
                .collect()
        };
    let active_context_queue_locks: Vec<Arc<Mutex<()>>> = compute_queue_locks
        .iter()
        .filter(|lock| !Arc::ptr_eq(lock, &queue_lock))
        .map(Arc::clone)
        .collect();
    state.devices.logical.insert(
        handle,
        Arc::new(types::LogicalDevice {
            device,
            physical_device: physical_device_handle,
            adapter_id,
            queue,
            queue_family: queue_family_index,
            compute_queue_family,
            compute_queues,
            free_compute_queue_indices: Mutex::new(free_compute_queue_indices),
            compute_queue_locks,
            next_shared_compute_queue: std::sync::atomic::AtomicUsize::new(0),
            sparse_buffer_block_size,
            free_device_cmd_buffers: Mutex::new(Vec::new()),
            sparse_binding_queue,
            command_pool,
            enabled_extensions: {
                let mut exts = types::EnabledDeviceExtensions::empty();
                exts.set(
                    types::EnabledDeviceExtensions::SWAPCHAIN,
                    available_device_exts.contains("VK_KHR_swapchain"),
                );
                exts
            },
            rt_mesh,
            limits,
            #[cfg(unix)]
            external_texture: params.external_texture,
            accel_khr,
            rtp_khr,
            mesh_ext,
            rt_shader_group_handle_size,
            rt_shader_group_handle_alignment,
            rt_shader_group_base_alignment,
            bindless_descriptor_pool,
            bindless_descriptor_set_layout,
            bindless_descriptor_set,
            storage_binding_range: std::sync::atomic::AtomicU64::new(
                limits.max_storage_buffer_range,
            ),
            bindless_pipeline_layout,
            descriptors: Arc::new(Mutex::new(types::DescriptorRegistry::new(Arc::clone(
                &resource_registry,
            )))),
            resource_registry,
            deletion_queue: Mutex::new(types::DeviceDeletionQueue::new()),
            image_heaps: super::super::image_heap::ImageHeaps::new(retained_budget),
            retained_budget,
            pending_buffer_gpu_releases: Mutex::new(Vec::new()),
            pending_external_releases: Mutex::new(Vec::new()),
            timeline_next: Arc::new(AtomicU64::new(1)),
            retired_floor: AtomicU64::new(0),
            timeline_wait_targets: Mutex::new(BTreeMap::new()),
            timeline_retired: AtomicU64::new(0),
            queue_lock,
            active_context_queue_locks: Mutex::new(active_context_queue_locks),
            pipeline_cache,
            vk_timestamp_compute_and_graphics,
            vk_timestamp_period_ns,
            legacy_frame_table: Mutex::new(None),
            submission_worker: Arc::new(crate::backend::submission_worker::SubmissionWorker::new()?),
            device_lost: std::sync::atomic::AtomicBool::new(false),
            submit_order_lock: Mutex::new(()),
            burned_timeline_values: Mutex::new(std::collections::HashSet::new()),
            pending_texture_inits: Mutex::new(Vec::new()),
        }),
    );

    tracing::info!(
        "Created Vulkan device {} for adapter {} (compute pool: {} slots, family {}, topology={:?})",
        handle,
        adapter_id,
        compute_pool_size,
        compute_queue_family,
        compute_queue_topology
    );
    if let Some(ld) = state.devices.logical.get(&handle).cloned() {
        // Slot exhaustion drains retired reclamations and retries once,
        // instead of every creation draining speculatively.
        let weak_ld = Arc::downgrade(&ld);
        let contexts = state.contexts.map.clone();
        let reclaim_hook: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            if let Some(ld) = weak_ld.upgrade() {
                ld.drain_slot_reclamations(&contexts, handle);
            }
        });
        ld.resource_registry.set_reclaim_hook(&reclaim_hook);
        super::super::frame_table::reserve_device_bindless_slots(&ld);
        if let Err(e) = create_device_owner_context(state, handle, &ld) {
            // Unpublish before teardown so no registered orphan device (or
            // owner context) outlives the guard destroying its objects.
            if let Some(owner) = state.devices.owners.remove(&handle)
                && let Some(sc_arc) = state.contexts.map.write_unpoisoned().remove(&owner)
            {
                match Arc::try_unwrap(sc_arc) {
                    Ok(sc_mutex) => {
                        let mut sc = sc_mutex
                            .into_inner()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        crate::backend::signal_fence::join_fence_poller(
                            &sc.fence_shutdown,
                            sc.fence_thread.take(),
                        );
                        unsafe {
                            ld.device.destroy_command_pool(sc.command_pool);
                            ld.device.destroy_semaphore(sc.timeline_semaphore);
                        }
                    }
                    Err(_) => {
                        tracing::error!(
                            "device-owner context {owner} still has extra Arc owners \
                             after failed device setup; leaking its objects"
                        );
                    }
                }
            }
            state.devices.logical.remove(&handle);
            // Drops the submission worker before the guard destroys the
            // device objects and the device itself on return.
            drop(ld);
            return Err(e);
        }
    }
    guard.disarm();
    Ok(handle)
}

fn create_device_owner_context(
    state: &mut VulkanState,
    device_handle: DeviceHandle,
    ld: &types::SharedLogicalDevice,
) -> Result<()> {
    let mut timeline_sem_type = sys::vk_struct!(sys::VkSemaphoreTypeCreateInfo {
        semaphoreType: sys::VkSemaphoreType::SEMAPHORE_TYPE_TIMELINE,
        initialValue: 0
    });
    let timeline_sem_ci =
        sys::chain!(sys::vk_struct!(sys::VkSemaphoreCreateInfo {  }); &mut timeline_sem_type);
    let timeline_semaphore = unsafe { ld.device.create_semaphore(&timeline_sem_ci) }
        .context("Failed to create device-owner Vulkan timeline semaphore")?;

    let pool_info = sys::vk_struct!(sys::VkCommandPoolCreateInfo {
        queueFamilyIndex: ld.queue_family,
        flags: sys::CommandPoolCreate::RESET_COMMAND_BUFFER.bits()
    });
    let command_pool = match unsafe { ld.device.create_command_pool(&pool_info) } {
        Ok(pool) => pool,
        Err(e) => {
            unsafe {
                ld.device.destroy_semaphore(timeline_semaphore);
            }
            return Err(e).context("Failed to create device-owner command pool");
        }
    };

    let owner_id = state.contexts.next_id;
    state.contexts.next_id = state.contexts.next_id.saturating_add(1);

    state.contexts.map.write_unpoisoned().insert(
        owner_id,
        Arc::new(Mutex::new(types::SubmissionContext {
            device: device_handle,
            is_device_owner: true,
            queue: ld.queue,
            queue_family: ld.queue_family,
            queue_index: None,
            queue_lock: Arc::clone(&ld.queue_lock),
            timeline_semaphore,
            last_submitted_seq: 0,
            last_queue_submit: None,
            signal_queue: Arc::new(crate::signal::SignalQueue::new()),
            fence_shutdown: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            fence_thread: None,
            command_pool,
            free_cmd_buffers: Vec::new(),
            timeline_cmd_buffers: std::collections::HashMap::new(),
            graphics_timeline_cmd_buffers: std::collections::HashMap::new(),
            staging_belt: super::super::staging::StagingBelt::new(
                ld.limits.optimal_buffer_copy_offset_alignment,
                ld.retained_budget,
            ),
            texture_staging_pool: super::super::staging::TextureStagingPool::new(
                ld.retained_budget,
            ),
            deletion_queue: types::DeletionQueue::new(),
            frame_table: super::super::frame_table::device_owner_frame_table_stub(),
            pending_gpu_profiles: Vec::new(),
        })),
    );
    state.devices.owners.insert(device_handle, owner_id);
    Ok(())
}
