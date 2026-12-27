use super::super::{DeviceHandle, VulkanState};
use crate::backend::vulkan::sys;
use crate::sync::{MutexExt, RwLockExt};

#[expect(clippy::too_many_lines)]
pub(in crate::backend::vulkan) fn destroy(state: &mut VulkanState, device_handle: DeviceHandle) {
    let device_owner = state.devices.owners.remove(&device_handle);
    tracing::info!(
        %device_handle,
        global_devices = state.devices.logical.len(),
        buffers = state.resources.buffers.read_unpoisoned().entries.len(),
        shaders = state.resources.shaders.read_unpoisoned().entries.len(),
        graphics_pipelines = state.resources.pipelines.read_unpoisoned().entries.len(),
        compute_pipelines = state.resources.compute_pipelines.read_unpoisoned().entries.len(),
        render_targets = state.resources.render_targets.read_unpoisoned().entries.len(),
        textures = state.resources.textures.read_unpoisoned().entries.len(),
        samplers = state.resources.samplers.read_unpoisoned().entries.len(),
        "destroying Vulkan device"
    );
    if let Some(logical_device) = state.devices.logical.remove(&device_handle) {
        let wait_result = logical_device.synchronized_device_wait_idle();

        if !matches!(wait_result, Err(sys::Error::ERROR_DEVICE_LOST))
            && let Some(ft) = logical_device.legacy_frame_table.lock_unpoisoned().take()
        {
            super::super::frame_table::destroy_context(state, &logical_device, &ft);
        }

        unsafe {
            if matches!(wait_result, Err(sys::Error::ERROR_DEVICE_LOST)) {
                let pending = logical_device
                    .deletion_queue
                    .lock_unpoisoned()
                    .pending_len();
                tracing::warn!(
                    %device_handle,
                    pending_deferred = pending,
                    "lost Vulkan device — skipping per-object destroy, calling vkDestroyDevice only (driver may be in an invalid state)"
                );
                state
                    .resources
                    .buffers
                    .write_unpoisoned()
                    .entries
                    .retain(|_, b| b.device_handle != device_handle);
                state
                    .resources
                    .shaders
                    .write_unpoisoned()
                    .entries
                    .retain(|_, s| s.device_handle != device_handle);
                state
                    .resources
                    .pipelines
                    .write_unpoisoned()
                    .entries
                    .retain(|_, p| p.device_handle != device_handle);
                state
                    .resources
                    .compute_pipelines
                    .write_unpoisoned()
                    .entries
                    .retain(|_, p| p.device_handle != device_handle);
                state
                    .resources
                    .render_targets
                    .write_unpoisoned()
                    .entries
                    .retain(|_, t| t.device_handle != device_handle);
                state
                    .resources
                    .textures
                    .write_unpoisoned()
                    .entries
                    .retain(|_, t| t.device_handle != device_handle);
                state
                    .resources
                    .samplers
                    .write_unpoisoned()
                    .entries
                    .retain(|_, s| s.device_handle != device_handle);
                state
                    .staging
                    .compute_fences
                    .lock_unpoisoned()
                    .retain(|_, (dh, _, _)| *dh != device_handle);
                state
                    .contexts
                    .map
                    .write_unpoisoned()
                    .retain(|_, sc| sc.lock_unpoisoned().device != device_handle);
                logical_device
                    .image_heaps
                    .destroy_all(&logical_device.device);
                logical_device.device.destroy_device();
                return;
            }

            logical_device.flush_deletion_queue();

            if let Some(owner) = device_owner {
                super::super::context::destroy_device_owner(state, &logical_device, owner);
            }

            let ctx_keys: Vec<_> = state
                .contexts
                .map
                .read_unpoisoned()
                .iter()
                .filter(|(_, sc)| sc.lock_unpoisoned().device == device_handle)
                .map(|(k, _)| *k)
                .collect();
            for key in ctx_keys {
                let value = state.contexts.map.write_unpoisoned().remove(&key);
                if let Some(sc_arc) = value {
                    let mut sc = sc_arc.lock_unpoisoned();
                    sc.staging_belt.destroy_all(&logical_device);
                    sc.texture_staging_pool.destroy_all(&logical_device);
                }
            }

            let buffer_handles: Vec<_> = state
                .resources
                .buffers
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, b)| b.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();

            for handle in buffer_handles {
                if let Some(buffer) = state
                    .resources
                    .buffers
                    .write_unpoisoned()
                    .entries
                    .remove(&handle)
                    && !buffer
                        .state
                        .contains(super::super::types::BufferStateFlags::VIEW)
                {
                    logical_device.device.destroy_buffer(buffer.buffer);
                    logical_device.device.free_memory(buffer.memory);
                    if let Some(staging) = buffer.staging_buffer {
                        logical_device.device.destroy_buffer(staging);
                    }
                    if let Some(staging_mem) = buffer.staging_memory {
                        logical_device.device.free_memory(staging_mem);
                    }
                }
            }

            let shader_handles: Vec<_> = state
                .resources
                .shaders
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, s)| s.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in shader_handles {
                let value = state
                    .resources
                    .shaders
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(shader) = value {
                    if let Some(module) = shader.vertex_module {
                        logical_device.device.destroy_shader_module(module);
                    }
                    if let Some(module) = shader.fragment_module {
                        logical_device.device.destroy_shader_module(module);
                    }
                    if let Some(module) = shader.compute_module {
                        logical_device.device.destroy_shader_module(module);
                    }
                }
            }

            let pipeline_handles: Vec<_> = state
                .resources
                .pipelines
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, p)| p.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in pipeline_handles {
                let value = state
                    .resources
                    .pipelines
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(pipeline) = value {
                    if pipeline.pipeline != sys::Pipeline::NULL {
                        logical_device.device.destroy_pipeline(pipeline.pipeline);
                    }
                    if pipeline.owns_layout && pipeline.layout != sys::PipelineLayout::NULL {
                        logical_device
                            .device
                            .destroy_pipeline_layout(pipeline.layout);
                    }
                }
            }

            let compute_pipeline_handles: Vec<_> = state
                .resources
                .compute_pipelines
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, p)| p.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in compute_pipeline_handles {
                let value = state
                    .resources
                    .compute_pipelines
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(pipeline) = value {
                    if pipeline.pipeline != sys::Pipeline::NULL {
                        logical_device.device.destroy_pipeline(pipeline.pipeline);
                    }
                    if pipeline.owns_layout && pipeline.layout != sys::PipelineLayout::NULL {
                        logical_device
                            .device
                            .destroy_pipeline_layout(pipeline.layout);
                    }
                }
            }

            let pipeline_cache_disk_path = dirs::cache_dir().map(|d| {
                d.join("ngpu")
                    .join(format!("pipeline_cache_{}.bin", logical_device.adapter_id))
            });
            if logical_device.pipeline_cache != sys::PipelineCache::NULL {
                match logical_device
                    .device
                    .get_pipeline_cache_data(logical_device.pipeline_cache)
                {
                    Ok(data) => {
                        if let Some(path) = pipeline_cache_disk_path.as_ref() {
                            if let Some(parent) = path.parent() {
                                let _ = std::fs::create_dir_all(parent);
                            }
                            if let Err(e) = std::fs::write(path, data) {
                                tracing::warn!(?e, path = ?path, "failed to write VkPipelineCache");
                            }
                        }
                    }
                    Err(e) => tracing::warn!(?e, "failed vkGetPipelineCacheData"),
                }
                logical_device
                    .device
                    .destroy_pipeline_cache(logical_device.pipeline_cache);
            }

            let target_handles: Vec<_> = state
                .resources
                .render_targets
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, t)| t.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in target_handles {
                let value = state
                    .resources
                    .render_targets
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(target) = value {
                    if let Some(depth_view) = target.depth_view {
                        logical_device.device.destroy_image_view(depth_view);
                    }
                    if let Some(depth_image) = target.depth_image {
                        logical_device.device.destroy_image(depth_image);
                    }
                    if let Some(depth_memory) = target.depth_memory {
                        logical_device.device.free_memory(depth_memory);
                    }
                }
            }

            let surface_handles: Vec<_> = state
                .resources
                .surfaces
                .iter()
                .filter(|(_, s)| s.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in surface_handles {
                super::super::surface::destroy_with_logical_device(
                    &state.instance,
                    &logical_device,
                    &state.devices.logical,
                    &mut state.resources.surfaces,
                    &state.resources.textures,
                    handle,
                    true,
                );
            }

            let texture_handles: Vec<_> = state
                .resources
                .textures
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, t)| t.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in texture_handles {
                let value = state
                    .resources
                    .textures
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(texture) = value {
                    texture.views.destroy_all(&logical_device.device);
                    logical_device.device.destroy_image(texture.image);
                    logical_device.image_heaps.release_memory(
                        &logical_device.device,
                        texture.memory,
                        texture.heap_slot,
                    );
                    if let Some(staging_buffer) = texture.staging_buffer {
                        logical_device.device.destroy_buffer(staging_buffer);
                    }
                    if let Some(staging_memory) = texture.staging_memory {
                        logical_device.device.free_memory(staging_memory);
                    }
                }
            }

            let accel_handles: Vec<_> = state
                .resources
                .accels
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, a)| a.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in accel_handles {
                let value = state
                    .resources
                    .accels
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(accel) = value {
                    if let Some(khr) = logical_device.accel_khr.as_ref() {
                        khr.destroy_acceleration_structure(accel.as_handle);
                    }
                    logical_device.device.destroy_buffer(accel.buffer);
                    logical_device.device.free_memory(accel.memory);
                    logical_device.device.destroy_buffer(accel.scratch);
                    logical_device.device.free_memory(accel.scratch_memory);
                }
            }

            let sampler_handles: Vec<_> = state
                .resources
                .samplers
                .read_unpoisoned()
                .entries
                .iter()
                .filter(|(_, s)| s.device_handle == device_handle)
                .map(|(h, _)| *h)
                .collect();
            for handle in sampler_handles {
                let value = state
                    .resources
                    .samplers
                    .write_unpoisoned()
                    .entries
                    .remove(&handle);
                if let Some(sampler) = value {
                    logical_device.device.destroy_sampler(sampler.sampler);
                }
            }

            let fence_tokens: Vec<u64> = state
                .staging
                .compute_fences
                .lock_unpoisoned()
                .iter()
                .filter(|(_, (dh, _, _))| *dh == device_handle)
                .map(|(tok, _)| *tok)
                .collect();
            let mut fence_pool = state.staging.compute_fences.lock_unpoisoned();
            for tok in fence_tokens {
                if let Some((_, fence, cmd_buf)) = fence_pool.remove(&tok) {
                    if let Some(cb) = cmd_buf {
                        logical_device.free_device_cmd_buffers_now(&[cb]);
                    }
                    logical_device.device.destroy_fence(fence);
                }
            }

            if let Some(pipeline_layout) = logical_device.bindless_pipeline_layout {
                logical_device
                    .device
                    .destroy_pipeline_layout(pipeline_layout);
            }
            if let Some(pool) = logical_device.bindless_descriptor_pool {
                logical_device.device.destroy_descriptor_pool(pool);
            }
            if let Some(layout) = logical_device.bindless_descriptor_set_layout {
                logical_device.device.destroy_descriptor_set_layout(layout);
            }

            logical_device
                .free_device_cmd_buffers
                .lock_unpoisoned()
                .clear();
            logical_device
                .device
                .destroy_command_pool(logical_device.command_pool);

            logical_device
                .image_heaps
                .destroy_all(&logical_device.device);
            logical_device.device.destroy_device();
        }
        tracing::info!(%device_handle, "destroyed Vulkan device");
    }
}

pub(in crate::backend::vulkan) fn is_valid(
    state: &VulkanState,
    device_handle: DeviceHandle,
) -> bool {
    state.devices.logical.contains_key(&device_handle)
}
