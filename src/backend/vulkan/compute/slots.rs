use super::{
    BufferHandle, BufferState, DeviceHandle, GpuCommand, GraphCommand, HashMap, RenderCommand,
    ResourceBarrier, RwLockExt, SharedBufferTable, SharedComputePipelineTable, SharedPipelineTable,
    SlotKey,
};

pub(in super::super) const fn slot_key_from_category(
    cat: crate::types::ResourceCategory,
    index: u32,
) -> SlotKey {
    use crate::types::ResourceCategory;
    match cat {
        ResourceCategory::Scattered => SlotKey::StorageBuffer(index),
        ResourceCategory::Broadcast => SlotKey::UniformBuffer(index),
        ResourceCategory::Texture => SlotKey::SampledTexture(index),
        ResourceCategory::StorageImage => SlotKey::StorageImage(index),
        ResourceCategory::Sampler => SlotKey::Sampler(index),
        ResourceCategory::Accel => SlotKey::Accel(index),
    }
}

pub(in super::super) fn buffer_stride_for_bindless_index(
    buffers: &HashMap<BufferHandle, BufferState>,
    device_handle: DeviceHandle,
    index: u32,
    cat: crate::types::ResourceCategory,
) -> Option<u32> {
    for b in buffers.values() {
        if b.device_handle != device_handle {
            continue;
        }
        match cat {
            crate::types::ResourceCategory::Scattered
                if b.state
                    .contains(super::super::types::BufferStateFlags::STORAGE)
                    && b.bindless_index == Some(index) =>
            {
                return b.element_stride;
            }
            crate::types::ResourceCategory::Broadcast
                if !b
                    .state
                    .contains(super::super::types::BufferStateFlags::STORAGE)
                    && b.bindless_index == Some(index) =>
            {
                return b.element_stride;
            }
            _ => {}
        }
    }
    None
}

pub(in super::super) fn collect_slots_from_raw_bind(
    indices: &[u32],
    categories: &[Option<crate::types::ResourceCategory>],
) -> Vec<SlotKey> {
    let mut slots = Vec::new();
    for (i, &idx) in indices.iter().enumerate() {
        if let Some(Some(cat)) = categories.get(i) {
            slots.push(slot_key_from_category(*cat, idx));
        }
    }
    slots
}

pub(in super::super) fn collect_slot_keys_from_gpu_commands(
    commands: &[GpuCommand],
    compute_pipelines: &SharedComputePipelineTable,
    rt_pipelines: &super::super::types::SharedRayTracingPipelineTable,
    _buffers: &SharedBufferTable,
) -> Vec<SlotKey> {
    let mut current_pipeline = None;
    let mut current_rt = None;
    let mut slots = Vec::new();
    let compute_read = compute_pipelines.read_unpoisoned();
    let rt_read = rt_pipelines.read_unpoisoned();
    for cmd in commands {
        match cmd {
            GpuCommand::SetPipeline(p) => {
                current_pipeline = Some(*p);
                current_rt = None;
            }
            GpuCommand::SetRayTracingPipeline(p) => {
                current_rt = Some(*p);
                current_pipeline = None;
            }
            GpuCommand::BindResourcesRaw { indices, .. } => {
                if let Some(h) = current_pipeline {
                    if let Some(p) = compute_read.entries.get(&h) {
                        slots.extend(collect_slots_from_raw_bind(
                            indices,
                            &p.push_constant_categories,
                        ));
                    }
                } else if let Some(h) = current_rt
                    && let Some(p) = rt_read.entries.get(&h)
                {
                    slots.extend(collect_slots_from_raw_bind(
                        indices,
                        &p.push_constant_categories,
                    ));
                }
            }
            _ => {}
        }
    }
    drop(rt_read);
    slots
}

pub(in super::super) fn collect_slot_keys_from_graph_commands(
    commands: &[GraphCommand],
    compute_pipelines: &SharedComputePipelineTable,
    rt_pipelines: &super::super::types::SharedRayTracingPipelineTable,
    pipelines: &SharedPipelineTable,
    buffers: &SharedBufferTable,
) -> Vec<SlotKey> {
    let mut slots = Vec::new();
    let mut current_compute_pipeline = None;
    let mut current_rt_pipeline = None;
    let mut current_render_pipeline = None;
    let compute_read = compute_pipelines.read_unpoisoned();
    let rt_read = rt_pipelines.read_unpoisoned();
    let pipelines_read = pipelines.read_unpoisoned();
    let buffers_read = buffers.read_unpoisoned();
    for gc in commands {
        match gc {
            GraphCommand::Compute(cmd) => match cmd {
                GpuCommand::SetPipeline(p) => {
                    current_compute_pipeline = Some(*p);
                    current_rt_pipeline = None;
                }
                GpuCommand::SetRayTracingPipeline(p) => {
                    current_rt_pipeline = Some(*p);
                    current_compute_pipeline = None;
                }
                GpuCommand::BindResourcesRaw { indices, .. } => {
                    if let Some(h) = current_compute_pipeline {
                        if let Some(p) = compute_read.entries.get(&h) {
                            slots.extend(collect_slots_from_raw_bind(
                                indices,
                                &p.push_constant_categories,
                            ));
                        }
                    } else if let Some(h) = current_rt_pipeline
                        && let Some(p) = rt_read.entries.get(&h)
                    {
                        slots.extend(collect_slots_from_raw_bind(
                            indices,
                            &p.push_constant_categories,
                        ));
                    }
                }
                _ => {}
            },
            GraphCommand::Render {
                commands: render_cmds,
                ..
            } => {
                for rc in render_cmds {
                    match rc {
                        RenderCommand::SetPipeline(p) | RenderCommand::SetMeshPipeline(p) => {
                            current_render_pipeline = Some(*p);
                        }
                        RenderCommand::BindResources {
                            buffers: buf_handles,
                        } => {
                            for h in buf_handles {
                                if let Some(idx) =
                                    buffers_read.entries.get(h).and_then(|b| b.bindless_index)
                                {
                                    slots.push(SlotKey::StorageBuffer(idx));
                                }
                            }
                        }
                        RenderCommand::BindResourcesRaw { indices, .. } => {
                            if let Some(h) = current_render_pipeline
                                && let Some(p) = pipelines_read.entries.get(&h)
                            {
                                slots.extend(collect_slots_from_raw_bind(
                                    indices,
                                    &p.push_constant_categories,
                                ));
                            }
                        }
                        RenderCommand::BindResourcesTyped { handles } => {
                            for h in handles {
                                slots.push(slot_key_from_category(h.category(), h.index()));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    drop(rt_read);
    slots
}

/// Merges same-resource entries (union of both sides), preserving first-occurrence order.
pub(in super::super) fn dedupe_resource_barriers(
    barriers: &[ResourceBarrier],
) -> Vec<ResourceBarrier> {
    let mut merged: Vec<ResourceBarrier> = Vec::with_capacity(barriers.len());
    for barrier in barriers {
        if let Some(held) = merged
            .iter_mut()
            .find(|held| held.resource == barrier.resource)
        {
            held.before = held.before.union(barrier.before);
            held.after = held.after.union(barrier.after);
        } else {
            merged.push(*barrier);
        }
    }
    merged
}
