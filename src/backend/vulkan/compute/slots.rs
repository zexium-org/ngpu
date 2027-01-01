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

const ALL_CATEGORIES: [crate::types::ResourceCategory; 6] = [
    crate::types::ResourceCategory::Scattered,
    crate::types::ResourceCategory::Broadcast,
    crate::types::ResourceCategory::Texture,
    crate::types::ResourceCategory::StorageImage,
    crate::types::ResourceCategory::Sampler,
    crate::types::ResourceCategory::Accel,
];

/// Unknown category: record every category at this index. Over-recording
/// only delays slot reuse; under-recording recycles a live slot. Indices at
/// or beyond the heap size cannot name a live slot and are skipped, so
/// arbitrary user words do not leak `slot_last_seen` entries.
fn push_all_categories(slots: &mut Vec<SlotKey>, capacity: u32, index: u32) {
    if index >= capacity {
        return;
    }
    slots.extend(
        ALL_CATEGORIES
            .iter()
            .map(|cat| slot_key_from_category(*cat, index)),
    );
}

fn push_categorized(
    slots: &mut Vec<SlotKey>,
    capacity: u32,
    cat: crate::types::ResourceCategory,
    index: u32,
) {
    if index < capacity {
        slots.push(slot_key_from_category(cat, index));
    }
}

pub(in super::super) fn collect_slots_from_raw_bind(
    capacity: u32,
    indices: &[u32],
    categories: &[Option<crate::types::ResourceCategory>],
) -> Vec<SlotKey> {
    let mut slots = Vec::new();
    for (i, &idx) in indices.iter().enumerate() {
        match categories.get(i) {
            Some(Some(cat)) => push_categorized(&mut slots, capacity, *cat, idx),
            _ => push_all_categories(&mut slots, capacity, idx),
        }
    }
    slots
}

/// The shader may read position `i` under a different category than the
/// handle's own; record that category too (all categories when unknown).
fn push_pipeline_category(
    slots: &mut Vec<SlotKey>,
    capacity: u32,
    categories: Option<&[Option<crate::types::ResourceCategory>]>,
    i: usize,
    index: u32,
) {
    match categories.and_then(|cats| cats.get(i)) {
        Some(Some(cat)) => push_categorized(slots, capacity, *cat, index),
        _ => push_all_categories(slots, capacity, index),
    }
}

/// `user` words carry no category metadata; over-record every category.
fn collect_slots_from_user_words(slots: &mut Vec<SlotKey>, capacity: u32, user: &[u32]) {
    // Only the first MAX_USER_SLOTS words are pushed.
    for &word in user.iter().take(crate::backend::shared::MAX_USER_SLOTS) {
        push_all_categories(slots, capacity, word);
    }
}

/// `DispatchBatch` user words may carry bindless ids with no category
/// metadata; over-record every category for each word.
fn collect_slots_from_dispatch_batch(
    slots: &mut Vec<SlotKey>,
    capacity: u32,
    arg_data: &[u8],
    count: u32,
) {
    let stride = crate::backend::shared::DISPATCH_BATCH_STRIDE;
    for entry in arg_data.chunks(stride).take(count as usize) {
        for word in entry
            .as_chunks::<4>()
            .0
            .iter()
            .take(crate::backend::shared::MAX_USER_SLOTS)
        {
            push_all_categories(slots, capacity, u32::from_ne_bytes(*word));
        }
    }
}

pub(in super::super) fn collect_slot_keys_from_gpu_commands(
    capacity: u32,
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
            GpuCommand::BindResourcesRaw { indices, user, .. } => {
                let categories = current_pipeline
                    .and_then(|h| compute_read.entries.get(&h))
                    .map(|p| p.push_constant_categories.as_slice())
                    .or_else(|| {
                        current_rt
                            .and_then(|h| rt_read.entries.get(&h))
                            .map(|p| p.push_constant_categories.as_slice())
                    })
                    .unwrap_or(&[]);
                slots.extend(collect_slots_from_raw_bind(capacity, indices, categories));
                collect_slots_from_user_words(&mut slots, capacity, user);
            }
            GpuCommand::DispatchBatch {
                arg_data, count, ..
            } => collect_slots_from_dispatch_batch(&mut slots, capacity, arg_data, *count),
            _ => {}
        }
    }
    drop(rt_read);
    dedupe_slots(&mut slots);
    slots
}

fn collect_bound_buffer_slots(
    slots: &mut Vec<SlotKey>,
    capacity: u32,
    buf_handles: &[BufferHandle],
    buffers: &HashMap<BufferHandle, BufferState>,
    categories: Option<&[Option<crate::types::ResourceCategory>]>,
) {
    for (i, h) in buf_handles.iter().enumerate() {
        if let Some(b) = buffers.get(h)
            && let Some(idx) = b.bindless_index
        {
            let cat = if b
                .state
                .contains(super::super::types::BufferStateFlags::STORAGE)
            {
                crate::types::ResourceCategory::Scattered
            } else {
                crate::types::ResourceCategory::Broadcast
            };
            push_categorized(slots, capacity, cat, idx);
            push_pipeline_category(slots, capacity, categories, i, idx);
        }
    }
}

pub(in super::super) fn collect_slot_keys_from_graph_commands(
    capacity: u32,
    commands: &[GraphCommand],
    compute_pipelines: &SharedComputePipelineTable,
    rt_pipelines: &super::super::types::SharedRayTracingPipelineTable,
    pipelines: &SharedPipelineTable,
    buffers: &SharedBufferTable,
) -> Vec<SlotKey> {
    let mut slots = Vec::new();
    let mut current_compute_pipeline = None;
    let mut current_rt_pipeline = None;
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
                GpuCommand::BindResourcesRaw { indices, user, .. } => {
                    let categories = current_compute_pipeline
                        .and_then(|h| compute_read.entries.get(&h))
                        .map(|p| p.push_constant_categories.as_slice())
                        .or_else(|| {
                            current_rt_pipeline
                                .and_then(|h| rt_read.entries.get(&h))
                                .map(|p| p.push_constant_categories.as_slice())
                        })
                        .unwrap_or(&[]);
                    slots.extend(collect_slots_from_raw_bind(capacity, indices, categories));
                    collect_slots_from_user_words(&mut slots, capacity, user);
                }
                GpuCommand::DispatchBatch {
                    arg_data, count, ..
                } => collect_slots_from_dispatch_batch(&mut slots, capacity, arg_data, *count),
                _ => {}
            },
            GraphCommand::Render {
                commands: render_cmds,
                ..
            } => {
                // Recorder starts each pass with no pipeline bound.
                let mut current_render_pipeline = None;
                for rc in render_cmds {
                    match rc {
                        RenderCommand::SetPipeline(p) | RenderCommand::SetMeshPipeline(p) => {
                            current_render_pipeline = Some(*p);
                        }
                        RenderCommand::BindResources {
                            buffers: buf_handles,
                        } => collect_bound_buffer_slots(
                            &mut slots,
                            capacity,
                            buf_handles,
                            &buffers_read.entries,
                            current_render_pipeline
                                .and_then(|p| pipelines_read.entries.get(&p))
                                .map(|p| p.push_constant_categories.as_slice()),
                        ),
                        RenderCommand::BindResourcesRaw { indices, user, .. } => {
                            let categories = current_render_pipeline
                                .and_then(|h| pipelines_read.entries.get(&h))
                                .map_or(&[][..], |p| p.push_constant_categories.as_slice());
                            slots
                                .extend(collect_slots_from_raw_bind(capacity, indices, categories));
                            collect_slots_from_user_words(&mut slots, capacity, user);
                        }
                        RenderCommand::BindResourcesTyped { handles } => {
                            for (i, h) in handles.iter().enumerate() {
                                push_categorized(&mut slots, capacity, h.category(), h.index());
                                push_pipeline_category(
                                    &mut slots,
                                    capacity,
                                    current_render_pipeline
                                        .and_then(|p| pipelines_read.entries.get(&p))
                                        .map(|p| p.push_constant_categories.as_slice()),
                                    i,
                                    h.index(),
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    drop(buffers_read);
    drop(pipelines_read);
    drop(rt_read);
    drop(compute_read);
    dedupe_slots(&mut slots);
    slots
}

fn dedupe_slots(slots: &mut Vec<SlotKey>) {
    slots.sort_unstable();
    slots.dedup();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_category_over_records_all_categories() {
        let slots = collect_slots_from_raw_bind(16, &[7], &[None]);
        assert_eq!(slots.len(), 6);
        assert!(slots.contains(&SlotKey::Sampler(7)));
        assert!(slots.contains(&SlotKey::Accel(7)));
    }

    #[test]
    fn missing_categories_over_record_and_out_of_range_is_skipped() {
        let slots = collect_slots_from_raw_bind(16, &[3, u32::MAX], &[]);
        assert_eq!(slots.len(), 6);
        assert!(
            slots
                .iter()
                .all(|s| !matches!(s, SlotKey::Sampler(u32::MAX)))
        );
    }

    #[test]
    fn dispatch_batch_user_words_over_record() {
        let stride = crate::backend::shared::DISPATCH_BATCH_STRIDE;
        let mut arg_data = vec![0u8; stride];
        arg_data[0..4].copy_from_slice(&9u32.to_ne_bytes());
        let mut slots = Vec::new();
        collect_slots_from_dispatch_batch(&mut slots, 16, &arg_data, 1);
        assert!(slots.contains(&SlotKey::StorageBuffer(9)));
        assert!(slots.contains(&SlotKey::Sampler(9)));
    }
}
