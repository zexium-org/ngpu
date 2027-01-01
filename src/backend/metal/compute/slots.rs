use super::{
    Arc, Borrow, ComputePipelineHandle, Context, GpuCommand, GraphCommand, MetalSlotKey,
    MetalState, MutexExt, RenderCommand, ResourceCategory, Result, SubmitSync,
};

/// CPU-mapped `WriteBuffer` fast paths need GPU work later in the same command
/// buffer; upload-only submissions must take the blit path to be observed.
pub(in super::super) fn submission_has_gpu_encoder_work<C: Borrow<GpuCommand>>(
    commands: &[C],
) -> bool {
    commands.iter().any(|c| {
        !matches!(
            c.borrow(),
            GpuCommand::WriteBuffer { .. }
                | GpuCommand::FrameTableStaging { .. }
                | GpuCommand::ResourceBarrier(_)
                | GpuCommand::DeclaredUses(_)
        )
    })
}

pub(in super::super) const fn metal_slot_key_from_category(
    cat: ResourceCategory,
    index: u32,
) -> MetalSlotKey {
    match cat {
        ResourceCategory::Scattered => MetalSlotKey::StorageBuffer(index),
        ResourceCategory::Broadcast => MetalSlotKey::UniformBuffer(index),
        ResourceCategory::Texture => MetalSlotKey::Texture(index),
        ResourceCategory::StorageImage => MetalSlotKey::StorageImage(index),
        ResourceCategory::Sampler => MetalSlotKey::Sampler(index),
        ResourceCategory::Accel => MetalSlotKey::Accel(index),
    }
}

const ALL_CATEGORIES: [ResourceCategory; 6] = [
    ResourceCategory::Scattered,
    ResourceCategory::Broadcast,
    ResourceCategory::Texture,
    ResourceCategory::StorageImage,
    ResourceCategory::Sampler,
    ResourceCategory::Accel,
];

/// Unknown category: record every category at this index. Over-recording
/// only delays slot reuse; under-recording recycles a live slot.
pub(in super::super) fn push_all_categories(slots: &mut Vec<MetalSlotKey>, index: u32) {
    slots.extend(
        ALL_CATEGORIES
            .iter()
            .map(|cat| metal_slot_key_from_category(*cat, index)),
    );
}

pub(in super::super) fn collect_metal_slots_from_raw_bind(
    indices: &[u32],
    categories: &[Option<ResourceCategory>],
) -> Vec<MetalSlotKey> {
    let mut slots = Vec::new();
    for (i, &idx) in indices.iter().enumerate() {
        match categories.get(i) {
            Some(Some(cat)) => slots.push(metal_slot_key_from_category(*cat, idx)),
            _ => push_all_categories(&mut slots, idx),
        }
    }
    slots
}

/// `DispatchBatch` user words may carry bindless ids with no category
/// metadata; over-record every category for each word.
pub(in super::super) fn collect_metal_slots_from_dispatch_batch(
    arg_data: &[u8],
    count: u32,
) -> Vec<MetalSlotKey> {
    let mut slots = Vec::new();
    let stride = crate::backend::shared::DISPATCH_BATCH_STRIDE;
    for entry in arg_data.chunks(stride).take(count as usize) {
        for word in entry
            .as_chunks::<4>()
            .0
            .iter()
            .take(crate::backend::shared::MAX_USER_SLOTS)
        {
            push_all_categories(&mut slots, u32::from_ne_bytes(*word));
        }
    }
    slots
}

pub(in super::super) fn collect_metal_slots_from_graph_commands(
    state: &MetalState,
    commands: &[GraphCommand],
) -> Vec<MetalSlotKey> {
    let mut slots = Vec::new();
    let mut current_compute_pipeline = None;
    let mut current_render_pipeline = None;
    for gc in commands {
        match gc {
            GraphCommand::Compute(cmd) => {
                collect_metal_slots_from_gpu_command(
                    state,
                    cmd,
                    &mut current_compute_pipeline,
                    &mut slots,
                );
            }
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
                                if let Some(buf) = state.resources.buffers.get(h) {
                                    slots.push(MetalSlotKey::from_buffer(
                                        buf.access,
                                        buf.arg_buffer_index,
                                    ));
                                }
                            }
                        }
                        RenderCommand::BindResourcesRaw { indices, .. } => {
                            match current_render_pipeline
                                .and_then(|h| state.resources.pipelines.get(&h))
                            {
                                Some(p) => slots.extend(collect_metal_slots_from_raw_bind(
                                    indices,
                                    &p.push_constant_categories,
                                )),
                                None => {
                                    for &idx in indices {
                                        push_all_categories(&mut slots, idx);
                                    }
                                }
                            }
                        }
                        RenderCommand::BindResourcesTyped { handles } => {
                            for h in handles {
                                slots.push(metal_slot_key_from_category(h.category(), h.index()));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    slots
}

pub(in super::super) fn graph_slot_set(
    state: &MetalState,
    commands: &[GraphCommand],
) -> Arc<[MetalSlotKey]> {
    let mut slots = collect_metal_slots_from_graph_commands(state, commands);
    slots.sort_unstable();
    slots.dedup();
    slots.into()
}

pub(in super::super) fn collect_metal_slots_from_gpu_commands(
    state: &MetalState,
    commands: &[GpuCommand],
) -> Vec<MetalSlotKey> {
    let mut slots = Vec::new();
    let mut current_pipeline = None;
    for cmd in commands {
        collect_metal_slots_from_gpu_command(state, cmd, &mut current_pipeline, &mut slots);
    }
    slots
}

pub(in super::super) fn collect_metal_slots_from_gpu_command(
    state: &MetalState,
    cmd: &GpuCommand,
    current_pipeline: &mut Option<ComputePipelineHandle>,
    slots: &mut Vec<MetalSlotKey>,
) {
    match cmd {
        GpuCommand::SetPipeline(p) => *current_pipeline = Some(*p),
        GpuCommand::BindResourcesRaw { indices, .. } => {
            match current_pipeline.and_then(|h| state.resources.compute_pipelines.get(&h)) {
                Some(p) => slots.extend(collect_metal_slots_from_raw_bind(
                    indices,
                    &p.push_constant_categories,
                )),
                None => {
                    for &idx in indices {
                        push_all_categories(slots, idx);
                    }
                }
            }
        }
        GpuCommand::DispatchBatch {
            arg_data, count, ..
        } => {
            slots.extend(collect_metal_slots_from_dispatch_batch(arg_data, *count));
        }
        _ => {}
    }
}

pub(in super::super) fn apply_cpu_epoch_waits(
    state: &MetalState,
    sync: Option<&SubmitSync>,
) -> Result<()> {
    let Some(s) = sync else {
        return Ok(());
    };
    if s.cpu_waits.is_empty() {
        return Ok(());
    }
    for epoch in &s.cpu_waits {
        let (waiter, producer_device) = {
            let sc = state
                .contexts
                .map
                .get(&epoch.context)
                .with_context(|| {
                    format!(
                        "cross-submit cpu wait: unknown producer context {:?}",
                        epoch.context
                    )
                })?
                .lock_unpoisoned();
            (sc.timeline_waiter.clone(), sc.device)
        };
        // The producer device's latch is what aborts this wait: an
        // errored producer signals its waiter, and a lost producer
        // must not hang the consumer. No total cap.
        let ld = state
            .devices
            .logical
            .get(&producer_device)
            .with_context(|| {
                format!("cross-submit cpu wait: producer device {producer_device} is gone")
            })?;
        super::super::types::wait_until_sliced(&waiter, epoch.value, ld).with_context(|| {
            format!(
                "cross-submit cpu wait for context {:?} value {}",
                epoch.context, epoch.value
            )
        })?;
    }
    Ok(())
}
