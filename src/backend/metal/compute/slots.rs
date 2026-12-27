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
) -> Option<MetalSlotKey> {
    match cat {
        ResourceCategory::Scattered => Some(MetalSlotKey::StorageBuffer(index)),
        ResourceCategory::Broadcast => Some(MetalSlotKey::UniformBuffer(index)),
        ResourceCategory::Texture => Some(MetalSlotKey::Texture(index)),
        ResourceCategory::StorageImage => Some(MetalSlotKey::StorageImage(index)),
        ResourceCategory::Sampler => None,
        ResourceCategory::Accel => Some(MetalSlotKey::Accel(index)),
    }
}

pub(in super::super) fn collect_metal_slots_from_raw_bind(
    indices: &[u32],
    categories: &[Option<ResourceCategory>],
) -> Vec<MetalSlotKey> {
    let mut slots = Vec::new();
    for (i, &idx) in indices.iter().enumerate() {
        if let Some(Some(cat)) = categories.get(i)
            && let Some(key) = metal_slot_key_from_category(*cat, idx)
        {
            slots.push(key);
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
                            if let Some(h) = current_render_pipeline
                                && let Some(p) = state.resources.pipelines.get(&h)
                            {
                                slots.extend(collect_metal_slots_from_raw_bind(
                                    indices,
                                    &p.push_constant_categories,
                                ));
                            }
                        }
                        RenderCommand::BindResourcesTyped { handles } => {
                            for h in handles {
                                if let Some(key) =
                                    metal_slot_key_from_category(h.category(), h.index())
                                {
                                    slots.push(key);
                                }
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
            if let Some(h) = *current_pipeline
                && let Some(p) = state.resources.compute_pipelines.get(&h)
            {
                slots.extend(collect_metal_slots_from_raw_bind(
                    indices,
                    &p.push_constant_categories,
                ));
            }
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
        let waiter = state
            .contexts
            .map
            .get(&epoch.context)
            .with_context(|| {
                format!(
                    "cross-submit cpu wait: unknown producer context {:?}",
                    epoch.context
                )
            })?
            .lock_unpoisoned()
            .timeline_waiter
            .clone();
        if !waiter.wait_until(epoch.value, std::time::Duration::from_secs(120)) {
            anyhow::bail!(
                "cross-submit cpu wait timed out waiting for context {:?} value {}",
                epoch.context,
                epoch.value
            );
        }
    }
    Ok(())
}
