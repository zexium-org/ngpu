use super::enqueue::{begin_command_buffer, enqueue_compute_submission};
use super::profile::{
    collect_dispatch_labels_compute, create_vulkan_gpu_profile_pool,
    enqueue_vulkan_compute_with_housekeeping,
};
use super::recorder::GpuCommandRecorder;
use super::submit_helpers::{
    build_submit_signals, context_queue_target, record_last_submitted, register_submit_timeline,
};
use super::upload_staging::{StagedUploads, reclaim_upload_staging};
use super::{
    CheckedAt, ComputePipelineHandle, ComputePipelineState, Context, DeviceHandle, GpuCommand,
    HashMap, MutexExt, Result, RwLockExt, SharedComputePipelineTable, SubmitSync, TimelineValue,
    VulkanSubmitScope, allocate_timeline_value, sys, tracy_zone,
};

pub(in super::super) fn create(
    devices: &HashMap<DeviceHandle, super::super::types::SharedLogicalDevice>,
    compute_pipelines: &SharedComputePipelineTable,
    device_handle: DeviceHandle,
    cs_module: sys::ShaderModule,
    shader_debug_name: String,
) -> Result<ComputePipelineHandle> {
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let pipeline_layout = logical_device
        .bindless_pipeline_layout
        .context("Bindless pipeline layout required")?;
    let owns_layout = false;

    let cs_stage = sys::vk_struct!(sys::VkPipelineShaderStageCreateInfo {
        stage: sys::ShaderStage::COMPUTE.bits(),
        module: cs_module.raw(),
        pName: (c"main").as_ptr()
    });

    let mut robustness = sys::vk_struct!(sys::VkPipelineRobustnessCreateInfo {
        storageBuffers: sys::VkPipelineRobustnessBufferBehavior::PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
        uniformBuffers: sys::VkPipelineRobustnessBufferBehavior::PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
        images: sys::VkPipelineRobustnessImageBehavior::PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2
    });

    let pipeline_info = sys::chain!(sys::vk_struct!(sys::VkComputePipelineCreateInfo {
        stage: cs_stage,
        layout: pipeline_layout.raw()
    }));
    let pipeline_info = pipeline_info.push(&mut robustness);

    let _st =
        crate::shader_timing::scope("vk.create_compute_pipelines", shader_debug_name.as_str());
    let pipelines = unsafe {
        logical_device
            .device
            .create_compute_pipelines(logical_device.pipeline_cache, &[*pipeline_info])
    }
    .map_err(|(_, e)| anyhow::anyhow!("Failed to create compute pipeline: {e:?}"))?;

    let handle = compute_pipelines.write_unpoisoned().alloc_handle();

    compute_pipelines.write_unpoisoned().entries.insert(
        handle,
        ComputePipelineState {
            device_handle,
            pipeline: *pipelines.at(0)?,
            layout: pipeline_layout,
            owns_layout,
            parameter_block_layouts: Vec::new(),
            push_constant_categories: Vec::new(),
            binding_element_strides: Vec::new(),
            shader_debug_name,
        },
    );

    tracing::debug!("Created compute pipeline (handle={})", handle);
    Ok(handle)
}

pub(in super::super) fn destroy(
    devices: &HashMap<DeviceHandle, super::super::types::SharedLogicalDevice>,
    compute_pipelines: &SharedComputePipelineTable,
    pipeline_handle: ComputePipelineHandle,
) {
    if let Some(pipeline) = compute_pipelines
        .write_unpoisoned()
        .entries
        .remove(&pipeline_handle)
        && let Some(logical_device) = devices.get(&pipeline.device_handle)
    {
        unsafe {
            let _ = logical_device.synchronized_device_wait_idle();
            logical_device.device.destroy_pipeline(pipeline.pipeline);
            if pipeline.owns_layout {
                logical_device
                    .device
                    .destroy_pipeline_layout(pipeline.layout);
            }
        }
    }
}

pub(in super::super) fn submit_with_scope(
    scope: &VulkanSubmitScope<'_>,
    ctx: super::super::ContextHandle,
    commands: &[GpuCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    scope.assert_ctx(ctx);
    let view = &scope.view;
    let mut commands = commands.to_vec();
    crate::frame_table::lower_gpu_commands(&mut commands);
    let _tz = tracy_zone!("vk.submit");
    if commands.is_empty() {
        return submit_empty_compute(scope, ctx, sync);
    }
    let has_write_buffer = commands
        .iter()
        .any(|c| matches!(c, GpuCommand::WriteBuffer { .. }));
    let has_write_texture = commands.iter().any(|c| {
        matches!(
            c,
            GpuCommand::WriteTexture { .. } | GpuCommand::WriteTextureRegion { .. }
        )
    });
    let mut uploads = StagedUploads::default();
    let staged = (|| -> Result<()> {
        if has_write_buffer || has_write_texture {
            let _rz = tracy_zone!("vk.submit.belt_reclaim");
            reclaim_upload_staging(scope, has_write_buffer, has_write_texture)?;
        }
        for command in &commands {
            uploads.stage_write_buffer(scope, command)?;
            uploads.stage_texture_upload(scope, command)?;
        }
        Ok(())
    })();
    if let Err(e) = staged {
        uploads.release_belt_session(scope);
        return Err(e);
    }

    let recorded = (|| -> Result<_> {
        let (dispatch_count, dispatch_labels) = collect_dispatch_labels_compute(&commands);
        let vk_gpu_profile = unsafe {
            let ld = view
                .devices
                .get(&scope.device_handle)
                .context("Invalid device handle")?;
            create_vulkan_gpu_profile_pool(ld, false, dispatch_count, dispatch_labels)?
        };
        let cmd = begin_command_buffer(scope, false)?;
        let mut recorder =
            GpuCommandRecorder::for_compute(scope, cmd, vk_gpu_profile.as_ref(), &uploads)?;
        recorder.begin(sync);
        for command in &commands {
            recorder.record_gpu_command(command)?;
        }
        let finished = recorder.finish()?;
        Ok((finished, vk_gpu_profile))
    })();
    let (finished, vk_gpu_profile) = match recorded {
        Ok(parts) => parts,
        Err(e) => {
            uploads.release_belt_session(scope);
            return Err(e);
        }
    };
    enqueue_compute_submission(
        scope,
        ctx,
        sync,
        &commands,
        finished,
        uploads,
        vk_gpu_profile,
    )
}

pub(in super::super) fn submit_empty_compute(
    scope: &VulkanSubmitScope<'_>,
    ctx: super::super::ContextHandle,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let view = &scope.view;
    let device_handle = scope.device_handle;
    let ld = view
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let _order = ld.submit_order_lock.lock_unpoisoned();
    let signal_value = allocate_timeline_value(&ld.timeline_next);
    register_submit_timeline(ld, signal_value, false, ctx);
    let (queue, queue_lock) = context_queue_target(scope);
    let signals = match build_submit_signals(scope, false, signal_value) {
        Ok(signals) => signals,
        Err(e) => {
            let timeline_sem = scope.sc.lock_unpoisoned().timeline_semaphore;
            super::super::pending_submit::enqueue_retire(
                ld,
                queue,
                queue_lock,
                signal_value,
                Vec::new(),
                vec![super::SemaphoreSignal {
                    semaphore: timeline_sem,
                    value: signal_value,
                }],
            );
            return Err(e);
        }
    };
    let timeline_sem = scope.sc.lock_unpoisoned().timeline_semaphore;
    record_last_submitted(scope, false, signal_value);
    enqueue_vulkan_compute_with_housekeeping(
        scope,
        device_handle,
        queue,
        queue_lock,
        timeline_sem,
        signal_value,
        signals,
        None,
        sync,
        super::super::staging::BeltSession::new(),
        Vec::new(),
        None,
        super::super::types::LayoutJournal::new(),
    )?;
    Ok(signal_value)
}
