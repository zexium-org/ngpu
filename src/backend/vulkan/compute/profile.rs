use super::{
    Arc, CheckedAt, Context, DispatchGpuNs, GpuCommand, GraphCommand, LogicalDevice, MutexExt,
    Result, SemaphoreSignal, TimelineValue, VulkanSubmitView, f64_from_u64, gpu_profiler, sat_u32,
    sat_u64_from_f64, sys,
};

#[derive(Debug)]
pub(in super::super) struct VulkanGpuProfilePool {
    pub(super) pool: sys::QueryPool,
    pub(super) query_count: u32,
    pub(super) dispatch_labels: Vec<Option<std::sync::Arc<str>>>,
    pub(super) period_ns: f32,
    pub(super) valid_bits: u32,
}

pub(in super::super) fn push_profile_slots(
    labels: &mut Vec<Option<std::sync::Arc<str>>>,
    label: Option<&std::sync::Arc<str>>,
    n: u32,
) {
    for _ in 0..n {
        labels.push(label.cloned());
    }
}

pub(in super::super) fn collect_dispatch_labels_compute(
    commands: &[GpuCommand],
) -> (usize, Vec<Option<std::sync::Arc<str>>>) {
    let mut labels = Vec::new();
    for c in commands {
        match c {
            GpuCommand::Dispatch { label, .. } | GpuCommand::DispatchIndirect { label, .. } => {
                push_profile_slots(&mut labels, label.as_ref(), 1);
            }
            GpuCommand::DispatchBatch { label, count, .. } => {
                push_profile_slots(&mut labels, label.as_ref(), *count);
            }
            _ => {}
        }
    }
    let n = labels.len();
    (n, labels)
}

pub(in super::super) fn collect_dispatch_labels_graph(
    commands: &[GraphCommand],
) -> (usize, Vec<Option<std::sync::Arc<str>>>) {
    let mut labels = Vec::new();
    for gc in commands {
        if let GraphCommand::Compute(cmd) = gc {
            match cmd {
                GpuCommand::Dispatch { label, .. } | GpuCommand::DispatchIndirect { label, .. } => {
                    push_profile_slots(&mut labels, label.as_ref(), 1);
                }
                GpuCommand::DispatchBatch { label, count, .. } => {
                    push_profile_slots(&mut labels, label.as_ref(), *count);
                }
                _ => {}
            }
        }
    }
    let n = labels.len();
    (n, labels)
}

pub(in super::super) unsafe fn create_vulkan_gpu_profile_pool(
    ld: &LogicalDevice,
    defer_present: bool,
    dispatch_count: usize,
    dispatch_labels: Vec<Option<std::sync::Arc<str>>>,
) -> Result<Option<VulkanGpuProfilePool>> {
    unsafe {
        if defer_present
            || !gpu_profiler::gpu_profile_enabled()
            || !ld.vk_timestamp_compute_and_graphics
        {
            return Ok(None);
        }
        debug_assert_eq!(dispatch_labels.len(), dispatch_count);
        let query_count = 2u32.saturating_add((sat_u32(dispatch_count)).saturating_mul(2));
        let pool = ld
            .device
            .create_query_pool(&sys::vk_struct!(sys::VkQueryPoolCreateInfo {
                queryType: sys::VkQueryType::QUERY_TYPE_TIMESTAMP,
                queryCount: query_count
            }))?;
        Ok(Some(VulkanGpuProfilePool {
            pool,
            query_count,
            dispatch_labels,
            period_ns: ld.vk_timestamp_period_ns,
            valid_bits: 64,
        }))
    }
}

pub(in super::super) fn vulkan_decode_duration_ns(
    start: u64,
    end: u64,
    valid_bits: u32,
    period_ns: f32,
) -> u64 {
    let mask = if valid_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << valid_bits) - 1
    };
    let a = start & mask;
    let b = end & mask;
    let delta = b.wrapping_sub(a);
    sat_u64_from_f64(f64_from_u64(delta) * f64::from(period_ns))
}

pub(in super::super) unsafe fn vulkan_readback_gpu_profile(
    device: &sys::Device,
    signal_value: TimelineValue,
    profile: &VulkanGpuProfilePool,
) -> Result<()> {
    unsafe {
        let mut raw = vec![0u64; profile.query_count as usize];
        if let Err(e) = device.get_query_pool_results(
            profile.pool,
            0,
            &mut raw,
            sys::QueryResult::WAIT | sys::QueryResult::TYPE_64,
        ) {
            device.destroy_query_pool(profile.pool);
            return Err(anyhow::anyhow!("get_query_pool_results: {e:?}"));
        }

        let cb_ns = vulkan_decode_duration_ns(
            *raw.at(0)?,
            *raw.at(1)?,
            profile.valid_bits,
            profile.period_ns,
        );
        gpu_profiler::log_cb_timing("vulkan", signal_value, f64_from_u64(cb_ns) / 1_000_000.0);

        let n = profile.dispatch_labels.len();
        if n > 0 {
            let mut dispatches = Vec::with_capacity(n);
            for i in 0..n {
                let si = 2 + 2 * i;
                let ns = vulkan_decode_duration_ns(
                    *raw.at(si)?,
                    *raw.at(si + 1)?,
                    profile.valid_bits,
                    profile.period_ns,
                );
                let label = profile
                    .dispatch_labels
                    .at(i)?
                    .clone()
                    .unwrap_or_else(|| std::sync::Arc::from("dispatch"));
                dispatches.push(DispatchGpuNs { label, gpu_ns: ns });
            }
            gpu_profiler::log_dispatch_timings("vulkan", signal_value, &dispatches);
        }

        device.destroy_query_pool(profile.pool);
        Ok(())
    }
}

#[expect(clippy::too_many_arguments)]
pub(in super::super) fn enqueue_vulkan_compute_with_housekeeping(
    scope: &super::super::submit_session::VulkanSubmitScope<'_>,
    device_handle: super::super::DeviceHandle,
    queue: sys::Queue,
    queue_lock: Arc<std::sync::Mutex<()>>,
    timeline_sem: sys::Semaphore,
    signal_value: crate::timeline::TimelineValue,
    signals: Vec<SemaphoreSignal>,
    cmd: Option<sys::CommandBuffer>,
    sync: Option<&crate::backend::SubmitSync>,
    belt_session: super::super::staging::BeltSession,
    texture_staging_entries: Vec<super::super::staging::TextureStagingEntry>,
    gpu_profile: Option<super::super::pending_submit::VulkanGpuProfileWork>,
    layout_journal: super::super::types::LayoutJournal,
) -> Result<()> {
    let view = &scope.view;
    let ld = view
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let completed = scope.completed_timeline_value();
    super::super::pending_submit::vulkan_drain_context_deletion_up_to(
        ld,
        view.contexts,
        device_handle,
        &scope.sc,
        completed,
    );
    {
        let mut sc_guard = scope.sc.lock_unpoisoned();
        super::super::pending_submit::vulkan_drain_pending_gpu_profiles_up_to(
            ld,
            &mut sc_guard,
            completed,
        );
    }
    let after = scope
        .sc
        .lock_unpoisoned()
        .last_queue_submit
        .replace((queue, signal_value))
        .filter(|&(previous, _)| previous != queue)
        .map(|(_, value)| (timeline_sem, value));
    if let Err(e) = super::super::pending_submit::enqueue_vulkan_submit(
        ld,
        view.contexts,
        view.buffers,
        queue,
        queue_lock,
        timeline_sem,
        signal_value,
        signals,
        cmd,
        sync,
        after,
        layout_journal,
    ) {
        // Not submitted (or dropped with its value retired): no GPU work
        // reads the session's chunks. Texture staging is released against
        // the retired value so the pool reclaims it instead of leaking.
        {
            let mut sc_guard = scope.sc.lock_unpoisoned();
            sc_guard.staging_belt.release_session(belt_session, ld);
            if !texture_staging_entries.is_empty() {
                sc_guard
                    .texture_staging_pool
                    .release(signal_value, texture_staging_entries);
            }
        }
        if let Some(prof) = gpu_profile {
            unsafe {
                ld.device.destroy_query_pool(prof.prof.pool);
            }
        }
        return Err(e);
    }
    if let Some(prof) = gpu_profile {
        scope
            .sc
            .lock_unpoisoned()
            .pending_gpu_profiles
            .push((signal_value, prof));
    }
    super::super::pending_submit::vulkan_finish_staging_after_enqueue(
        &scope.sc,
        signal_value,
        belt_session,
        texture_staging_entries,
    );
    Ok(())
}

/// Reaps signaled fences. Without this, submits whose timeline value is never
/// waited on leak a fence and command buffer each, until the pools grow enough
/// to lose the device.
pub(in super::super) fn reap_signaled_fences(view: &VulkanSubmitView<'_>) {
    let signaled: Vec<u64> = {
        let pool = view.compute_fence_pool.lock_unpoisoned();
        pool.iter()
            .filter_map(|(token, (device_handle, fence, _))| {
                let logical_device = view.devices.get(device_handle)?;
                let signaled =
                    unsafe { logical_device.device.get_fence_status(*fence) }.unwrap_or(false);
                if signaled { Some(*token) } else { None }
            })
            .collect()
    };

    let mut pool = view.compute_fence_pool.lock_unpoisoned();
    for token in signaled {
        if let Some((device_handle, fence, cmd_buf)) = pool.remove(&token)
            && let Some(logical_device) = view.devices.get(&device_handle)
        {
            if let Some(cb) = cmd_buf {
                logical_device.free_device_cmd_buffers_now(&[cb]);
            }
            unsafe {
                logical_device.device.destroy_fence(fence);
            }
        }
    }
}
