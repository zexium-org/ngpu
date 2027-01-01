use super::{
    Arc, AtomicU64, BufferFlags, BufferKind, Context, MTLCommandBuffer, MTLDevice, MetalState,
    MutexExt, OnceLock, Ordering, ResourceCategory, Result, SubmitSync, apply_cpu_epoch_waits, mtl,
};

/// Resolve waits/deferred writes at enqueue: Metal binds owned `MTLBuffer`s here,
/// so a later reallocation still writes the old allocation the command buffer
/// was recorded against (DX12 re-resolves at execute time).
pub(in super::super) fn resolve_host_sidecar(
    state: &MetalState,
    sync: Option<&SubmitSync>,
) -> Result<super::super::pending_submit::MetalHostSidecar> {
    let Some(s) = sync else {
        return Ok(super::super::pending_submit::MetalHostSidecar {
            host_observed: Vec::new(),
            deferred_writes: Vec::new(),
        });
    };
    let mut host_observed = Vec::with_capacity(s.host_observed_waits.len());
    for epoch in &s.host_observed_waits {
        let (waiter, producer_device) = {
            let sc = state
                .contexts
                .map
                .get(&epoch.context)
                .with_context(|| {
                    format!(
                        "host-observed wait: unknown producer context {:?}",
                        epoch.context
                    )
                })?
                .lock_unpoisoned();
            (sc.timeline_waiter.clone(), sc.device)
        };
        let producer_ld = state
            .devices
            .logical
            .get(&producer_device)
            .with_context(|| {
                format!("host-observed wait: producer device {producer_device} is gone")
            })?
            .clone();
        host_observed.push((waiter, epoch.value, producer_ld));
    }
    let mut deferred_writes = Vec::with_capacity(s.deferred_host_writes.len());
    for w in &s.deferred_host_writes {
        let buffer_state =
            state.resources.buffers.get(&w.buffer).with_context(|| {
                format!("deferred host write: invalid buffer handle {}", w.buffer)
            })?;
        if !buffer_state.flags.contains(BufferFlags::CPU_WRITABLE) {
            anyhow::bail!(
                "deferred host write requires CPU_WRITABLE buffer (handle={})",
                w.buffer
            );
        }
        let end = w.offset.checked_add(w.data.len() as u64).ok_or_else(|| {
            anyhow::anyhow!(
                "deferred host write: offset+len overflow (handle={}, offset={}, len={})",
                w.buffer,
                w.offset,
                w.data.len()
            )
        })?;
        if end > buffer_state.size {
            anyhow::bail!(
                "deferred host write exceeds logical buffer size (handle={}, offset={}, len={}, size={})",
                w.buffer,
                w.offset,
                w.data.len(),
                buffer_state.size
            );
        }
        deferred_writes.push(super::super::pending_submit::MetalDeferredHostWrite {
            buffer: buffer_state.buffer.clone(),
            offset: w.offset,
            logical_size: buffer_state.size,
            data: Arc::clone(&w.data),
        });
    }
    Ok(super::super::pending_submit::MetalHostSidecar {
        host_observed,
        deferred_writes,
    })
}

pub(in super::super) fn encode_wait_for_epochs(
    state: &MetalState,
    command_buffer: &mtl::CommandBufferRef,
    sync: Option<&SubmitSync>,
) -> Result<()> {
    apply_cpu_epoch_waits(state, sync)?;
    let Some(s) = sync else {
        return Ok(());
    };
    for epoch in &s.waits {
        let producer_event = state
            .contexts
            .map
            .get(&epoch.context)
            .with_context(|| {
                format!(
                    "cross-submit wait: unknown producer context {:?}",
                    epoch.context
                )
            })?
            .lock_unpoisoned()
            .timeline_event
            .clone();
        command_buffer.encodeWaitForEvent_value(producer_event.as_ref(), epoch.value);
    }
    Ok(())
}

pub(in super::super) fn buffer_stride_for_arg_index(
    state: &MetalState,
    index: u32,
    cat: ResourceCategory,
) -> Option<u32> {
    let expected_kind = match cat {
        ResourceCategory::Scattered => BufferKind::Scattered,
        ResourceCategory::Broadcast => BufferKind::Broadcast,
        _ => return None,
    };
    state
        .resources
        .buffers
        .values()
        .find(|b| b.arg_buffer_index == index && b.access == expected_kind)
        .and_then(|b| b.element_stride)
}

pub(in super::super) static MEM_DIAG_COUNTER: AtomicU64 = AtomicU64::new(0);

/// `NGPU_MEM_CADENCE`, read once; default 60.
pub(in super::super) fn mem_diag_cadence() -> u64 {
    static CADENCE: OnceLock<u64> = OnceLock::new();
    *CADENCE.get_or_init(|| {
        std::env::var("NGPU_MEM_CADENCE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60)
    })
}

pub(in super::super) fn maybe_log_mem_diag(ld: &super::super::types::LogicalDevice) {
    if tracing::enabled!(target: "ngpu::diag::mem", tracing::Level::INFO) {
        let n = MEM_DIAG_COUNTER.fetch_add(1, Ordering::Relaxed);
        if n.is_multiple_of(mem_diag_cadence()) {
            let mib = mtl::u64_from_ns(ld.device.currentAllocatedSize()) / (1024 * 1024);
            let ha = ld.heap_allocator.lock_unpoisoned();
            let heap_primary_mib = ha.primary_size() / (1024 * 1024);
            let heap_overflow = ha.overflow_count();
            let heap_hwm_mib = ha.high_water_mark() / (1024 * 1024);
            drop(ha);
            tracing::info!(
                target: "ngpu::diag::mem",
                metal_current_allocated_mib = mib,
                heap_primary_mib,
                heap_overflow,
                heap_hwm_mib,
                "metal-alloc"
            );
        }
    }
}
