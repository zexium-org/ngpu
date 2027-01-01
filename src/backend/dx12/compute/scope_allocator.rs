use super::{
    ComputeAllocatorSlot, ContextHandle, D3D12_BARRIER_LAYOUT, D3D12_COMMAND_LIST_TYPE_COMPUTE,
    D3D12_COMMAND_LIST_TYPE_DIRECT, Dx12State, Dx12SubmitScope, ID3D12CommandAllocator,
    ID3D12Fence, ID3D12GraphicsCommandList, Result, SubmitSync, record_state_from_backend,
    tracy_zone, types,
};
use crate::sync::MutexExt as _;
use crate::sync::RwLockExt as _;
use anyhow::Context as _;

/// Returns `(producer_fence, value)` pairs to enqueue inside the same
/// `queue_lock` hold as execute/signal; outside it, waits can reorder submits.
pub(in crate::backend::dx12) fn apply_cpu_epoch_waits(
    scope: &Dx12SubmitScope<'_>,
    sync: Option<&SubmitSync>,
) -> Result<()> {
    let Some(s) = sync else {
        return Ok(());
    };
    if s.cpu_waits.is_empty() {
        return Ok(());
    }
    let pending: Vec<(ID3D12Fence, u64, ContextHandle)> = {
        let fences = scope.context_fences.read_unpoisoned();
        let mut out = Vec::with_capacity(s.cpu_waits.len());
        for epoch in &s.cpu_waits {
            let (_, producer_fence, _) = fences.get(&epoch.context).with_context(|| {
                format!(
                    "cross-submit cpu wait: unknown producer context {:?}",
                    epoch.context
                )
            })?;
            out.push((producer_fence.clone(), epoch.value, epoch.context));
        }
        drop(fences);
        out
    };
    for (producer_fence, value, _) in pending {
        super::super::utils::wait_for_fence(&producer_fence, value)?;
    }
    Ok(())
}

pub(in crate::backend::dx12) fn resolve_gpu_epoch_waits(
    scope: &Dx12SubmitScope<'_>,
    sync: Option<&SubmitSync>,
) -> Result<Vec<(ID3D12Fence, u64)>> {
    let Some(s) = sync else {
        return Ok(Vec::new());
    };
    if s.waits.is_empty() {
        return Ok(Vec::new());
    }
    let fences = scope.context_fences.read_unpoisoned();
    let mut resolved = Vec::with_capacity(s.waits.len());
    for epoch in &s.waits {
        let (_, producer_fence, _) = fences.get(&epoch.context).with_context(|| {
            format!(
                "cross-submit wait: unknown producer context {:?}",
                epoch.context
            )
        })?;
        resolved.push((producer_fence.clone(), epoch.value));
    }
    drop(fences);
    Ok(resolved)
}

pub(in crate::backend::dx12) fn resolve_epoch_waits(
    scope: &Dx12SubmitScope<'_>,
    sync: Option<&SubmitSync>,
) -> Result<Vec<(ID3D12Fence, u64)>> {
    apply_cpu_epoch_waits(scope, sync)?;
    resolve_gpu_epoch_waits(scope, sync)
}

pub(in crate::backend::dx12) fn scope_from_state(
    state: &Dx12State,
    ctx: ContextHandle,
) -> Result<Dx12SubmitScope<'_>> {
    let sc = std::sync::Arc::clone(
        state
            .contexts
            .map
            .read_unpoisoned()
            .get(&ctx)
            .with_context(|| format!("Invalid context handle {ctx}"))?,
    );
    let device_handle = sc.lock_unpoisoned().device;
    let record = record_state_from_backend(state, ctx, device_handle)?;
    let device_owner = state.devices.owners.get(&device_handle).copied();
    let ctx_fence = state
        .contexts
        .fences
        .read_unpoisoned()
        .get(&ctx)
        .with_context(|| format!("Invalid context handle {ctx}"))?
        .1
        .clone();
    Ok(Dx12SubmitScope {
        ctx,
        device_handle,
        sc,
        record,
        context_fences: &state.contexts.fences,
        ctx_fence,
        device_owner,
    })
}

pub(in crate::backend::dx12) const fn texture_post_copy_layout(
    is_storage: bool,
    on_direct_queue: bool,
) -> D3D12_BARRIER_LAYOUT {
    if is_storage {
        super::super::storage_uav_layout(on_direct_queue)
    } else {
        super::super::shader_resource_layout(on_direct_queue)
    }
}

/// Index of a recyclable slot (fence signalled), if any.
pub(in crate::backend::dx12) fn find_recyclable_allocator_slot(
    pool: &[ComputeAllocatorSlot],
    start: usize,
    completed: u64,
) -> Option<usize> {
    let len = pool.len();
    if len == 0 {
        return None;
    }
    (0..len).map(|offset| (start + offset) % len).find(|&idx| {
        pool.get(idx)
            .is_some_and(|slot| completed >= slot.fence_value && !slot.in_recording)
    })
}

pub(in crate::backend::dx12) fn reset_compute_allocator_slot(
    logical_device: &types::LogicalDevice,
    slot: &mut ComputeAllocatorSlot,
) -> Result<()> {
    let _tz = tracy_zone!("dx12.submit_worker.reset_compute_slot");
    unsafe { slot.allocator.Reset() }.context("Failed to reset command allocator")?;
    if let Some(ref existing) = slot.command_list {
        unsafe { existing.Reset(&slot.allocator, None) }.context("Failed to reset command list")?;
    } else {
        let new_list: ID3D12GraphicsCommandList = unsafe {
            logical_device.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &slot.allocator,
                None,
            )
        }
        .context("Failed to create command list")?;
        slot.command_list = Some(new_list);
    }
    slot.pre_reset = true;
    Ok(())
}

pub(in crate::backend::dx12) fn finish_compute_slot_submit(
    logical_device: &types::LogicalDevice,
    sc: &mut types::Dx12SubmissionContext,
    ctx_fence: &ID3D12Fence,
    slot_idx: usize,
) -> Result<()> {
    if let Some(slot) = sc.compute_allocator_pool.get_mut(slot_idx) {
        slot.in_recording = false;
    }
    pre_reset_retired_compute_slots(logical_device, sc, ctx_fence)
}

pub(in crate::backend::dx12) fn pre_reset_retired_compute_slots(
    logical_device: &types::LogicalDevice,
    sc: &mut types::Dx12SubmissionContext,
    ctx_fence: &ID3D12Fence,
) -> Result<()> {
    let _tz = tracy_zone!("dx12.submit_worker.pre_reset_slots");
    let completed = unsafe { ctx_fence.GetCompletedValue() };
    for slot in &mut sc.compute_allocator_pool {
        if slot.pre_reset || slot.in_recording || slot.fence_value == 0 {
            continue;
        }
        if completed >= slot.fence_value {
            reset_compute_allocator_slot(logical_device, slot)?;
        }
    }
    Ok(())
}

pub(in crate::backend::dx12) fn acquire_allocator_slot(
    scope: &Dx12SubmitScope<'_>,
) -> Result<(ID3D12GraphicsCommandList, usize)> {
    let logical_device = scope.ld();

    let completed = {
        let _tz = tracy_zone!("dx12.submit.acquire_allocator.completed");
        unsafe { scope.ctx_fence.GetCompletedValue() }
    };
    let list_type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    let mut sc = {
        let _tz = tracy_zone!("dx12.submit.acquire_allocator.lock");
        scope.sc.lock_unpoisoned()
    };
    let start = {
        let _tz = tracy_zone!("dx12.submit.acquire_allocator.hint");
        let pool_len = sc.compute_allocator_pool.len();
        if pool_len == 0 {
            0
        } else {
            sc.allocator_recycle_hint % pool_len
        }
    };
    let pool = &mut sc.compute_allocator_pool;
    let slot_idx = {
        let _tz = tracy_zone!("dx12.submit.acquire_allocator.find");
        find_recyclable_allocator_slot(pool, start, completed)
    };
    let (cmd_list, slot_idx) = if let Some(idx) = slot_idx {
        let _tz = tracy_zone!("dx12.submit.acquire_allocator.reuse");
        let slot = pool
            .get_mut(idx)
            .context("compute allocator slot index out of range")?;
        let list = if slot.pre_reset {
            let _tz = tracy_zone!("dx12.submit.acquire_allocator.reuse.pre_reset");
            slot.pre_reset = false;
            slot.command_list
                .as_ref()
                .context("pre_reset slot missing command list")?
                .clone()
        } else if let Some(ref existing) = slot.command_list {
            {
                let _tz = tracy_zone!("dx12.submit.acquire_allocator.reuse.reset_alloc");
                unsafe { slot.allocator.Reset() }.context("Failed to reset command allocator")?;
            }
            {
                let _tz = tracy_zone!("dx12.submit.acquire_allocator.reuse.reset_list");
                unsafe { existing.Reset(&slot.allocator, None) }
                    .context("Failed to reset command list")?;
            }
            existing.clone()
        } else {
            // The previous list was dropped after a Close failure; the
            // allocator still holds its recording and must reset before
            // a new list can be created on it.
            unsafe { slot.allocator.Reset() }.context("Failed to reset command allocator")?;
            let _tz = tracy_zone!("dx12.submit.acquire_allocator.reuse.create_list");
            let new_list: ID3D12GraphicsCommandList = unsafe {
                logical_device
                    .device
                    .CreateCommandList(0, list_type, &slot.allocator, None)
            }
            .context("Failed to create command list")?;
            slot.command_list = Some(new_list.clone());
            new_list
        };
        slot.in_recording = true;
        sc.allocator_recycle_hint = (idx + 1) % pool.len();
        (list, idx)
    } else {
        let _tz = tracy_zone!("dx12.submit.acquire_allocator.grow");
        let new_allocator: ID3D12CommandAllocator = {
            let _tz = tracy_zone!("dx12.submit.acquire_allocator.grow.create_alloc");
            unsafe { logical_device.device.CreateCommandAllocator(list_type) }
                .context("Failed to create command allocator")?
        };
        let new_list: ID3D12GraphicsCommandList = {
            let _tz = tracy_zone!("dx12.submit.acquire_allocator.grow.create_list");
            unsafe {
                logical_device
                    .device
                    .CreateCommandList(0, list_type, &new_allocator, None)
            }
            .context("Failed to create command list")?
        };
        pool.push(ComputeAllocatorSlot {
            allocator: new_allocator,
            fence_value: 0,
            command_list: Some(new_list.clone()),
            pre_reset: false,
            in_recording: true,
        });
        let idx = pool.len() - 1;
        sc.allocator_recycle_hint = (idx + 1) % pool.len();
        drop(sc);
        (new_list, idx)
    };
    Ok((cmd_list, slot_idx))
}

pub(in crate::backend::dx12) fn acquire_device_direct_slot(
    scope: &Dx12SubmitScope<'_>,
) -> Result<(ID3D12GraphicsCommandList, usize)> {
    let logical_device = scope.ld();
    let completed = unsafe { logical_device.fence.GetCompletedValue() };
    let list_type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let mut pool = logical_device.device_direct_pool.lock_unpoisoned();
    let slot_idx = pool
        .iter()
        .position(|s| completed >= s.fence_value && !s.in_recording);
    let (cmd_list, slot_idx) = if let Some(idx) = slot_idx {
        let slot = pool
            .get_mut(idx)
            .context("device allocator slot index out of range")?;
        unsafe { slot.allocator.Reset() }.context("Failed to reset device render allocator")?;
        unsafe { slot.command_list.Reset(&slot.allocator, None) }
            .context("Failed to reset device render command list")?;
        slot.in_recording = true;
        (slot.command_list.clone(), idx)
    } else {
        let new_allocator: ID3D12CommandAllocator =
            unsafe { logical_device.device.CreateCommandAllocator(list_type) }
                .context("Failed to create device render command allocator")?;
        let new_list: ID3D12GraphicsCommandList = unsafe {
            logical_device
                .device
                .CreateCommandList(0, list_type, &new_allocator, None)
        }
        .context("Failed to create device render command list")?;
        pool.push(super::super::types::DeviceDirectSlot {
            allocator: new_allocator,
            command_list: new_list.clone(),
            fence_value: 0,
            in_recording: true,
        });
        (new_list, pool.len() - 1)
    };
    Ok((cmd_list, slot_idx))
}

/// End recording on a device direct slot. `fence_value` is the submission
/// that now owns the allocator; `None` keeps the previous value (nothing
/// was submitted), and `Some(u64::MAX)` retires the slot when submission
/// may have happened without a signalled value.
pub(in crate::backend::dx12) fn release_device_direct_slot(
    scope: &Dx12SubmitScope<'_>,
    slot_idx: usize,
    fence_value: Option<u64>,
) {
    if let Some(slot) = scope
        .ld()
        .device_direct_pool
        .lock_unpoisoned()
        .get_mut(slot_idx)
    {
        if let Some(value) = fence_value {
            slot.fence_value = value;
        }
        slot.in_recording = false;
    }
}

/// Discards a device direct slot's command list after a Close failure:
/// the list state is undefined, so retaining it poisons every later
/// acquire of the slot. Recreates the list on the reset allocator; if
/// that fails the slot is retired (`u64::MAX`) instead of reused.
pub(in crate::backend::dx12) fn discard_device_direct_slot(
    scope: &Dx12SubmitScope<'_>,
    slot_idx: usize,
) {
    let logical_device = scope.ld();
    let mut pool = logical_device.device_direct_pool.lock_unpoisoned();
    let Some(slot) = pool.get_mut(slot_idx) else {
        return;
    };
    // Keep the slot marked recording while the pool lock is dropped
    // so a parallel acquire cannot take it mid-recreate.
    slot.in_recording = true;
    let allocator = slot.allocator.clone();
    drop(pool);
    let recreated: Result<ID3D12GraphicsCommandList> = unsafe { allocator.Reset() }
        .map_err(anyhow::Error::from)
        .and_then(|()| unsafe {
            logical_device
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .map_err(anyhow::Error::from)
        });
    // CreateCommandList leaves the list open; close it so the next
    // acquire's Reset sees the usual closed state.
    let recreated = recreated.and_then(|new_list| {
        unsafe { new_list.Close() }
            .map(|()| new_list)
            .map_err(anyhow::Error::from)
    });
    let mut pool = logical_device.device_direct_pool.lock_unpoisoned();
    let Some(slot) = pool.get_mut(slot_idx) else {
        return;
    };
    slot.in_recording = false;
    match recreated {
        Ok(new_list) => slot.command_list = new_list,
        Err(e) => {
            tracing::error!("device direct slot recreate failed, retiring slot: {e}");
            slot.fence_value = u64::MAX;
        }
    }
    drop(pool);
}
