use super::super::types::VulkanState;
use super::super::{ContextHandle, DeviceHandle};
use crate::sync::{MutexExt, RwLockExt};
use anyhow::{Context as _, Result};
use std::sync::atomic::Ordering;

pub(in crate::backend::vulkan) fn context_device(
    state: &VulkanState,
    ctx: ContextHandle,
) -> Result<DeviceHandle> {
    Ok(state
        .contexts
        .map
        .read_unpoisoned()
        .get(&ctx)
        .context("invalid context handle")?
        .lock_unpoisoned()
        .device)
}

fn contexts_on_device(state: &VulkanState, device: DeviceHandle) -> Vec<ContextHandle> {
    state
        .contexts
        .map
        .read_unpoisoned()
        .iter()
        .filter_map(|(&h, sc_arc)| {
            let sc = sc_arc.lock_unpoisoned();
            (sc.device == device && !sc.is_device_owner).then_some(h)
        })
        .collect()
}

pub(in crate::backend::vulkan) fn sole_context_on_device(
    state: &VulkanState,
    device: DeviceHandle,
) -> Option<ContextHandle> {
    // Destroy-path fast path: no collection, stop at the second match
    // (and lock no further contexts).
    let mut sole = None;
    for (&handle, sc_arc) in state.contexts.map.read_unpoisoned().iter() {
        let sc = sc_arc.lock_unpoisoned();
        if sc.device == device && !sc.is_device_owner {
            if sole.is_some() {
                return None;
            }
            sole = Some(handle);
        }
    }
    sole
}

pub(in crate::backend::vulkan) fn destroy_attribution_context(
    state: &VulkanState,
    device: DeviceHandle,
) -> Option<ContextHandle> {
    sole_context_on_device(state, device)
}

pub(in crate::backend::vulkan) fn reclamation_barrier_for_context(
    state: &VulkanState,
    ctx: ContextHandle,
) -> u64 {
    let Some(sc_arc) = state.contexts.map.read_unpoisoned().get(&ctx).cloned() else {
        return 0;
    };
    let sc = sc_arc.lock_unpoisoned();
    sc.last_submitted_seq
}

pub(in crate::backend::vulkan) fn reclamation_requirements_all_contexts(
    state: &VulkanState,
    device: DeviceHandle,
) -> Vec<(ContextHandle, u64)> {
    let handles = contexts_on_device(state, device);
    let contexts = state.contexts.map.read_unpoisoned();
    handles
        .into_iter()
        .filter_map(|h| {
            let sc_arc = contexts.get(&h)?;
            let sc = sc_arc.lock_unpoisoned();
            Some((h, sc.last_submitted_seq))
        })
        .collect()
}

/// All contexts on the device including the owner: slot-reuse fallback
/// snapshot at destroy, covering uses that escaped recording.
pub(in crate::backend::vulkan) fn slot_fallback_requirements(
    state: &VulkanState,
    device: DeviceHandle,
) -> Vec<(ContextHandle, u64)> {
    state
        .contexts
        .map
        .read_unpoisoned()
        .iter()
        .filter_map(|(&h, sc_arc)| {
            let sc = sc_arc.lock_unpoisoned();
            (sc.device == device && sc.last_submitted_seq > 0).then_some((h, sc.last_submitted_seq))
        })
        .collect()
}

pub(in crate::backend::vulkan) fn reclamation_requirements(
    state: &VulkanState,
    device: DeviceHandle,
    ctx_h: Option<ContextHandle>,
) -> Vec<(ContextHandle, u64)> {
    ctx_h.map_or_else(
        || reclamation_requirements_all_contexts(state, device),
        |ctx| vec![(ctx, reclamation_barrier_for_context(state, ctx))],
    )
}

#[expect(dead_code)]
pub(in crate::backend::vulkan) fn reclamation_barrier(
    state: &VulkanState,
    device: DeviceHandle,
    ctx: Option<ContextHandle>,
) -> u64 {
    if let Some(ctx) = ctx
        && let Some(sc_arc) = state.contexts.map.read_unpoisoned().get(&ctx)
    {
        return sc_arc.lock_unpoisoned().last_submitted_seq;
    }
    state.devices.logical.get(&device).map_or(0, |d| {
        d.timeline_next.load(Ordering::Relaxed).saturating_sub(1)
    })
}
