use super::super::DeviceHandle;
use super::super::types::{PendingDeletion, SharedLogicalDevice, VulkanState};
use crate::sync::{MutexExt, RwLockExt};

fn disarm_pending(batch: &[PendingDeletion]) {
    for resource in batch {
        if let PendingDeletion::ExternalTexture { owner, .. } = resource {
            owner.disarm();
        }
    }
}

/// Every table entry owned by the lost device; dropping them is
/// handle-only.
fn remove_device_entries(state: &mut VulkanState, device_handle: DeviceHandle) {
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
        .rt_pipelines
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
        .surfaces
        .retain(|_, s| s.device_handle != device_handle);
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
        .resources
        .accels
        .write_unpoisoned()
        .entries
        .retain(|_, a| a.device_handle != device_handle);
    state
        .staging
        .compute_fences
        .lock_unpoisoned()
        .retain(|_, (dh, _, _)| *dh != device_handle);
}

/// Removes the device's contexts and joins their fence pollers, so no
/// thread polls the destroyed device afterwards. No Vulkan destroy.
fn join_context_pollers(state: &VulkanState, device_handle: DeviceHandle) {
    let ctx_keys: Vec<_> = state
        .contexts
        .map
        .read_unpoisoned()
        .iter()
        .filter(|(_, sc)| sc.lock_unpoisoned().device == device_handle)
        .map(|(k, _)| *k)
        .collect();
    for key in ctx_keys {
        let Some(sc_arc) = state.contexts.map.write_unpoisoned().remove(&key) else {
            continue;
        };
        // Take the poller out under the lock: joining must not depend
        // on being the last Arc owner.
        let (shutdown, fence_thread, ctx_batch) = {
            let mut sc = sc_arc.lock_unpoisoned();
            (
                std::sync::Arc::clone(&sc.fence_shutdown),
                sc.fence_thread.take(),
                sc.deletion_queue.flush_all_drain(),
            )
        };
        disarm_pending(&ctx_batch);
        crate::backend::signal_fence::join_fence_poller(&shutdown, fence_thread);
    }
}

/// Lost device: no per-object Vulkan destroy (driver state invalid),
/// only table removal, external-owner disarm, and fence-poller joins.
pub(super) fn destroy_lost(
    state: &mut VulkanState,
    logical_device: &SharedLogicalDevice,
    device_handle: DeviceHandle,
) {
    let pending = logical_device
        .deletion_queue
        .lock_unpoisoned()
        .pending_len();
    tracing::warn!(
        %device_handle,
        pending_deferred = pending,
        "lost Vulkan device — skipping per-object destroy, calling vkDestroyDevice only (driver may be in an invalid state)"
    );

    // Disarm before any retain/drop can reach an owner.
    for texture in state
        .resources
        .textures
        .read_unpoisoned()
        .entries
        .values()
        .filter(|t| t.device_handle == device_handle)
    {
        if let Some(owner) = &texture.external_owner {
            owner.disarm();
        }
    }
    let batch = logical_device
        .deletion_queue
        .lock_unpoisoned()
        .drain_everything();
    disarm_pending(&batch);
    drop(batch);
    logical_device
        .pending_buffer_gpu_releases
        .lock_unpoisoned()
        .clear();
    let queued = std::mem::take(&mut *logical_device.pending_external_releases.lock_unpoisoned());
    for owner in queued {
        owner.disarm();
    }

    remove_device_entries(state, device_handle);
    join_context_pollers(state, device_handle);

    logical_device
        .image_heaps
        .destroy_all(&logical_device.device);
    unsafe {
        logical_device.device.destroy_device();
    }
}
