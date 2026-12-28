use super::super::super::DeviceHandle;
use super::super::types::MetalState;
use crate::sync::MutexExt;

pub(in crate::backend::metal) fn destroy(state: &mut MetalState, device_handle: DeviceHandle) {
    if let Some(ld) = state.devices.logical.remove(&device_handle) {
        let _ = ld.submission_worker.flush();
        ld.deletion_queue.lock_unpoisoned().flush_all();
        state
            .resources
            .buffers
            .retain(|_, b| b.device_handle != device_handle);
        state
            .resources
            .shaders
            .retain(|_, s| s.device_handle != device_handle);
        state
            .resources
            .pipelines
            .retain(|_, p| p.device_handle != device_handle);
        state
            .resources
            .compute_pipelines
            .retain(|_, p| p.device_handle != device_handle);
        state
            .resources
            .render_targets
            .retain(|_, t| t.device_handle != device_handle);
        state
            .resources
            .surfaces
            .retain(|_, s| s.device_handle != device_handle);
        state
            .resources
            .textures
            .retain(|_, t| t.device_handle != device_handle);
        state
            .resources
            .samplers
            .retain(|_, s| s.device_handle != device_handle);
        state
            .resources
            .accels
            .retain(|_, a| a.device_handle != device_handle);
        state.resources.buffers.remove_scope(&device_handle);
        state.resources.textures.remove_scope(&device_handle);
        state.resources.accels.remove_scope(&device_handle);

        tracing::info!("Destroyed Metal device {}", device_handle);
    }
}

pub(in crate::backend::metal) fn is_valid(state: &MetalState, device_handle: DeviceHandle) -> bool {
    state.devices.logical.contains_key(&device_handle)
}
