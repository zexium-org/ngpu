use super::super::super::DeviceHandle;
use super::super::objc_id::id;
use super::super::types::MetalState;
use crate::sync::MutexExt;
use objc2::msg_send;

pub(in crate::backend::metal) fn destroy(state: &mut MetalState, device_handle: DeviceHandle) {
    // Resources below drop immediately; argument-buffer references are
    // not retained by command buffers, so in-flight work must retire
    // first. A latched error (device lost) does not block teardown.
    if let Err(error) = super::super::wait_device_idle(state, device_handle) {
        tracing::warn!("destroying Metal device {device_handle} after wait error: {error}");
    }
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
        // Surfaces dropped here never pass through surface destroy, so
        // release their drawable and layer retains explicitly. Drawable
        // textures drop with the textures retain below.
        let surface_retains: Vec<(*mut std::ffi::c_void, Vec<*mut std::ffi::c_void>)> = state
            .resources
            .surfaces
            .values()
            .filter(|s| s.device_handle == device_handle)
            .map(|s| {
                (
                    s.layer,
                    s.drawable_slots.iter().flatten().copied().collect(),
                )
            })
            .collect();
        for (layer, drawables) in surface_retains {
            for drawable in drawables {
                unsafe {
                    let (): () = msg_send![drawable as id, release];
                }
            }
            unsafe {
                let (): () = msg_send![layer as id, release];
            }
        }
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
