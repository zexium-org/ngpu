use super::super::RenderTargetHandle;
use super::super::types::{LogicalDevice, MsaaAttachment, PendingDeletion, VulkanState};
use crate::backend::vulkan::sys;
use crate::sync::{MutexExt, RwLockExt};

pub(in crate::backend::vulkan) fn destroy(state: &VulkanState, target: RenderTargetHandle) {
    let Some(rt) = state
        .resources
        .render_targets
        .write_unpoisoned()
        .entries
        .remove(&target)
    else {
        return;
    };
    // Snapshot before queueing anything: MSAA/depth may be referenced by
    // in-flight work on any context, owner included.
    let requirements = super::super::context::slot_fallback_requirements(state, rt.device_handle);
    for color in rt.colors {
        super::super::texture::destroy(
            state,
            &state.devices.logical,
            &state.resources.textures,
            color,
        );
    }
    let Some(logical_device) = state.devices.logical.get(&rt.device_handle) else {
        return;
    };
    logical_device.deletion_queue.lock_unpoisoned().queue(
        requirements,
        PendingDeletion::RenderTarget {
            msaa: rt.msaa,
            depth_image: rt.depth_image,
            depth_memory: rt.depth_memory,
            depth_view: rt.depth_view,
            command_buffer: rt.command_buffer,
        },
    );
}

/// No pending GPU work may reference it. Create-failure rollback only;
/// live targets retire through `PendingDeletion::RenderTarget`.
pub(super) fn destroy_image(
    ld: &LogicalDevice,
    image: sys::Image,
    memory: sys::DeviceMemory,
    view: sys::ImageView,
) {
    unsafe {
        ld.device.destroy_image_view(view);
        ld.device.destroy_image(image);
        ld.device.free_memory(memory);
    }
}

pub(super) fn destroy_msaa(ld: &LogicalDevice, attachments: &[MsaaAttachment]) {
    for attachment in attachments {
        destroy_image(ld, attachment.image, attachment.memory, attachment.view);
    }
}
