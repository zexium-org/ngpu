use super::super::RenderTargetHandle;
use super::super::types::{LogicalDevice, MsaaAttachment, VulkanState};
use crate::backend::vulkan::sys;
use crate::sync::RwLockExt;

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
    destroy_msaa(logical_device, &rt.msaa);
    unsafe {
        if let Some(depth_view) = rt.depth_view {
            logical_device.device.destroy_image_view(depth_view);
        }
        if let Some(depth_image) = rt.depth_image {
            logical_device.device.destroy_image(depth_image);
        }
        if let Some(depth_memory) = rt.depth_memory {
            logical_device.device.free_memory(depth_memory);
        }
    }
}

/// No pending GPU work may reference it.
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
