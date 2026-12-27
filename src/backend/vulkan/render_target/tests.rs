use super::ops::{depth_load_op, depth_old_layout};
use crate::backend::vulkan::sys;

#[test]
fn clear_value_clears_and_discards_previous_layout() {
    assert_eq!(
        depth_load_op(Some(0.5)),
        sys::VkAttachmentLoadOp::ATTACHMENT_LOAD_OP_CLEAR
    );
    for initialized in [false, true] {
        assert_eq!(
            depth_old_layout(Some(0.5), initialized),
            sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
        );
    }
}

#[test]
fn no_clear_value_loads_previous_depth() {
    assert_eq!(
        depth_load_op(None),
        sys::VkAttachmentLoadOp::ATTACHMENT_LOAD_OP_LOAD
    );
    // Written before: transition from the resting layout, contents survive.
    assert_eq!(
        depth_old_layout(None, true),
        sys::VkImageLayout::IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    );
    // Never written: contents undefined, still in the creation layout.
    assert_eq!(
        depth_old_layout(None, false),
        sys::VkImageLayout::IMAGE_LAYOUT_UNDEFINED
    );
}
