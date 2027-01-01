//! Primitives shared by the Vulkan, DX12, and Metal backends.
//! Nothing here may import a specific backend; items are `pub(super)` for sibling re-export.
#![cfg_attr(
    not(any(
        feature = "vulkan",
        all(feature = "dx12", target_os = "windows"),
        all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    )),
    allow(dead_code)
)]

mod deferred;
mod desc;
mod push;
mod slot;
mod staging;
#[cfg(test)]
mod tests;

pub use deferred::DeferredQueue;
#[cfg(any(
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    all(feature = "dx12", target_os = "windows"),
))]
pub use desc::GraphicsPipelineCreateDesc;
#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
pub use desc::ShaderStageCompileDesc;
pub use desc::{PipelineDesc, ShaderDesc, shader_source_with_stage_remap};
#[expect(unused_imports)]
pub use push::ROUTING_WORDS;
pub use push::{
    DISPATCH_BATCH_STRIDE, MAX_DISPATCH_RESOURCES, MAX_USER_SLOTS, PushLayout, TOTAL_PUSH_BYTES,
    check_user_word_count, fill_frame_table_dispatch, patch_dispatch_batch_frame_table_slots,
    set_frame_table_slots,
};
#[cfg_attr(not(test), expect(unused_imports))]
pub use push::{FRAME_TABLE_SELECTOR_SLOT_WORD, FRAME_TABLE_TABLE_SLOT_WORD};
pub use slot::SlotAllocator;
#[expect(unused_imports)]
pub use staging::STAGING_COPY_ALIGN;
#[cfg_attr(
    all(
        not(test),
        not(all(feature = "metal", any(target_os = "macos", target_os = "ios")))
    ),
    expect(unused_imports)
)]
pub use staging::StagingBeltSession;
pub use staging::{BeltChunk, DEFAULT_STAGING_CHUNK_SIZE, StagingBeltCore, align_up};
