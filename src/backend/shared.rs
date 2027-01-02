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
mod registry;
mod slot;
mod staging;
#[cfg(test)]
mod tests;

#[cfg(any(
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use deferred::estimated_texture_bytes;
#[cfg(any(test, feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
pub use deferred::union_requirements;
#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use deferred::{DeferredQueue, RequirementQueue};
#[cfg(any(
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
    all(feature = "dx12", target_os = "windows"),
))]
pub use desc::GraphicsPipelineCreateDesc;
#[cfg(any(
    feature = "graphics",
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use desc::PipelineDesc;
#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
pub use desc::ShaderStageCompileDesc;
#[cfg(any(
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use desc::{ShaderDesc, shader_source_with_stage_remap};
#[expect(unused_imports)]
pub use push::ROUTING_WORDS;
#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use push::{
    DISPATCH_BATCH_STRIDE, PushLayout, fill_frame_table_dispatch, set_frame_table_slots,
};
#[cfg_attr(not(test), expect(unused_imports))]
pub use push::{FRAME_TABLE_SELECTOR_SLOT_WORD, FRAME_TABLE_TABLE_SLOT_WORD};
pub use push::{MAX_USER_SLOTS, check_user_word_count};
#[cfg(any(test, feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
pub use push::{TOTAL_PUSH_BYTES, patch_dispatch_batch_frame_table_slots};
#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use registry::{REGISTRY_SHARD_COUNT, registry_shard_index};
#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use slot::SlotAllocator;
#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use staging::StagingBeltSession;
pub use staging::align_up;
#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
pub use staging::{BeltChunk, StagingBeltCore};
#[cfg(any(
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
#[expect(unused_imports)]
pub use staging::{RetainedBudget, SizeClassPool};
