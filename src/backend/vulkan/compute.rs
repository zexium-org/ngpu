use super::super::shared;
use super::pending_submit::SemaphoreSignal;
use super::staging;
use super::submit_session::{VulkanSubmitScope, VulkanSubmitView};
use super::types::{
    BufferState, ComputePipelineState, LogicalDevice, PushLayout, SharedBufferTable,
    SharedComputePipelineTable, SharedPipelineTable, SlotKey, TimelineWaitTarget,
};
use super::{BufferHandle, ComputePipelineHandle, DeviceHandle};
use crate::backend::vulkan::sys;

use crate::backend::submission_worker::allocate_timeline_value;
use crate::backend::{BarrierResource, ResourceBarrier};
use crate::backend::{GpuCommand, GraphCommand, RenderCommand, SubmitSync};
use crate::barrier::{Access, Stage, Usage};
use crate::checked::{
    CheckedAt, CheckedSpan, f64_from_u64, read_u32_ne, sat_u32, sat_u64_from_f64,
};
use crate::gpu_profiler::{self, DispatchGpuNs};
use crate::sync::{MutexExt, RwLockExt};
use crate::timeline::TimelineValue;
use crate::tracy_zone;
use anyhow::{Context, Result};

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

mod barrier;
mod enqueue;
mod lifecycle;
mod profile;
mod recorder;
mod slots;
mod submit;
mod submit_helpers;
mod upload_staging;

pub(super) use barrier::{
    record_legacy_acquire_barrier, record_legacy_release_barrier, record_resource_barriers,
    record_transfer_write_visible_barrier,
};
#[cfg(test)]
use barrier::{usage_to_vk_access, usage_to_vk_layout, usage_to_vk_stage};
pub(super) use lifecycle::{create, destroy};
pub(super) use profile::{VulkanGpuProfilePool, vulkan_readback_gpu_profile};
#[cfg(test)]
use profile::{collect_dispatch_labels_compute, collect_dispatch_labels_graph};
pub(super) use slots::buffer_stride_for_bindless_index;
#[cfg(test)]
use slots::dedupe_resource_barriers;
pub(super) use submit::{reap_timeline_cmd_buffers_up_to, submit, submit_graph_with_scope};

#[cfg(test)]
mod profile_query_tests {
    use super::{collect_dispatch_labels_compute, collect_dispatch_labels_graph};
    use crate::backend::{GpuCommand, GraphCommand};
    use std::sync::Arc;

    #[test]
    fn a_dispatch_batch_reserves_one_query_pair_per_dispatch() {
        let batch = GpuCommand::DispatchBatch {
            label: Some(std::sync::Arc::from("gemv")),
            arg_data: Arc::from(&[][..]),
            count: 3,
        };
        let (n, labels) = collect_dispatch_labels_compute(std::slice::from_ref(&batch));
        assert_eq!((n, labels.len()), (3, 3));
        let (n, labels) = collect_dispatch_labels_graph(&[GraphCommand::Compute(batch)]);
        assert_eq!((n, labels.len()), (3, 3));
    }
}

#[cfg(test)]
mod barrier_lowering_tests {
    use super::{
        dedupe_resource_barriers, sys, usage_to_vk_access, usage_to_vk_layout, usage_to_vk_stage,
    };
    use crate::backend::{BarrierResource, ResourceBarrier};
    use crate::barrier::{Access, Stage, Usage};

    fn usage(access: Access, stage: Stage) -> Usage {
        Usage::new(access, stage)
    }

    #[test]
    fn dedupe_unions_same_resource_entries() {
        let barriers = [
            ResourceBarrier {
                resource: BarrierResource::Buffer(crate::handles::BufferHandle::from_raw(1)),
                before: Usage::COMPUTE_STORAGE_WRITE,
                after: Usage::FRAGMENT_SAMPLED_READ,
            },
            ResourceBarrier {
                resource: BarrierResource::Texture(crate::handles::TextureHandle::from_raw(2)),
                before: Usage::COPY_WRITE,
                after: Usage::COMPUTE_SAMPLED_READ,
            },
            ResourceBarrier {
                resource: BarrierResource::Buffer(crate::handles::BufferHandle::from_raw(1)),
                before: Usage::COPY_WRITE,
                after: Usage::INDIRECT_READ,
            },
        ];
        let merged = dedupe_resource_barriers(&barriers);
        assert_eq!(merged.len(), 2);
        assert_eq!(
            merged[0].before,
            Usage::COMPUTE_STORAGE_WRITE.union(Usage::COPY_WRITE)
        );
        assert_eq!(
            merged[0].after,
            Usage::FRAGMENT_SAMPLED_READ.union(Usage::INDIRECT_READ)
        );
        assert_eq!(merged[1], barriers[1]);
    }

    #[test]
    fn render_read_texture_includes_shader_read() {
        // Regression: render-stage texture reads must not lower to attachment-write only.
        let access = usage_to_vk_access(Usage::FRAGMENT_SAMPLED_READ, false, true);
        assert!(access.contains(sys::AccessFlags2::SHADER_READ));
        assert!(access.contains(sys::AccessFlags2::SHADER_SAMPLED_READ));
        assert!(!access.contains(sys::AccessFlags2::COLOR_ATTACHMENT_WRITE));
    }

    #[test]
    fn fetch_and_indirect_access_bits() {
        let vertex = usage_to_vk_access(Usage::VERTEX_FETCH, true, true);
        assert!(vertex.contains(sys::AccessFlags2::VERTEX_ATTRIBUTE_READ));
        let index = usage_to_vk_access(Usage::INDEX_FETCH, true, true);
        assert!(index.contains(sys::AccessFlags2::INDEX_READ));
        let indirect = usage_to_vk_access(Usage::INDIRECT_READ, true, true);
        assert!(indirect.contains(sys::AccessFlags2::INDIRECT_COMMAND_READ));
        let stage = usage_to_vk_stage(Usage::INDEX_FETCH, true);
        assert!(stage.contains(sys::PipelineStageFlags2::VERTEX_INPUT));
    }

    #[test]
    fn compute_queue_masks_graphics_stages() {
        let stage = usage_to_vk_stage(Usage::FRAGMENT_SAMPLED_READ, false);
        assert_eq!(stage, sys::PipelineStageFlags2::COMPUTE_SHADER);
        let access = usage_to_vk_access(Usage::COLOR_ATTACHMENT_WRITE, false, false);
        assert!(!access.contains(sys::AccessFlags2::COLOR_ATTACHMENT_WRITE));
    }

    #[test]
    fn layout_follows_after_usage_kind() {
        let sampled_only = sys::VkImageLayout::IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        let storage = sys::VkImageLayout::IMAGE_LAYOUT_GENERAL;
        assert_eq!(
            usage_to_vk_layout(Usage::FRAGMENT_SAMPLED_READ, sampled_only),
            sampled_only
        );
        // Dual-access/storage images keep `GENERAL` for sampled reads (descriptor layout).
        assert_eq!(
            usage_to_vk_layout(Usage::FRAGMENT_SAMPLED_READ, storage),
            storage
        );
        assert_eq!(
            usage_to_vk_layout(Usage::COMPUTE_STORAGE_WRITE, sampled_only),
            storage
        );
        assert_eq!(
            usage_to_vk_layout(Usage::COLOR_ATTACHMENT_WRITE, sampled_only),
            sys::VkImageLayout::IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
        );
        assert_eq!(
            usage_to_vk_layout(Usage::COPY_READ, sampled_only),
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
        );
        assert_eq!(
            usage_to_vk_layout(Usage::COPY_WRITE, sampled_only),
            sys::VkImageLayout::IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
        );
        assert_eq!(
            usage_to_vk_layout(Usage::PRESENT_READ, sampled_only),
            sys::VkImageLayout::IMAGE_LAYOUT_PRESENT_SRC_KHR
        );
        // Mixed sampled|storage reads rest sampled (tracker class),
        // matching the sampled descriptor layout.
        assert_eq!(
            usage_to_vk_layout(
                usage(
                    Access::READ | Access::SAMPLED | Access::STORAGE,
                    Stage::COMPUTE
                ),
                sampled_only
            ),
            sampled_only
        );
        // On a storage/dual-access image the settled layout is `GENERAL`.
        assert_eq!(
            usage_to_vk_layout(
                usage(
                    Access::READ | Access::SAMPLED | Access::STORAGE,
                    Stage::COMPUTE
                ),
                storage,
            ),
            storage
        );
        // Sampled|copy read rests sampled; pure storage read rests GENERAL.
        assert_eq!(
            usage_to_vk_layout(
                usage(
                    Access::READ | Access::SAMPLED | Access::COPY,
                    Stage::FRAGMENT
                ),
                sampled_only
            ),
            sampled_only
        );
        assert_eq!(
            usage_to_vk_layout(Usage::COMPUTE_STORAGE_READ, sampled_only),
            storage
        );
    }
}
