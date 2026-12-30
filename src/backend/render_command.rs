//! Render-pass commands, frame tokens, submit sync, and barrier declarations.

use super::{BufferHandle, PipelineHandle, RenderTargetHandle, TextureHandle};
#[cfg(feature = "graphics")]
use super::{ContextHandle, SurfaceHandle, SwapchainImageHandle};
use crate::types::{IndexFormat, ResourceHandle};
use std::sync::Arc;

#[cfg(feature = "graphics")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FrameToken {
    pub surface: SurfaceHandle,
    pub image: SwapchainImageHandle,
    pub context: ContextHandle,
    /// In-flight slot for this frame's compute/scratch texture; must match the physical backing
    /// dispatches/copies target, not necessarily [`Self::image`] (Vulkan `current_frame`, DX12
    /// swapchain index, CUDA+DX12 depth-3 scratch ring).
    pub frame_slot: u32,
    /// Frame-sync slot claimed at acquire. `present()` reads image, scratch, and
    /// `frame_sync[present_slot]` from this token only, so the next acquire can overlap an
    /// in-flight present. Vulkan: equals [`Self::frame_slot`]; DX12: rotating `current_frame`.
    pub present_slot: u32,
}

#[derive(Debug, Clone)]
#[expect(
    dead_code,
    reason = "legacy command variants are handled by backends but no longer constructed by the public API"
)]
pub enum RenderCommand {
    ClearDepth(f32),
    SetPipeline(PipelineHandle),
    SetMeshPipeline(PipelineHandle),
    SetVertexBuffer {
        slot: u32,
        buffer: BufferHandle,
        offset: u64,
    },
    SetIndexBuffer {
        buffer: BufferHandle,
        offset: u64,
        format: IndexFormat,
    },
    /// Bind by buffer handle; the backend looks up bindless indices.
    BindResources {
        buffers: Vec<BufferHandle>,
    },
    /// Bind by raw index. `indices` go to the frame table, `user` to push-layout user words.
    /// Prefer [`RenderCommand::BindResourcesTyped`]: raw bypasses category validation.
    BindResourcesRaw {
        indices: Vec<u32>,
        user: Vec<u32>,
        frame_table_base: u32,
    },
    BindResourcesTyped {
        handles: Vec<ResourceHandle>,
    },
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    DispatchMesh {
        x: u32,
        y: u32,
        z: u32,
    },
    /// Pixels draws may write, from the top left; the whole target until set.
    SetScissorRect {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
}

/// Depth clear value, or `None` to keep previous contents. Backends must not substitute a
/// default for `None`: a pass without [`RenderCommand::ClearDepth`] loads existing depth.
#[cfg_attr(
    not(any(test, feature = "vulkan", all(feature = "dx12", target_os = "windows"))),
    expect(
        dead_code,
        reason = "only the Vulkan and DX12 backends and unit tests call it"
    )
)]
pub fn clear_depth(commands: &[RenderCommand]) -> Option<f32> {
    commands.iter().find_map(|command| match command {
        RenderCommand::ClearDepth(depth) => Some(*depth),
        _ => None,
    })
}

#[cfg(test)]
mod clear_depth_tests {
    use super::{RenderCommand, clear_depth};

    #[test]
    fn absent_clear_depth_means_load() {
        assert_eq!(clear_depth(&[]), None);
        assert_eq!(
            clear_depth(&[RenderCommand::Draw {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }]),
            None
        );
    }

    #[test]
    fn recorded_clear_depth_is_returned() {
        assert_eq!(clear_depth(&[RenderCommand::ClearDepth(0.25)]), Some(0.25));
    }
}

/// CPU write deferred to the submission worker, after [`SubmitSync::host_observed_waits`] retire.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeferredHostWrite {
    pub buffer: BufferHandle,
    pub offset: u64,
    pub data: Arc<[u8]>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SubmitSync {
    pub waits: Vec<crate::timeline::Epoch>,
    /// Cross-context WAR hazards resolved on CPU before enqueue: a live GPU wait can form opposing
    /// queue dependencies with a concurrent RAW wait and wedge per-context queues.
    pub cpu_waits: Vec<crate::timeline::Epoch>,
    /// CPU-observed fence waits before host-visible writes (GPU queue-wait alone does not order them).
    pub host_observed_waits: Vec<crate::timeline::Epoch>,
    pub deferred_host_writes: Vec<DeferredHostWrite>,
}

impl SubmitSync {
    /// Use the legacy blanket acquire instead of scoped barriers; `Some(SubmitSync)` submits must not also emit it.
    #[cfg_attr(
        not(any(test, feature = "vulkan")),
        expect(dead_code, reason = "only the Vulkan backend and unit tests call it")
    )]
    pub const fn use_legacy_acquire_from(sync: Option<&Self>) -> bool {
        sync.is_none()
    }
}

#[cfg(test)]
mod submit_sync_tests {
    use super::SubmitSync;

    #[test]
    fn use_legacy_acquire_from_none_means_legacy() {
        assert!(SubmitSync::use_legacy_acquire_from(None));
    }

    #[test]
    fn use_legacy_acquire_from_some_means_scoped() {
        assert!(!SubmitSync::use_legacy_acquire_from(Some(
            &SubmitSync::default()
        )));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BarrierResource {
    Buffer(BufferHandle),
    Texture(TextureHandle),
    /// Depth attachment of this render target. It has no [`TextureHandle`] (no depth format), and
    /// render-target handles are a separate namespace from texture handles in the tracker. Passes
    /// record implicit depth use under this key; until depth sampling is exposed, barriers for
    /// it are no-ops in recording backends.
    DepthAttachment(RenderTargetHandle),
}

impl BarrierResource {
    #[must_use]
    pub const fn is_texture(self) -> bool {
        matches!(self, Self::Texture(_) | Self::DepthAttachment(_))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceBarrier {
    pub resource: BarrierResource,
    pub before: crate::barrier::Usage,
    pub after: crate::barrier::Usage,
}

/// One declared use. `usage` is resolved; at submit the queue derives barriers before the
/// [`GpuCommand::DeclaredUses`] marker. Render declarations hoist to one marker before the
/// [`GraphCommand::Render`] segment, so barriers land before the pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeclaredUse {
    pub resource: BarrierResource,
    pub usage: crate::barrier::Usage,
}

/// Coalesce into one batched barrier command: `before` keeps the earliest, `after` unions.
/// A read-to-read barrier with unchanged kind drops as a no-op unless merging.
pub fn coalesce_barriers(
    existing: &mut Vec<ResourceBarrier>,
    incoming: impl IntoIterator<Item = ResourceBarrier>,
) {
    for barrier in incoming {
        if let Some(held) = existing
            .iter_mut()
            .find(|held| held.resource == barrier.resource)
        {
            held.after = held.after.union(barrier.after);
            continue;
        }
        let is_texture = barrier.resource.is_texture();
        if !barrier.before.writes()
            && !barrier.after.writes()
            && barrier.before.resolved(is_texture).kind()
                == barrier.after.resolved(is_texture).kind()
        {
            continue;
        }
        existing.push(barrier);
    }
}
