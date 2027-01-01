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

    /// Global ordering key (kind, handle): submit lock order and the
    /// sort-then-linear-merge barrier passes share it.
    #[must_use]
    pub const fn sort_key(self) -> (u8, u64) {
        match self {
            Self::Buffer(handle) => (0, handle),
            Self::Texture(handle) => (1, handle),
            Self::DepthAttachment(handle) => (2, handle),
        }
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

fn barrier_is_no_op(barrier: &ResourceBarrier) -> bool {
    let is_texture = barrier.resource.is_texture();
    !barrier.before.writes()
        && !barrier.after.writes()
        && barrier.before.resolved(is_texture).kind() == barrier.after.resolved(is_texture).kind()
}

/// One incoming-only resource group: leading no-ops drop, the first real
/// barrier keeps its `before`, later barriers union into `after`.
fn take_incoming_group(
    next: &mut std::iter::Peekable<std::vec::IntoIter<ResourceBarrier>>,
) -> Option<ResourceBarrier> {
    let resource = next.peek()?.resource;
    let mut kept: Option<ResourceBarrier> = None;
    while let Some(barrier) = next.next_if(|b| b.resource == resource) {
        match &mut kept {
            Some(kept) => kept.after = kept.after.union(barrier.after),
            None if !barrier_is_no_op(&barrier) => kept = Some(barrier),
            None => {}
        }
    }
    kept
}

/// Coalesce into one batched barrier command: `before` keeps the earliest, `after` unions.
/// A read-to-read barrier with unchanged kind drops as a no-op unless merging
/// into an already-held entry; a dropped no-op does not become the held entry
/// for a later barrier on the same resource.
///
/// Sorts both sides by resource (stable, so within-resource order is the
/// arrival order the semantics above refer to), then merges linearly:
/// O((E+I) log(E+I)) instead of the O(E·I) scan. Output is in resource order.
pub fn coalesce_barriers(
    existing: &mut Vec<ResourceBarrier>,
    incoming: impl IntoIterator<Item = ResourceBarrier>,
) {
    let mut incoming: Vec<ResourceBarrier> = incoming.into_iter().collect();
    if incoming.is_empty() {
        return;
    }
    existing.sort_by_key(|barrier| barrier.resource.sort_key());
    incoming.sort_by_key(|barrier| barrier.resource.sort_key());

    let mut merged = Vec::with_capacity(existing.len() + incoming.len());
    let mut held = existing.drain(..).peekable();
    let mut next = incoming.into_iter().peekable();
    loop {
        match (held.peek(), next.peek()) {
            (None, None) => break,
            (Some(_), None) => merged.extend(held.by_ref()),
            (None, Some(_)) => {
                // Incoming-only group: drop leading no-ops, keep the first
                // real barrier's `before`, union the rest into `after`.
                merged.extend(take_incoming_group(&mut next));
            }
            (Some(held_barrier), Some(incoming_barrier)) => {
                match held_barrier
                    .resource
                    .sort_key()
                    .cmp(&incoming_barrier.resource.sort_key())
                {
                    std::cmp::Ordering::Less => {
                        if let Some(barrier) = held.next() {
                            merged.push(barrier);
                        }
                    }
                    std::cmp::Ordering::Greater => {
                        merged.extend(take_incoming_group(&mut next));
                    }
                    std::cmp::Ordering::Equal => {
                        let resource = held_barrier.resource;
                        let Some(mut kept) = held.next() else {
                            continue;
                        };
                        while let Some(duplicate) = held.next_if(|b| b.resource == resource) {
                            kept.after = kept.after.union(duplicate.after);
                        }
                        while let Some(barrier) = next.next_if(|b| b.resource == resource) {
                            kept.after = kept.after.union(barrier.after);
                        }
                        merged.push(kept);
                    }
                }
            }
        }
    }
    drop(held);
    drop(next);
    *existing = merged;
}

#[cfg(test)]
mod coalesce_tests {
    use super::{BarrierResource, ResourceBarrier, coalesce_barriers};
    use crate::barrier::Usage;

    fn barrier(resource: u64, before: Usage, after: Usage) -> ResourceBarrier {
        ResourceBarrier {
            resource: BarrierResource::Buffer(resource),
            before,
            after,
        }
    }

    #[test]
    fn merges_same_resource_keeping_earliest_before() {
        let mut existing = vec![barrier(
            2,
            Usage::COMPUTE_STORAGE_WRITE,
            Usage::COMPUTE_SAMPLED_READ,
        )];
        coalesce_barriers(
            &mut existing,
            [
                barrier(1, Usage::COPY_WRITE, Usage::COMPUTE_STORAGE_READ),
                barrier(2, Usage::COMPUTE_SAMPLED_READ, Usage::FRAGMENT_SAMPLED_READ),
                barrier(1, Usage::COMPUTE_STORAGE_READ, Usage::COPY_READ),
            ],
        );
        assert_eq!(
            existing,
            vec![
                barrier(
                    1,
                    Usage::COPY_WRITE,
                    Usage::COMPUTE_STORAGE_READ.union(Usage::COPY_READ),
                ),
                barrier(
                    2,
                    Usage::COMPUTE_STORAGE_WRITE,
                    Usage::COMPUTE_SAMPLED_READ.union(Usage::FRAGMENT_SAMPLED_READ),
                ),
            ]
        );
    }

    #[test]
    fn dropped_no_op_does_not_become_held_entry() {
        let mut existing = Vec::new();
        coalesce_barriers(
            &mut existing,
            [
                // Read->read, same kind: dropped, must not supply `before`.
                barrier(1, Usage::COMPUTE_SAMPLED_READ, Usage::FRAGMENT_SAMPLED_READ),
                barrier(1, Usage::COPY_READ, Usage::COMPUTE_STORAGE_WRITE),
            ],
        );
        assert_eq!(
            existing,
            vec![barrier(1, Usage::COPY_READ, Usage::COMPUTE_STORAGE_WRITE)]
        );
    }

    #[test]
    fn no_op_merges_into_held_entry() {
        let mut existing = vec![barrier(
            1,
            Usage::COMPUTE_STORAGE_WRITE,
            Usage::COMPUTE_SAMPLED_READ,
        )];
        coalesce_barriers(
            &mut existing,
            [barrier(
                1,
                Usage::COMPUTE_SAMPLED_READ,
                Usage::FRAGMENT_SAMPLED_READ,
            )],
        );
        assert_eq!(
            existing,
            vec![barrier(
                1,
                Usage::COMPUTE_STORAGE_WRITE,
                Usage::COMPUTE_SAMPLED_READ.union(Usage::FRAGMENT_SAMPLED_READ),
            )]
        );
    }
}
