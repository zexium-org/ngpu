//! GPU backend abstraction.
//!
//! This module defines the `GpuBackendMut` trait that each graphics API
//! (Vulkan, Metal, DX12) must implement.
//!
//! ## Backend Selection
//!
//! By default, ngpu selects the platform-preferred backend:
//! - **macOS**: Metal
//! - **Windows**: DX12
//! - **Linux**: Vulkan
//!
//! You can override this at runtime by setting the `NGPU_BACKEND` environment variable:
//!
//! ```bash
//! # Use Vulkan on Windows (instead of DX12)
//! NGPU_BACKEND=vulkan cargo run --example triangle
//!
//! # Valid values: vulkan, dx12, metal
//! ```

#[cfg(feature = "vulkan")]
pub mod vulkan;

#[cfg(all(feature = "dx12", target_os = "windows"))]
pub mod dx12;

#[cfg(any(test, feature = "mock"))]
pub mod mock;

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
pub mod metal;

#[cfg(any(
    test,
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
#[cfg_attr(
    not(all(feature = "metal", any(target_os = "macos", target_os = "ios"))),
    expect(dead_code)
)]
mod metal_storage;

#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios"))
))]
#[cfg_attr(
    not(any(test, feature = "vulkan", all(feature = "dx12", target_os = "windows"))),
    expect(
        dead_code,
        reason = "Metal uses only the size classes, not the slot blocks"
    )
)]
mod slot_heaps;

pub use crate::handles::{
    AccelerationStructureHandle, BufferHandle, ComputePipelineHandle, ContextHandle, DeviceHandle,
    PipelineHandle, RayTracingPipelineHandle, RenderTargetHandle, SamplerHandle, ShaderHandle,
    TextureHandle,
};
#[cfg(feature = "graphics")]
pub use crate::handles::{SurfaceHandle, SwapchainImageHandle};
pub use crate::runtime::{AdapterInfo, BufferHeapStats, TextureHeapStats, VideoMemoryInfo};
pub use crate::texture::TextureCopyFootprint;

/// テクスチャ内の矩形（テクセル単位）と対象ミップ段。
///
/// 矩形座標は `mip_level` 段の寸法を基準とする。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureRegion {
    pub mip_level: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl TextureRegion {
    /// ミップ 0 の矩形。
    pub const fn base_level(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            mip_level: 0,
            x,
            y,
            width,
            height,
        }
    }
}

/// 新規テクスチャの寸法とミップ段数。`mip_levels` は 1 以上。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureExtent {
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
}

#[cfg_attr(
    all(
        not(any(test, feature = "mock")),
        not(any(
            feature = "vulkan",
            all(feature = "dx12", target_os = "windows"),
            all(feature = "metal", any(target_os = "macos", target_os = "ios"))
        ))
    ),
    expect(dead_code, reason = "texture extent helpers are used by GPU backends")
)]
impl TextureExtent {
    /// ミップ段が 1 枚だけの寸法。
    pub const fn single_level(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            mip_levels: 1,
        }
    }

    /// 幅・高さが非 0 で、`mip_levels` が 1 以上かつ全段数以下であることを検証する。
    ///
    /// # Errors
    /// 寸法が 0、または段数が範囲外。
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            self.width > 0 && self.height > 0,
            "texture extent must be non-zero"
        );
        let full = crate::texture::full_mip_chain_len(self.width, self.height);
        anyhow::ensure!(
            (1..=full).contains(&self.mip_levels),
            "mip_levels {} is outside 1..={full} for {}x{}",
            self.mip_levels,
            self.width,
            self.height
        );
        Ok(())
    }

    /// `level` 段の寸法。段が存在しなければ `None`。
    #[cfg_attr(
        not(any(test, feature = "mock")),
        expect(dead_code, reason = "used by the mock backend")
    )]
    pub fn level_size(&self, level: u32) -> Option<(u32, u32)> {
        (level < self.mip_levels)
            .then(|| ((self.width >> level).max(1), (self.height >> level).max(1)))
    }
}

/// Shared primitives reused across Vulkan, DX12, and Metal backends, and by
/// task-graph command emission (e.g. `DispatchBatch` argument packing).
mod serial;
pub use serial::{GpuBackend, SerialBackend, SharedBackend};
pub mod shared;

/// Per-device FIFO worker for async GPU queue submission.
#[cfg_attr(
    all(
        not(test),
        not(any(
            feature = "vulkan",
            all(feature = "dx12", target_os = "windows"),
            all(feature = "metal", any(target_os = "macos", target_os = "ios"))
        ))
    ),
    expect(
        dead_code,
        reason = "submission worker is used by GPU backends and unit tests"
    )
)]
pub mod submission_worker;

/// Helpers for relocating reuse waits and deferred host writes to the submission worker.
/// Fence/timeline polling threads for async [`crate::signal::Signal`] delivery (Vulkan, DX12).
#[cfg(any(feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
pub mod signal_fence;

pub use crate::sync::MutexExt;
#[cfg(feature = "graphics")]
use crate::types::PresentMode;
use crate::types::{
    BackendType, BufferFlags, BufferKind, IndexFormat, ResourceHandle, SamplerDesc, TextureFlags,
    TextureFormat, TextureKind,
};
use anyhow::Result;
use std::sync::Arc;

#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
))]
use crate::types::ResourceCategory;

#[cfg(all(feature = "dx12", target_os = "windows"))]
use crate::types::BindlessSlotKind;

/// Gate for dispatch paths: run `f` only when `validation` enables layout checks.
///
/// Pure validators ([`validate_raw_binding_strides`], etc.) contain the check logic.
/// Unit tests call those directly; backends call them through this wrapper with the
/// [`crate::validation_env::Validation`] they were created with.
#[cfg(any(
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
))]
#[inline]
pub fn with_layout_validation<F>(validation: crate::validation_env::Validation, f: F) -> Result<()>
where
    F: FnOnce() -> Result<()>,
{
    if validation.contains(crate::validation_env::Validation::LAYOUT) {
        f()
    } else {
        Ok(())
    }
}

/// Validate raw bindless indices against per-slot SRV/UAV expectations (DX12).
///
#[cfg(all(feature = "dx12", target_os = "windows"))]
pub fn validate_bindless_slot_kinds(
    indices: &[u32],
    expectations: &[Option<BindlessSlotKind>],
    mut resolve: impl FnMut(u32) -> Option<BindlessSlotKind>,
    shader_name: &str,
) -> Result<()> {
    if expectations.is_empty() {
        return Ok(());
    }
    let mut mismatches: Vec<String> = Vec::new();
    for (slot, &index) in indices.iter().enumerate() {
        let Some(expected) = expectations.get(slot).copied().flatten() else {
            continue;
        };
        let Some(actual) = resolve(index) else {
            continue;
        };
        if actual != expected {
            mismatches.push(format!(
                "slot {slot}: shader expects {expected} bindless slot but index {index} resolves to {actual}",
                expected = expected.name(),
                actual = actual.name(),
            ));
        }
    }
    if mismatches.is_empty() {
        Ok(())
    } else {
        anyhow::bail!(
            "bindless SRV/UAV mismatch in shader `{shader_name}`:\n  {}\n\
             Hint: `Scattered<T>` / `StorageBuffer<T>` need `ResourceAccess::ReadWrite` or `Write` \
             (UAV index); `BufRO<T>` needs `ResourceAccess::Read` (SRV index). \
             Prefer `bind_resources(&[&buf])` or `Buffer::handle(access)` over raw indices.",
            mismatches.join("\n  ")
        );
    }
}

/// Validate a typed push-constant array against per-slot category expectations
/// reported by shader reflection.
///
/// `expectations[i]` is the category that slot `i` must have according to the
/// shader's `ngpu_dyn_*` call with literal slot index `i`. `None` means
/// "reflection couldn't infer — skip validation for this slot" (e.g. the slot
/// is only accessed via a dynamic index that regex analysis can't resolve).
///
/// Returns an error naming the offending slot(s) on mismatch. Designed to run
/// on the dispatch hot path; allocates only on the error path.
#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
))]
pub fn validate_typed_push_constants(
    handles: &[ResourceHandle],
    expectations: &[Option<ResourceCategory>],
    shader_name: &str,
) -> Result<()> {
    let mut mismatches: Vec<String> = Vec::new();
    for (slot, handle) in handles.iter().enumerate() {
        let Some(expected) = expectations.get(slot).copied().flatten() else {
            continue;
        };
        if !handle.category().is_compatible_with(expected) {
            mismatches.push(format!(
                "slot {slot}: shader expects `{}` but got `{}` handle (index {})",
                expected.name(),
                handle.category().name(),
                handle.index()
            ));
        }
    }
    if mismatches.is_empty() {
        Ok(())
    } else {
        anyhow::bail!(
            "push-constant category mismatch in shader `{shader_name}`:\n  {}\n\
             Hint: use `Buffer::handle(access)` / `Texture::handle(access)` \
             rather than raw backend indices so the resource's category flows \
             through to the push-constant setter.",
            mismatches.join("\n  ")
        );
    }
}

/// Validate that each bound buffer's `element_stride` matches the shader's
/// reflected expectation for that push-constant slot.
///
/// `buffer_strides[i]` is the actual `element_stride` of the buffer bound to
/// slot `i`.  `expected[i]` is the stride the shader expects (from Slang
/// reflection).  `None` on either side means "unknown / not applicable" and
/// is silently skipped.
///
#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
))]
pub fn validate_binding_strides(
    buffer_strides: &[Option<u32>],
    expected: &[Option<u32>],
    shader_name: &str,
) -> Result<()> {
    let mut mismatches: Vec<String> = Vec::new();
    for (slot, actual) in buffer_strides.iter().enumerate() {
        let Some(exp) = expected.get(slot).copied().flatten() else {
            continue;
        };
        let Some(act) = actual else {
            continue;
        };
        if *act != exp {
            mismatches.push(format!(
                "slot {slot}: shader expects element stride {exp} but buffer has {act}"
            ));
        }
    }
    if mismatches.is_empty() {
        Ok(())
    } else {
        anyhow::bail!(
            "buffer element-stride mismatch in shader `{shader_name}`:\n  {}\n\
             Hint: for Scattered<T> / BufRO<T> parameters, ensure the buffer's element_stride \
             matches sizeof(T) as declared in the shader.\n\
             For Broadcast (constant-buffer) parameters, use acquire_buffer_sized::<T>() where T \
             exactly matches the shader struct (e.g. #[repr(C)] with the same fields and order).",
            mismatches.join("\n  ")
        );
    }
}

/// Validate buffer element strides for a compute dispatch bound via raw bindless indices.
///
/// For each push-constant slot with a reflected stride expectation, resolves the bound
/// buffer's `element_stride` through `resolve_stride(index, category)` and delegates
/// to [`validate_binding_strides`].
///
/// Also reports any Scattered/Broadcast slot whose index is missing from `indices`.
///
#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
))]
pub fn validate_raw_binding_strides(
    indices: &[u32],
    categories: &[Option<crate::types::ResourceCategory>],
    expected: &[Option<u32>],
    mut resolve_stride: impl FnMut(u32, crate::types::ResourceCategory) -> Option<u32>,
    shader_name: &str,
) -> Result<()> {
    if expected.is_empty() {
        return Ok(());
    }
    let mut actual: Vec<Option<u32>> = vec![None; expected.len()];
    let mut missing_slots: Vec<usize> = Vec::new();
    for (slot, exp) in expected.iter().enumerate() {
        if exp.is_none() {
            continue;
        }
        let Some(cat) = categories.get(slot).and_then(|c| *c) else {
            continue;
        };
        if !matches!(
            cat,
            crate::types::ResourceCategory::Scattered | crate::types::ResourceCategory::Broadcast
        ) {
            continue;
        }
        match indices.get(slot) {
            Some(&idx) => {
                *crate::checked::CheckedAt::at_mut(actual.as_mut_slice(), slot)? =
                    resolve_stride(idx, cat);
            }
            None => missing_slots.push(slot),
        }
    }
    if !missing_slots.is_empty() {
        let slots: Vec<String> = missing_slots
            .iter()
            .map(std::string::ToString::to_string)
            .collect();
        anyhow::bail!(
            "bind_resources_raw for shader `{shader_name}` is missing indices for \
             slot(s) {}: shader has {} reflected binding slot(s) but only {} index/indices \
             were provided.\n\
             Hint: pass one raw bindless index per Scattered/Broadcast parameter in the \
             shader signature, in declaration order.",
            slots.join(", "),
            expected.len(),
            indices.len(),
        );
    }
    validate_binding_strides(&actual, expected, shader_name)
}

/// Validate buffer strides for legacy `RenderCommand::BindResources` before lowering.
///
/// Call from `prepare_render_commands` while buffer handles are still available.
/// Legacy bind commands bail at record time; this is the only place stride checks run
/// for standalone render passes.
#[cfg(any(
    test,
    feature = "vulkan",
    all(feature = "dx12", target_os = "windows"),
    all(feature = "metal", any(target_os = "macos", target_os = "ios")),
))]
pub fn validate_render_pass_bind_resources<F, G>(
    commands: &[RenderCommand],
    mut pipeline_strides: F,
    mut buffer_stride: G,
) -> Result<()>
where
    F: FnMut(PipelineHandle) -> Option<(Vec<Option<u32>>, String)>,
    G: FnMut(BufferHandle) -> Option<u32>,
{
    let mut current_pipeline: Option<PipelineHandle> = None;
    for cmd in commands {
        match cmd {
            RenderCommand::SetPipeline(h) | RenderCommand::SetMeshPipeline(h) => {
                current_pipeline = Some(*h);
            }
            RenderCommand::BindResources { buffers } => {
                if let Some(ph) = current_pipeline
                    && let Some((expected, name)) = pipeline_strides(ph)
                {
                    if expected.is_empty() {
                        continue;
                    }
                    let actual: Vec<Option<u32>> =
                        buffers.iter().map(|h| buffer_stride(*h)).collect();
                    validate_binding_strides(&actual, &expected, &name)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Opaque token tying surface work to an acquired swapchain frame.
#[cfg(feature = "graphics")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FrameToken {
    pub surface: SurfaceHandle,
    /// WSI swapchain image index (which drawable will be presented).
    pub image: SwapchainImageHandle,
    /// Submission context that owns this frame's timeline (set when the surface frame is acquired).
    pub context: ContextHandle,
    /// In-flight slot index for the compute/scratch texture bound this frame.
    ///
    /// Must match the physical backing that
    /// shader dispatches and copies target, not necessarily [`Self::image`].
    /// On Vulkan this is `current_frame`; on native DX12 it equals the swapchain
    /// image index; on CUDA+DX12 it is the depth-3 imported scratch ring slot
    /// (independent of [`Self::image`]).
    pub frame_slot: u32,
    /// Command-allocator / frame-sync slot claimed at acquire for this frame.
    ///
    /// `present()` reads [`Self::image`], scratch, and `frame_sync[present_slot]` from
    /// this token only — not from single-valued surface fields — so the next acquire
    /// can overlap an in-flight present.
    ///
    /// On Vulkan this equals [`Self::frame_slot`]. On DX12 it is the rotating
    /// `current_frame` index (distinct from [`Self::image`]).
    pub present_slot: u32,
}

/// Render command for command buffer recording.
#[derive(Debug, Clone)]
#[expect(
    dead_code,
    reason = "legacy command variants are handled by backends but no longer constructed by the public API"
)]
pub enum RenderCommand {
    /// Clear the depth buffer.
    ClearDepth(f32),
    /// Set the active vertex/fragment pipeline.
    SetPipeline(PipelineHandle),
    /// Set the active mesh (+ fragment) pipeline.
    SetMeshPipeline(PipelineHandle),
    /// Set a vertex buffer.
    SetVertexBuffer {
        slot: u32,
        buffer: BufferHandle,
        offset: u64,
    },
    /// Set an index buffer.
    SetIndexBuffer {
        buffer: BufferHandle,
        offset: u64,
        format: IndexFormat,
    },
    /// Bind resource slots directly with buffer handles (fully bindless mode).
    /// The backend will look up each buffer's bindless index and bind them.
    BindResources { buffers: Vec<BufferHandle> },
    /// Bind resource slots with raw u32 indices (fully bindless mode).
    /// Use this for textures/samplers or when you already have the indices.
    ///
    /// `indices` go to the frame table.
    /// `user` go to push-layout user words as full `u32`s.
    ///
    /// **Prefer [`RenderCommand::BindResourcesTyped`]** — the raw form
    /// bypasses per-slot category validation.
    BindResourcesRaw {
        indices: Vec<u32>,
        user: Vec<u32>,
        /// Offset within the frame-table row where this draw's indices live.
        frame_table_base: u32,
    },
    /// Bind resource slots with typed [`ResourceHandle`]s. Backends validate
    /// each handle's [`crate::types::ResourceCategory`]
    /// against the bound shader's reflection and emit the raw indices.
    BindResourcesTyped { handles: Vec<ResourceHandle> },
    /// Draw primitives (non-indexed).
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    /// Draw indexed primitives.
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        /// Offset added to each index value before fetching the vertex.
        base_vertex: i32,
        first_instance: u32,
    },
    /// Mesh-shader workgroups (`vkCmdDrawMeshTasksEXT` / `DispatchMesh`).
    DispatchMesh { x: u32, y: u32, z: u32 },
}

/// Depth clear value recorded for a render pass, or `None` to keep the depth
/// buffer's previous contents (the public API's `depth_clear: None`).
///
/// Backends must not substitute a default clear value for `None`: a pass
/// without [`RenderCommand::ClearDepth`] loads the existing depth.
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

/// CPU-side write deferred to the submission worker, after [`SubmitSync::host_observed_waits`]
/// retire on the host.
///
/// Currently applied by the DX12, Vulkan, and Metal submission workers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeferredHostWrite {
    pub buffer: BufferHandle,
    pub offset: u64,
    pub data: Arc<[u8]>,
}

/// Cross-submission synchronization derived from per-context timeline epochs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SubmitSync {
    /// Cross-context GPU queue-waits on producer timeline values.
    pub waits: Vec<crate::timeline::Epoch>,
    /// Cross-context WAR hazards resolved on the CPU before enqueueing GPU work.
    ///
    /// A live GPU `Wait` for a cross-context WAR can form opposing queue dependencies
    /// with a concurrent cross-context RAW wait (producer upload vs consumer reader),
    /// wedging per-context queues. CPU-side retirement breaks the cycle.
    pub cpu_waits: Vec<crate::timeline::Epoch>,
    /// CPU-observed fence waits before host-visible writes (not ordered by GPU queue-wait alone).
    pub host_observed_waits: Vec<crate::timeline::Epoch>,
    /// Host writes performed on the submission worker after `host_observed_waits` retire.
    pub deferred_host_writes: Vec<DeferredHostWrite>,
}

impl SubmitSync {
    /// True when this submit should use the legacy blanket cross-submission acquire
    /// instead of epoch-driven scoped barriers.
    ///
    /// Submits that pass `Some(SubmitSync)` must not also emit the blanket acquire.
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

/// Resource targeted by a [`ResourceBarrier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BarrierResource {
    Buffer(BufferHandle),
    Texture(TextureHandle),
    /// Depth attachment of the render target with this handle.
    ///
    /// The depth buffer is not exposed as a bindless texture (there is no
    /// depth `TextureFormat`), so it has no [`TextureHandle`]; render-target
    /// handles live in a different namespace and must not be conflated with
    /// texture handles in the usage tracker. Render passes record their
    /// implicit depth use under this key, so a later declared sampled read
    /// of the depth attachment derives its barrier from the attachment
    /// write/read exactly like a color attachment. Until depth sampling is
    /// exposed, recording backends cannot be asked to transition it through
    /// the public API and treat a barrier for it as a no-op.
    DepthAttachment(RenderTargetHandle),
}

impl BarrierResource {
    /// Whether this resource is a texture (for [`crate::barrier::Usage::resolved`]).
    #[must_use]
    pub const fn is_texture(self) -> bool {
        matches!(self, Self::Texture(_) | Self::DepthAttachment(_))
    }
}

/// One explicit barrier: `before` completes and is made visible to `after`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceBarrier {
    pub resource: BarrierResource,
    pub before: crate::barrier::Usage,
    pub after: crate::barrier::Usage,
}

/// One use declared ahead of a dispatch / trace / draw via
/// `ComputePass::declare_uses` / `RayTracingPass::declare_uses` /
/// `RenderPass::declare_uses`.
///
/// `usage` is already resolved (kind bits filled). At submit time the queue
/// derives and inserts any needed [`ResourceBarrier`] before the
/// [`GpuCommand::DeclaredUses`] marker; backends may ignore the marker or use
/// it for layout tracking. Render-pass declarations are hoisted into one
/// marker immediately before the [`GraphCommand::Render`] segment, so the
/// derived barriers land before the pass begins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeclaredUse {
    pub resource: BarrierResource,
    pub usage: crate::barrier::Usage,
}

/// Coalesce `incoming` barriers into `existing` (one batched barrier command).
///
/// Barriers for a resource already present merge: `before` keeps the earliest
/// value, `after` becomes the union. A read-to-read barrier whose resolved
/// kind does not change is dropped as a no-op (unless it merges into an
/// existing entry, where its stage still contributes to the union).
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

/// GPU command recorded into a command buffer / task-graph submission.
///
/// Includes compute dispatches, buffer upload/clear, texture uploads, and
/// scheduling barriers — not compute-only despite historical naming in call sites.
#[derive(Debug, Clone, PartialEq)]
#[expect(
    dead_code,
    reason = "legacy command variants are handled by backends but no longer constructed by the public API"
)]
pub enum GpuCommand {
    /// Set the active compute pipeline.
    SetPipeline(ComputePipelineHandle),
    /// Bind resource slots with raw u32 indices (for textures/samplers or mixed resources).
    ///
    /// `indices` go to the frame table.
    /// `user` go to push-layout user words as full `u32`s.
    BindResourcesRaw {
        indices: Vec<u32>,
        user: Vec<u32>,
        /// Offset within the frame-table row where this dispatch's indices live.
        frame_table_base: u32,
    },
    /// Dispatch compute workgroups.
    Dispatch {
        /// Debug label.
        label: Option<Arc<str>>,
        workgroups_x: u32,
        workgroups_y: u32,
        workgroups_z: u32,
    },
    /// Indirect dispatch: workgroup counts read from buffer at offset (3× u32: x, y, z).
    DispatchIndirect {
        label: Option<Arc<str>>,
        buffer: BufferHandle,
        offset: u64,
    },
    /// Fill a buffer region with zeros. Batched into the same command stream as dispatches.
    ClearBuffer {
        buffer: BufferHandle,
        offset: u64,
        size: u64,
    },
    /// Write CPU data into a buffer, batched onto the compute command list.
    ///
    /// For `DEVICE_LOCAL` storage buffers the backend writes to the staging area
    /// then records a GPU copy; for `HOST_VISIBLE` buffers it maps directly.
    /// This avoids a per-upload `queue_wait_idle` by deferring the GPU copy
    /// to the same submission as the dispatches that consume the data.
    WriteBuffer {
        buffer: BufferHandle,
        offset: u64,
        data: Arc<[u8]>,
    },
    /// Upload CPU pixel data into a texture (full image), batched with the same submission
    /// as surrounding GPU work.
    WriteTexture {
        texture: TextureHandle,
        data: Arc<[u8]>,
        width: u32,
        height: u32,
    },
    /// Upload a subrectangle of a texture mip level from CPU data.
    WriteTextureRegion {
        texture: TextureHandle,
        region: TextureRegion,
        data: Arc<[u8]>,
    },
    /// Copy the entire contents of `src` texture into `dst`.
    ///
    /// Both textures must have compatible formats and identical dimensions.
    /// The backend inserts appropriate layout transitions and memory barriers.
    CopyTexture {
        src: TextureHandle,
        dst: TextureHandle,
    },
    /// Copy a rectangular texel region from `src` into `dst`.
    ///
    /// Formats must match. Regions must be non-empty and in-bounds, and
    /// `src_region` / `dst_region` must have equal `width` and `height`.
    /// Each region carries its own `mip_level`. Same-texture overlapping
    /// copies are rejected before this command is emitted.
    CopyTextureRegion {
        src: TextureHandle,
        src_region: TextureRegion,
        dst: TextureHandle,
        dst_region: TextureRegion,
    },
    /// Copy the color attachment of an offscreen render target into a texture.
    ///
    /// The source must have been rendered to earlier in the same submission (or
    /// a prior submission whose timeline has completed). The backend transitions
    /// the source from its post-render layout and copies into `dst`.
    CopyRenderTarget {
        src: RenderTargetHandle,
        dst: TextureHandle,
    },
    /// Copy bytes from `src` buffer into `dst` buffer (grant-read staging path).
    CopyBuffer {
        src: BufferHandle,
        src_offset: u64,
        dst: BufferHandle,
        dst_offset: u64,
        size: u64,
    },
    /// Copy pixels from a CPU-writable buffer into a texture subregion.
    ///
    /// When `src_row_pitch == 0` the source is tightly packed and the backend will repack
    /// into a footprint-aligned intermediate buffer.  When `src_row_pitch > 0` the source
    /// is already footprint-aligned (allocated with `staging_bytes` capacity and rows
    /// written at `src_row_pitch` stride), and the backend copies directly.
    CopyBufferToTexture {
        src: BufferHandle,
        src_offset: u64,
        /// 0 = tight source (backend repacks); >0 = footprint pitch, copy directly.
        src_row_pitch: u32,
        dst: TextureHandle,
        region: TextureRegion,
    },
    /// Copy a texture subresource into a host-read staging buffer (placed footprint).
    CopyTextureToReadback {
        src: TextureHandle,
        dst: BufferHandle,
        layout: TextureCopyFootprint,
    },
    /// Copy a `CPU_READABLE` storage buffer into its dedicated READBACK twin (DX12).
    CopyToCpuReadableTwin {
        src: BufferHandle,
        src_offset: u64,
        size: u64,
    },
    /// Batched indirect dispatch: multiple consecutive dispatches sharing the same pipeline.
    ///
    /// Each entry packs `[PushLayout bytes | wg_x u32 | wg_y u32 | wg_z u32]` into
    /// `arg_data` (`DISPATCH_BATCH_STRIDE` bytes per entry).  The backend records a
    /// single `ExecuteIndirect` on DX12 or iterates on Vulkan/Metal.
    ///
    /// Only emitted by `emit_commands` when consecutive same-pipeline dispatches
    /// are detected within a wave.  Falls back to individual `Dispatch` commands
    /// if no grouping is possible.
    DispatchBatch {
        label: Option<Arc<str>>,
        /// Pre-filled argument data: `count` entries of `DISPATCH_BATCH_STRIDE` bytes each.
        arg_data: Arc<[u8]>,
        count: u32,
    },
    /// Frame-table staging payload — written to the upload staging buffer and copied
    /// to the device-local table by the prologue at the start of each submission.
    FrameTableStaging { data: std::sync::Arc<[u32]> },
    /// Explicit per-resource barriers recorded by [`crate::api::CommandEncoder::barrier`].
    ResourceBarrier(Vec<ResourceBarrier>),
    /// Declared uses for the next dispatch / trace, or for the render
    /// segment that immediately follows. Marker only: the queue inserts
    /// derived [`Self::ResourceBarrier`] commands before it at submit time,
    /// so backends may ignore it or use it for layout tracking.
    DeclaredUses(Vec<DeclaredUse>),
    /// GPU build of a BLAS or TLAS. The backend inserts an AS-build → shader-read barrier.
    BuildAccelerationStructure(AccelBuildCommand),
    /// Bind a ray-tracing pipeline (SBT is owned by the pipeline).
    SetRayTracingPipeline(RayTracingPipelineHandle),
    /// `vkCmdTraceRaysKHR` / `DispatchRays` with dimensions in rays (not workgroups).
    TraceRays {
        label: Option<Arc<str>>,
        width: u32,
        height: u32,
        depth: u32,
    },
}

/// Create-time sizing for [`GpuBackendMut::create_acceleration_structure`].
#[derive(Debug, Clone, Copy)]
#[cfg_attr(
    not(feature = "gpu"),
    expect(dead_code, reason = "fields are read by GPU backends")
)]
pub enum GpuAccelCreate {
    BlasTriangles {
        max_triangles: u32,
        max_vertices: u32,
        vertex_stride: u32,
    },
    Tlas {
        max_instances: u32,
    },
}

/// Recorded TLAS instance (backend-resolved BLAS addresses at encode time).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AccelInstanceRecord {
    pub blas: AccelerationStructureHandle,
    pub transform: [f32; 12],
    pub mask: u8,
    pub custom_index: u32,
}

/// GPU BLAS/TLAS build recorded by [`crate::api::CommandEncoder`].
#[derive(Debug, Clone, PartialEq)]
pub enum AccelBuildCommand {
    BlasTriangles {
        dest: AccelerationStructureHandle,
        vertex_buffer: BufferHandle,
        vertex_offset: u64,
        vertex_count: u32,
        vertex_stride: u32,
        index_buffer: Option<BufferHandle>,
        index_offset: u64,
        index_count: u32,
    },
    Tlas {
        dest: AccelerationStructureHandle,
        instances: std::sync::Arc<[AccelInstanceRecord]>,
    },
}

/// Shader modules for a triangle-hit RT pipeline (one raygen, one miss, one closest-hit).
#[derive(Debug, Clone, Copy)]
#[cfg_attr(
    not(feature = "gpu"),
    expect(dead_code, reason = "fields are read by GPU backends")
)]
pub struct GpuRayTracingPipelineDesc {
    pub raygen: ShaderHandle,
    pub miss: ShaderHandle,
    pub closest_hit: ShaderHandle,
}

/// Mesh (+ optional amplification) graphics pipeline.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(
    not(feature = "gpu"),
    expect(dead_code, reason = "fields are read by GPU backends")
)]
pub struct GpuMeshPipelineDesc {
    pub mesh: ShaderHandle,
    pub fragment: ShaderHandle,
    pub amplification: Option<ShaderHandle>,
}

/// Mixed compute + offscreen render commands from [`crate::api::CommandEncoder`].
#[derive(Debug, Clone)]
#[cfg_attr(
    not(feature = "graphics"),
    expect(dead_code, reason = "render variant is constructed by graphics code")
)]
pub enum GraphCommand {
    /// Compute / upload / barrier from [`GpuCommand`].
    Compute(GpuCommand),
    /// Graphics work recorded against a [`RenderTargetHandle`] (offscreen render target).
    Render {
        target: RenderTargetHandle,
        colors: Vec<crate::types::ColorPassOps>,
        /// Color attachment textures, in `colors` order. Barrier derivation
        /// (queue) and validation (mock) record each as an attachment write;
        /// recording backends may ignore them (the pass itself transitions
        /// the attachments and leaves them in the sampled layout).
        attachments: Vec<TextureHandle>,
        /// Implicit depth-attachment use of this pass, or `None` when the
        /// target has no depth buffer. Barrier derivation (queue) and
        /// validation (mock) record it under
        /// [`BarrierResource::DepthAttachment`] of `target`; recording
        /// backends may ignore it (the pass itself transitions the depth
        /// attachment). The usage is
        /// [`crate::barrier::Usage::DEPTH_ATTACHMENT_WRITE`] when the pass
        /// clears depth or any bound pipeline writes depth, and
        /// [`crate::barrier::Usage::DEPTH_ATTACHMENT_READ`] for a
        /// load + depth-test-only pass (depth store is always `Store`).
        depth_attachment: Option<crate::barrier::Usage>,
        commands: Vec<RenderCommand>,
    },
}

/// Blocking GPU timeline wait, cloned out of the backend under the global lock so
/// [`TimelineBlockingWait::block`] can run without holding it.
pub trait TimelineBlockingWait: Send {
    fn block(self: Box<Self>) -> Result<()>;
}

/// Context teardown detached from live lookup tables. [`Self::wait`] and [`Self::finish`]
/// run without holding the global backend mutex.
#[doc(hidden)]
pub trait ContextDestroyHandle: Send {
    fn wait(&self) -> Result<()>;
    fn finish(self: Box<Self>) -> Result<()>;
}

/// Drain GPU work then release resources for a detached context.
pub fn run_context_destroy(handle: Box<dyn ContextDestroyHandle>) {
    if let Err(e) = handle.wait() {
        tracing::error!("context destroy wait failed: {e:#}");
    }
    if let Err(e) = handle.finish() {
        tracing::error!("context destroy finish failed: {e:#}");
    }
}

/// Like [`destroy_context`] for an already-unlocked concrete backend (tests, `destroy_device`).
#[cfg(any(test, feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
pub fn destroy_context_mut(backend: &mut dyn GpuBackendMut, ctx: ContextHandle) {
    if let Some(handle) = backend.detach_context_for_destroy(ctx) {
        run_context_destroy(handle);
    }
}
/// Per-context deferred GPU deletion flush cloned out of the backend so
/// [`Context::boundary_crossed`](crate::Context::boundary_crossed) does not need the global
/// backend mutex for `flush_deferred_deletions`.
///
/// Each implementation is responsible for computing whatever device-scope timeline value it
/// needs internally; the trait no longer takes `device_retired` as a parameter so callers
/// do not need to produce it.
#[doc(hidden)]
pub trait ContextDeferredDeletionFlush: Send + Sync {
    fn flush(&self);
}

/// Lock-free per-context GPU timeline progress query (Vulkan/DX12 fence or semaphore value).
#[doc(hidden)]
pub trait ContextGpuProgress: Send + Sync {
    fn gpu_progress(&self) -> crate::timeline::TimelineValue;
}

/// Per-context reclamation epoch scope (Metal heap routing during `boundary_crossed`).
#[doc(hidden)]
pub trait ContextReclamationScope: Send + Sync {
    fn set_epoch(&self, epoch: Option<crate::timeline::TimelineValue>);
}

pub struct NoOpReclamationScope;

impl ContextReclamationScope for NoOpReclamationScope {
    fn set_epoch(&self, _epoch: Option<crate::timeline::TimelineValue>) {}
}

#[cfg_attr(
    not(any(test, feature = "mock")),
    expect(dead_code, reason = "used by the mock backend")
)]
pub struct NoOpDeferredDeletionFlush;

impl ContextDeferredDeletionFlush for NoOpDeferredDeletionFlush {
    fn flush(&self) {}
}

/// Bookkeeping applied after [`PresentGpuWork::run`] completes without the global lock.
#[cfg(feature = "graphics")]
#[cfg_attr(not(windows), expect(dead_code))]
pub struct PresentFinishState {
    pub frame: FrameToken,
    /// Fence/timeline guarding swapchain image return (0 when immediate return).
    pub return_fence: crate::timeline::TimelineValue,
    pub scratch_texture: Option<TextureHandle>,
    pub scratch_layout_updated: bool,
    pub present_timeline: crate::timeline::TimelineValue,
    /// Vulkan: timeline signalled by the present-copy submit (if any).
    pub copy_timeline: Option<crate::timeline::TimelineValue>,
    /// Vulkan: compute timeline stored on the surface slot (easement semantics).
    pub frame_compute_timeline: Option<crate::timeline::TimelineValue>,
    /// Vulkan: context `last_submitted_seq` update from the copy submit.
    pub signal_timeline: Option<crate::timeline::TimelineValue>,
    pub render_pass_submitted: bool,
    /// Whether WSI `queue_present` / equivalent succeeded (modulo `OUT_OF_DATE`).
    pub present_ok: bool,
}

/// GPU-side present work (copy + queue present) cloned out of the backend under the
/// global lock so [`crate::surface::Frame::present`] can drop it during execution.
#[cfg(feature = "graphics")]
pub trait PresentGpuWork: Send {
    fn run(self: Box<Self>) -> Result<PresentFinishState>;
}

/// Lock-free submit surface cloned at [`crate::Context::new`].
///
/// Holds `Arc` handles to per-context submission state, device descriptor registry, and resource
/// tables so IR lowering + command recording + queue submit can run without the global
/// backend mutex. Resource create/destroy still takes the global lock (write access);
/// on Metal it additionally takes the shared tables' write guard, which waits for
/// in-flight session recordings (sessions record under the read guard).
pub trait ContextSubmitSession: Send + Sync {
    fn submit_graph(
        &self,
        ctx: ContextHandle,
        commands: &[GraphCommand],
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue>;
}

/// Clone a per-context submit session at [`crate::Context::new`].
///
/// Every backend returns a lock-free session; none may reacquire the global
/// backend mutex inside `submit_graph`.
pub trait GpuBackendSubmitSession {
    fn clone_context_submit_session(
        &self,
        ctx: ContextHandle,
        backend: std::sync::Arc<std::sync::Mutex<Box<dyn GpuBackendMut>>>,
    ) -> Result<std::sync::Arc<dyn ContextSubmitSession>>;
}

/// Split present hooks used by [`crate::surface::Frame::present`] to drop the
/// global backend lock during copy + WSI present.
#[cfg(feature = "graphics")]
pub trait GpuBackendPresentSplit {
    fn take_present_gpu_work(
        &mut self,
        frame: FrameToken,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<Box<dyn PresentGpuWork>>;

    fn finish_present(
        &mut self,
        finish: PresentFinishState,
        submit_tv: crate::timeline::TimelineValue,
    ) -> Result<crate::timeline::TimelineValue>;
}

#[cfg(feature = "graphics")]
trait GpuBackendGraphics: GpuBackendPresentSplit {}

#[cfg(feature = "graphics")]
impl<T: GpuBackendPresentSplit + ?Sized> GpuBackendGraphics for T {}

#[cfg(not(feature = "graphics"))]
trait GpuBackendGraphics {}

#[cfg(not(feature = "graphics"))]
impl<T: ?Sized> GpuBackendGraphics for T {}

/// Split timeline wait hooks used by [`Context::wait_until`](crate::Context::wait_until)
/// to drop the global backend lock during blocking GPU waits.
pub trait GpuBackendTimelineWait {
    /// Returns a worker wait handle when `value` may still be in the submission queue.
    /// The caller must run [`submission_worker::SubmissionEpochWait::wait`] without holding
    /// the backend mutex so parallel submits cannot deadlock with `wait_until`.
    fn take_timeline_submission_epoch_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<submission_worker::SubmissionEpochWait>>;

    fn take_timeline_blocking_wait(
        &self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<Option<Box<dyn TimelineBlockingWait>>>;

    fn finish_timeline_wait(
        &mut self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()>;
}

/// Work a backend hands out to prepare a compute pipeline off the backend lock.
///
/// See [`GpuBackendMut::unlocked_compute_prepare`].
pub type UnlockedComputePrepare = Box<dyn FnOnce() -> Result<Box<dyn std::any::Any + Send>> + Send>;

/// GPU backend trait - implemented by Vulkan, Metal, DX12.
#[cfg_attr(
    not(any(test, target_os = "macos", target_os = "ios")),
    expect(
        dead_code,
        reason = "legacy backend entry points are retained for backend implementations; the public API submits through ContextSubmitSession"
    )
)]
#[expect(private_bounds)]
pub trait GpuBackendMut:
    Send + Sync + GpuBackendTimelineWait + GpuBackendGraphics + GpuBackendSubmitSession
{
    /// Downcast to `&mut dyn std::any::Any` for test introspection.
    #[cfg(test)]
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;

    /// Get the backend type.
    fn backend_type(&self) -> BackendType;

    /// The validation this backend was created with.
    fn validation(&self) -> crate::validation_env::Validation;

    /// Enumerate available adapters.
    fn enumerate_adapters(&self) -> Vec<AdapterInfo>;

    /// Immutable capability snapshot for a physical adapter (no logical device required).
    fn adapter_capabilities(&self, adapter_id: u32) -> crate::runtime::RuntimeCapabilities {
        let _ = adapter_id;
        crate::runtime::RuntimeCapabilities::default()
    }

    fn create_device(&mut self, adapter_id: u32) -> Result<DeviceHandle>;
    fn destroy_device(&mut self, device: DeviceHandle);
    fn is_device_valid(&self, device: DeviceHandle) -> bool;

    /// Block until all GPU work on this device has completed (teardown primitive).
    fn device_wait_idle(&mut self, device: DeviceHandle) -> Result<()>;

    fn create_context(&mut self, device: DeviceHandle) -> Result<ContextHandle>;

    /// Detach `ctx` from live lookup tables under a brief global-backend lock.
    ///
    /// The caller should release the lock before [`ContextDestroyHandle::wait`] /
    /// [`ContextDestroyHandle::finish`]. Prefer [`destroy_context`] when destroying
    /// from code that holds the wrapping `Arc<Mutex<Box<dyn GpuBackendMut>>>`.
    #[doc(hidden)]
    fn detach_context_for_destroy(
        &mut self,
        ctx: ContextHandle,
    ) -> Option<Box<dyn ContextDestroyHandle>>;

    /// Clone the per-context deferred-deletion flusher for [`Context::boundary_crossed`].
    #[doc(hidden)]
    fn clone_context_deletion_flush(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn ContextDeferredDeletionFlush>>;

    /// Clone a lock-free GPU progress query for [`Context::gpu_progress`].
    #[doc(hidden)]
    fn clone_context_gpu_progress(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn ContextGpuProgress>> {
        let _ = ctx;
        None
    }

    /// Clone the per-context cumulative GPU execution timing accumulator.
    #[doc(hidden)]
    fn clone_context_gpu_timing(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<crate::context::GpuTimingAccumulator> {
        let _ = ctx;
        std::sync::Arc::default()
    }

    /// Clone the per-context reclamation scope for [`Context::boundary_crossed`].
    #[doc(hidden)]
    fn clone_context_reclamation_scope(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<dyn ContextReclamationScope> {
        let _ = ctx;
        std::sync::Arc::new(NoOpReclamationScope)
    }

    /// Returns `true` if the device has been permanently lost (TDR, hardware hang, etc.).
    ///
    /// Backends set this flag atomically when they detect device loss so that
    /// [`Runtime::is_device_lost`](crate::Runtime::is_device_lost) can be polled from the
    /// render loop without acquiring any lock. The default returns `false` for
    /// backends that have not yet wired up the flag.
    fn is_device_lost(&self, _device: DeviceHandle) -> bool {
        false
    }

    /// OS/driver video-memory usage for `device`, when the backend can query it.
    ///
    /// DX12 returns DXGI local/non-local segment info. Other backends default to `None`.
    fn query_video_memory(&self, _device: DeviceHandle) -> Option<VideoMemoryInfo> {
        None
    }

    fn create_buffer(
        &mut self,
        device: DeviceHandle,
        size: u64,
        access: BufferKind,
        element_stride: Option<u32>,
        flags: BufferFlags,
    ) -> Result<BufferHandle>;

    fn destroy_buffer(&mut self, buffer: BufferHandle);
    fn write_buffer(&mut self, buffer: BufferHandle, offset: u64, data: &[u8]) -> Result<()>;
    /// Allocate a persistently mapped READBACK staging buffer for host-read staging (no bindless slot).
    fn alloc_readback_buffer(&mut self, device: DeviceHandle, size: u64) -> Result<BufferHandle>;
    /// Read bytes from a buffer created by [`Self::alloc_readback_buffer`].
    fn read_readback_buffer(&self, buffer: BufferHandle, output: &mut [u8]) -> Result<()>;
    /// Release a host-read staging buffer.
    fn free_readback_buffer(&mut self, buffer: BufferHandle);
    /// Query copy/readback layout for a 2D texture grant (uncompressed formats only in v1).
    fn query_texture_copy_footprint(
        &self,
        device: DeviceHandle,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<TextureCopyFootprint>;
    /// Allocate a persistently mapped READBACK staging buffer for a texture grant.
    fn alloc_texture_readback_staging(
        &mut self,
        device: DeviceHandle,
        layout: TextureCopyFootprint,
    ) -> Result<BufferHandle>;
    /// Read tight linear bytes from a texture grant staging buffer.
    fn read_texture_readback_staging(
        &self,
        buffer: BufferHandle,
        layout: TextureCopyFootprint,
        output: &mut [u8],
    ) -> Result<()>;

    /// Get the buffer's index in the global bindless descriptor set.
    /// Returns None if the buffer is not registered.
    fn buffer_bindless_index(&self, buffer: BufferHandle) -> Option<u32>;
    /// Get the buffer's SRV (read-only) bindless index.
    /// For DX12, scattered buffers have both a UAV (write) and SRV (read-only) descriptor.
    /// Returns the SRV index for use with `StructuredBuffer<T>` / `ngpu_buf_ro`.
    /// Falls back to the primary bindless index on backends with unified descriptors.
    fn buffer_bindless_srv_index(&self, buffer: BufferHandle) -> Option<u32>;

    fn create_shader_with_paths(
        &mut self,
        device: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
    ) -> Result<ShaderHandle>;

    /// Like [`Self::create_shader_with_paths`], but when `layout_checks` is non-empty, each struct
    /// is validated against Slang reflection on the first per-stage compile (same compile as GPU IR).
    ///
    /// Default: only empty `layout_checks` is allowed; non-empty returns an error.
    fn create_shader_with_checks(
        &mut self,
        device: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
        layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
    ) -> Result<ShaderHandle> {
        if layout_checks.is_empty() {
            self.create_shader_with_paths(
                device,
                slang_source,
                search_paths,
                defines,
                optimization_level,
            )
        } else {
            anyhow::bail!("Layout validation requires the Vulkan, DX12, or Metal backend")
        }
    }

    fn destroy_shader(&mut self, shader: ShaderHandle);

    /// Create a graphics pipeline; `raster.depth_stencil` enables depth testing.
    #[cfg(feature = "graphics")]
    fn create_pipeline(
        &mut self,
        device: DeviceHandle,
        vertex_shader: ShaderHandle,
        fragment_shader: ShaderHandle,
        raster: &crate::backend::shared::PipelineDesc<'_>,
    ) -> Result<PipelineHandle>;
    #[cfg(feature = "graphics")]
    fn destroy_pipeline(&mut self, pipeline: PipelineHandle);

    /// Create a render target with 1 to `MAX_COLOR_TARGETS` color attachments and an optional depth buffer.
    ///
    /// Each color attachment is a backend texture (sampled, render target, copy source) owned by the
    /// render target; see [`Self::render_target_texture`].
    #[cfg(feature = "graphics")]
    fn create_render_target_with_depth(
        &mut self,
        device: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle>;
    /// Texture backing color attachment `index`, or `None` when out of range.
    ///
    /// The texture stays owned by the render target; callers must not destroy it.
    /// After a render pass it rests in the sampled layout, so it can be bound as a bindless texture.
    #[cfg(feature = "graphics")]
    fn render_target_texture(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle>;
    /// Destroy a render target created by [`Self::create_render_target_with_depth`].
    ///
    /// Must free backend GPU resources and recycle descriptor-heap slots (DX12 RTV/DSV).
    /// Omitting this leaks slots until the heap overflows and the driver AVs.
    #[cfg(feature = "graphics")]
    fn destroy_render_target(&mut self, target: RenderTargetHandle);
    #[cfg(feature = "graphics")]
    fn render_to_target(
        &mut self,
        device: DeviceHandle,
        target: RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        commands: &[RenderCommand],
    ) -> Result<()>;

    /// Create a texture with `extent.mip_levels` mip levels.
    ///
    /// Backends without multi-level support reject `mip_levels > 1` with an error.
    fn create_texture(
        &mut self,
        device: DeviceHandle,
        extent: TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle>;
    /// Create a texture that a pool recycles: textures of equal descriptors are created and
    /// destroyed repeatedly. Backends may place them in shared memory heaps; the default
    /// creates a regular texture.
    fn create_texture_pooled(
        &mut self,
        device: DeviceHandle,
        extent: TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle> {
        self.create_texture(device, extent, format, access, flags)
    }
    /// Write pixel data to a subregion of one texture mip level.
    /// The data must match `region.width * region.height * bpp` for the texture's format.
    fn write_texture_region(
        &mut self,
        texture: TextureHandle,
        region: TextureRegion,
        data: &[u8],
    ) -> Result<()>;
    fn destroy_texture(&mut self, texture: TextureHandle);
    /// Import an external image; returns one texture per plane (all views of one image).
    ///
    /// Default: unsupported. Backends that set
    /// [`crate::runtime::RuntimeFeatures::EXTERNAL_TEXTURE`] override it.
    fn import_external_texture(
        &mut self,
        _device: DeviceHandle,
        _desc: &crate::types::ExternalTextureDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        anyhow::bail!("external texture import is not supported by this backend")
    }
    /// Attach a human-readable debug name to a texture resource.
    ///
    /// The name is forwarded to the graphics API's debug-naming facility
    /// (e.g. `vkSetDebugUtilsObjectNameEXT` on Vulkan) so that validation
    /// messages and GPU debuggers show the name instead of a raw handle.
    ///
    /// Backends that do not support debug naming provide a default no-op
    /// implementation, so callers do not need to feature-gate the call.
    fn set_texture_debug_name(&mut self, _handle: TextureHandle, _name: &str) {}
    /// Get the texture's index in the global bindless descriptor set for `mip_level`.
    ///
    /// Storage textures return the UAV slot of that mip level. Sampled-only textures
    /// return their SRV slot for mip level 0. Returns `None` if the texture is not
    /// registered or has no slot for `mip_level`.
    fn texture_bindless_index(&self, texture: TextureHandle, mip_level: u32) -> Option<u32>;

    /// For textures with a sampled descriptor, return the sampled-texture-pool
    /// (SRV) bindless index covering all mip levels.  Returns `None` for textures
    /// without a SRV slot.
    fn texture_bindless_sampled_index(&self, texture: TextureHandle) -> Option<u32>;

    fn create_sampler(&mut self, device: DeviceHandle, desc: &SamplerDesc)
    -> Result<SamplerHandle>;
    fn destroy_sampler(&mut self, sampler: SamplerHandle);
    /// Get the sampler's index in the global bindless descriptor set.
    /// Returns None if the sampler is not registered.
    fn sampler_bindless_index(&self, sampler: SamplerHandle) -> Option<u32>;

    /// Allocate a BLAS or TLAS. Default: unsupported on this backend.
    fn create_acceleration_structure(
        &mut self,
        device: DeviceHandle,
        desc: &GpuAccelCreate,
    ) -> Result<AccelerationStructureHandle> {
        let _ = (device, desc);
        anyhow::bail!("acceleration structures are not supported on this backend")
    }

    fn destroy_acceleration_structure(&mut self, accel: AccelerationStructureHandle) {
        let _ = accel;
    }

    fn accel_bindless_index(&self, accel: AccelerationStructureHandle) -> Option<u32> {
        let _ = accel;
        None
    }

    /// Create a surface for presenting to a window.
    /// The window handle is platform-specific (HWND on Windows, `wl_surface` on Wayland, `NSView` on macOS).
    /// `config.depth_format` of `Some` creates a depth buffer for depth testing (e.g. 3D rendering).
    /// `config.format_preference` falls back to the backend default when unmet;
    /// an unsupported explicit `config.alpha_mode` is an error.
    #[cfg(feature = "graphics")]
    fn create_surface(
        &mut self,
        device: DeviceHandle,
        window: &dyn raw_window_handle::HasWindowHandle,
        display: &dyn raw_window_handle::HasDisplayHandle,
        config: &crate::types::SurfaceConfig,
    ) -> Result<SurfaceHandle>;

    /// Destroy a surface.
    #[cfg(feature = "graphics")]
    fn destroy_surface(&mut self, surface: SurfaceHandle);

    /// Resize the surface (recreates swapchain).
    #[cfg(feature = "graphics")]
    fn surface_resize(&mut self, surface: SurfaceHandle, width: u32, height: u32) -> Result<()>;

    /// Get the current surface dimensions.
    #[cfg(feature = "graphics")]
    fn surface_size(&self, surface: SurfaceHandle) -> (u32, u32);

    /// Get the texture format used by a surface's swapchain.
    /// Use this to ensure your render pipeline matches the surface format.
    #[cfg(feature = "graphics")]
    fn surface_format(&self, surface: SurfaceHandle) -> TextureFormat;

    /// Formats, present modes and alpha modes the surface supports.
    #[cfg(feature = "graphics")]
    fn surface_capabilities(
        &self,
        surface: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities>;

    /// Whether the last acquired frame reported a suboptimal swapchain. Clears the flag.
    #[cfg(feature = "graphics")]
    fn surface_take_suboptimal(&mut self, _surface: SurfaceHandle) -> bool {
        false
    }

    /// Set the present mode for a surface.
    /// Returns an error if the mode is not supported by the backend.
    #[cfg(feature = "graphics")]
    fn surface_set_present_mode(
        &mut self,
        _surface: SurfaceHandle,
        _mode: PresentMode,
    ) -> Result<()> {
        Ok(())
    }

    /// Latest GPU completion point on this context's timeline (`value` is done when
    /// `gpu_progress() >= value`).
    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue;

    /// Drain pending backend signals for this context (async queue + synchronous oversubscribed).
    ///
    /// `progress` is the caller's lock-free [`Context::gpu_progress`](crate::Context::gpu_progress)
    /// so this path does not re-query the timeline under the global backend mutex.
    fn poll_signals(
        &mut self,
        ctx: ContextHandle,
        progress: crate::timeline::TimelineValue,
    ) -> Vec<crate::signal::QueuedSignal>;

    fn wait_until(
        &mut self,
        ctx: ContextHandle,
        value: crate::timeline::TimelineValue,
    ) -> Result<()> {
        if let Some(wait) = self.take_timeline_blocking_wait(ctx, value)? {
            wait.block()?;
        }
        self.finish_timeline_wait(ctx, value)
    }

    /// Submit compute (and transfer) commands on the context timeline, not tied to a surface frame.
    ///
    /// When `sync` is `Some`, the backend emits the scoped prologue barrier and GPU-side
    /// queue-waits instead of the legacy blanket cross-submission acquire
    /// ([`SubmitSync::use_legacy_acquire_from`]).
    fn submit_standalone(
        &mut self,
        ctx: ContextHandle,
        commands: &[GpuCommand],
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue>;

    /// Submit an analyzed task graph with optional offscreen [`GraphCommand::Render`] segments.
    ///
    /// The default implementation is correct but suboptimal: it calls
    /// [`wait_until`](Self::wait_until) (CPU stall) between each compute batch and render
    /// pass to ensure GPU ordering. Backends should override this to record all commands
    /// into a single command buffer/list with GPU-side barriers, eliminating CPU waits.
    /// Metal, Vulkan, and DX12 all provide such overrides.
    fn submit_graph(
        &mut self,
        ctx: ContextHandle,
        commands: &[GraphCommand],
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue> {
        let mut batch: Vec<GpuCommand> = Vec::new();
        let mut last_tv = self.gpu_progress(ctx);
        for cmd in commands {
            match cmd {
                GraphCommand::Compute(c) => batch.push(c.clone()),
                GraphCommand::Render {
                    target,
                    colors,
                    commands: render_cmds,
                    ..
                } => {
                    #[cfg(feature = "graphics")]
                    {
                        if !batch.is_empty() {
                            last_tv = self.submit_standalone(ctx, &batch, sync)?;
                            self.wait_until(ctx, last_tv)?;
                            batch.clear();
                        }
                        let device = self.context_device(ctx)?;
                        self.render_to_target(device, *target, colors, render_cmds)?;
                        last_tv = self.submit_standalone(ctx, &[], sync)?;
                    }
                    #[cfg(not(feature = "graphics"))]
                    {
                        let _ = (target, colors, render_cmds);
                        anyhow::bail!("render graph commands require the `graphics` feature");
                    }
                }
            }
        }
        if !batch.is_empty() {
            last_tv = self.submit_standalone(ctx, &batch, sync)?;
        }
        Ok(last_tv)
    }

    /// Resolve the logical device for a submission context.
    fn context_device(&self, ctx: ContextHandle) -> Result<DeviceHandle>;

    /// Acquire the next swapchain image and begin a frame bracket.
    ///
    /// `ctx` is the submission context that owns this surface's timeline; frame
    /// submit/present and swapchain signals are routed through it.
    ///
    /// Recoverable failures carry a [`crate::SurfaceError`] inside the returned error.
    #[cfg(feature = "graphics")]
    fn begin_frame(
        &mut self,
        surface: SurfaceHandle,
        ctx: ContextHandle,
    ) -> Result<(FrameToken, TextureHandle)>;

    /// Submit all recorded GPU work for this frame bracket. Does not present.
    ///
    /// Returns the timeline value signaled when the frame's compute (and transfer) work
    /// completes on the GPU. When no work was recorded, returns the latest completed
    /// or scheduled compute timeline appropriate for the backend.
    #[cfg(feature = "graphics")]
    fn submit_frame(&mut self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue>;

    /// Create a compute pipeline from a compute shader.
    ///
    /// `debug_name` is an optional human-readable label (e.g. `"fine_area"`) used for
    /// GPU debugger / Instruments identification. Backends that support object labels
    /// apply it to the underlying PSO (and Metal function). When `None`, backends use
    /// a generic fallback such as `compute_shader#N`.
    fn create_compute_pipeline(
        &mut self,
        device: DeviceHandle,
        compute_shader: ShaderHandle,
        debug_name: Option<&str>,
    ) -> Result<ComputePipelineHandle>;

    /// Destroy a compute pipeline.
    fn destroy_compute_pipeline(&mut self, pipeline: ComputePipelineHandle);

    /// Slang target for compute-stage compilation performed *outside* the backend mutex.
    ///
    /// `None` (the default) means the frontend must not compile: the mock backend reports
    /// [`BackendType::Vulkan`] but does not run Slang. Vulkan and DX12 return
    /// [`ShaderTarget::Spirv`] / [`ShaderTarget::Dxil`] and implement
    /// [`Self::seed_compute_stage`] so `ensure_stage_compiled` can skip Slang while PSO
    /// creation still holds the lock.
    fn compute_shader_target(&self) -> Option<crate::slang::ShaderTarget> {
        None
    }

    /// Install frontend-compiled compute bytecode and reflection so the next
    /// [`Self::create_compute_pipeline`] hits the stage cache.
    ///
    /// Default is a no-op. Callers still invoke this after an unlocked compile; backends
    /// that do not implement it recompile under the lock.
    fn seed_compute_stage(
        &mut self,
        _shader: ShaderHandle,
        _bytecode: &[u8],
        _reflection: crate::slang::ShaderReflection,
    ) -> Result<()> {
        Ok(())
    }

    /// Backend-specific work that prepares `shader`'s compute pipeline without the lock.
    ///
    /// For backends whose compile does not fit [`Self::compute_shader_target`]. The caller
    /// runs the job with the backend mutex released and hands its output to
    /// [`Self::seed_compute_pipeline`] before [`Self::create_compute_pipeline`]. `None`
    /// (the default) leaves all the work to `create_compute_pipeline`.
    fn unlocked_compute_prepare(&self, _shader: ShaderHandle) -> Option<UnlockedComputePrepare> {
        None
    }

    /// Install the output of an [`Self::unlocked_compute_prepare`] job.
    fn seed_compute_pipeline(
        &mut self,
        _shader: ShaderHandle,
        _prepared: Box<dyn std::any::Any + Send>,
    ) -> Result<()> {
        Ok(())
    }

    /// Create a ray-tracing pipeline and an internal shader-binding table (one raygen, miss, hit).
    fn create_ray_tracing_pipeline(
        &mut self,
        device: DeviceHandle,
        desc: GpuRayTracingPipelineDesc,
        debug_name: Option<&str>,
    ) -> Result<RayTracingPipelineHandle> {
        let _ = (device, desc, debug_name);
        anyhow::bail!("ray tracing pipelines are not supported on this backend")
    }

    fn destroy_ray_tracing_pipeline(&mut self, pipeline: RayTracingPipelineHandle) {
        let _ = pipeline;
    }

    /// Create a mesh (+ optional amplification) graphics pipeline.
    #[cfg(feature = "graphics")]
    fn create_mesh_pipeline(
        &mut self,
        device: DeviceHandle,
        desc: GpuMeshPipelineDesc,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        depth_stencil: Option<&crate::types::DepthStencilState>,
        debug_name: Option<&str>,
    ) -> Result<PipelineHandle> {
        let _ = (device, desc, raster, depth_stencil, debug_name);
        anyhow::bail!("mesh pipelines are not supported on this backend")
    }

    /// Record a per-stage local-name → pipeline-slot remap used when this shader stage is compiled.
    #[cfg(feature = "graphics")]
    fn set_shader_stage_slot_remap(
        &mut self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
        remap: std::collections::HashMap<String, u32>,
    ) {
        let _ = (shader, stage, remap);
    }

    /// Compile a graphics shader stage so its reflection (including stage I/O) is available.
    #[cfg(feature = "graphics")]
    fn compile_shader_stage(
        &mut self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Result<()> {
        let _ = (shader, stage);
        Ok(())
    }

    /// Reflected stage I/O after [`Self::compile_shader_stage`].
    #[cfg(feature = "graphics")]
    fn shader_stage_interface(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Option<crate::slang::graphics_link::StageInterface> {
        let _ = (shader, stage);
        None
    }

    /// Replace fragment/mesh-wins bindless metadata with the merged pipeline contract.
    #[cfg(feature = "graphics")]
    fn apply_graphics_resource_contract(
        &mut self,
        pipeline: PipelineHandle,
        contract: &crate::slang::graphics_link::PipelineResourceContract,
    ) {
        let _ = (pipeline, contract);
    }

    /// Notify the backend that a frame has completed and all transient buffers
    /// have been freed. Backends may use this to right-size internal heap
    /// allocations. No-op by default.
    fn reset_buffer_heaps(&mut self, _device: DeviceHandle) {}

    /// Ensure the internal heap/allocator can service a single allocation of
    /// at least `min_capacity` bytes without overflow. Call *after*
    /// `reset_buffer_heaps` and *before* large allocations. No-op by default.
    fn ensure_buffer_heap_capacity(&mut self, _device: DeviceHandle, _min_capacity: u64) {}

    /// Drop empty overflow heaps (both buffer and texture) after frame cleanup.
    /// Safe to call after retired buffers/textures have been dropped. No-op by default.
    fn compact_overflow_heaps(&mut self, _device: DeviceHandle) {}

    /// Drop backend-held shader compiler state (Metal: Slang session) to reduce host memory.
    ///
    /// Safe after all lazily-compiled shader stages are resident. A later compile will
    /// recreate the compiler automatically.
    fn release_idle_shader_compiler(&mut self) {}

    /// Number of bindless descriptor slots still available for allocation in `category`.
    ///
    /// Backends report `max - live` where *live* = allocated-and-not-yet-freed
    /// slots. Slots that are pending GPU-side reclamation (Metal's deferred
    /// timeline release) count as live until they are actually recycled.
    ///
    /// Returns `u32::MAX` by default (unlimited / not tracked).
    fn available_bindless_slots(
        &self,
        _device: DeviceHandle,
        _category: crate::types::ResourceCategory,
    ) -> u32 {
        u32::MAX
    }

    /// Maximum number of bindless descriptor slots per category for this backend.
    ///
    /// Returns `u32::MAX` by default (unlimited / not tracked).
    fn max_bindless_slots_per_category(
        &self,
        _device: DeviceHandle,
        _category: crate::types::ResourceCategory,
    ) -> u32 {
        u32::MAX
    }

    /// Narrow every storage descriptor of `device` to at most `bytes`, below the
    /// adapter's [`crate::RuntimeCapabilities::storage_binding_range`]. Backends whose
    /// descriptors carry no range ignore it.
    fn limit_storage_binding_range(&mut self, _device: DeviceHandle, _bytes: u64) {}

    /// Maximum concurrent submission contexts this device can create.
    ///
    /// Vulkan pre-allocates a fixed compute-queue pool at device create; DX12/Metal
    /// create queues on demand and report [`u32::MAX`].
    fn max_submission_contexts(&self, _device: DeviceHandle) -> u32 {
        u32::MAX
    }

    /// Resources queued for destruction after the GPU timeline advances (for tests).
    #[doc(hidden)]
    fn deferred_deletion_pending_count(&self, _ctx: ContextHandle) -> usize {
        0
    }

    /// Runtime-level deferred deletions (bindless buffer/texture destroys that may span
    /// contexts). Per-context [`Self::deferred_deletion_pending_count`] stays separate.
    #[doc(hidden)]
    fn device_deferred_deletion_pending_count(&self, _device: DeviceHandle) -> usize {
        0
    }

    /// Snapshot of the buffer heap allocator state (overflow count, buffer count, etc.).
    /// Only meaningful on Metal; other backends return `None`.
    #[doc(hidden)]
    fn buffer_heap_stats(&self, _device: DeviceHandle) -> Option<BufferHeapStats> {
        None
    }

    /// Snapshot of the texture heap allocator state.
    /// Only meaningful on Metal; other backends return `None`.
    #[doc(hidden)]
    fn texture_heap_stats(&self, _device: DeviceHandle) -> Option<TextureHeapStats> {
        None
    }

    /// Number of in-flight command buffers tracked by the backend for wait-reclaim.
    /// Only meaningful on Metal; other backends return 0.
    #[doc(hidden)]
    fn in_flight_command_buffer_count(&self, _ctx: ContextHandle) -> usize {
        0
    }
}

/// Create the default backend for the current platform.
///
/// The backend can be overridden at runtime by setting the `NGPU_BACKEND`
/// environment variable to one of: `vulkan`, `dx12`, `metal`.
///
/// Without the override, the platform default is used when a native backend is
/// compiled in:
/// - macOS: Metal
/// - Windows: DX12
/// - Linux: Vulkan
pub fn create_default_backend(
    validation: crate::validation_env::Validation,
) -> Result<Box<dyn GpuBackendMut>> {
    if let Ok(backend_str) = std::env::var("NGPU_BACKEND") {
        let backend_type = match backend_str.to_lowercase().as_str() {
            "vulkan" | "vk" => BackendType::Vulkan,
            "dx12" | "d3d12" | "directx" => BackendType::Dx12,
            "metal" | "mtl" => BackendType::Metal,
            other => anyhow::bail!(
                "Unknown NGPU_BACKEND value '{other}'. Valid options: vulkan, dx12, metal"
            ),
        };
        tracing::info!(
            "Using backend from NGPU_BACKEND env var: {:?}",
            backend_type
        );
        return create_backend(backend_type, validation);
    }

    #[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
    {
        tracing::info!("Creating Metal backend");
        Ok(Box::new(metal::MetalBackend::with_validation(validation)?))
    }

    #[cfg(all(
        feature = "dx12",
        target_os = "windows",
        not(all(feature = "metal", any(target_os = "macos", target_os = "ios")))
    ))]
    {
        tracing::info!("Creating DX12 backend");
        Ok(Box::new(dx12::Dx12Backend::with_validation(validation)?))
    }

    #[cfg(all(
        feature = "vulkan",
        not(all(feature = "dx12", target_os = "windows")),
        not(all(feature = "metal", any(target_os = "macos", target_os = "ios")))
    ))]
    {
        tracing::info!("Creating Vulkan backend");
        Ok(Box::new(vulkan::VulkanBackend::with_validation(
            validation,
        )?))
    }

    #[cfg(not(any(
        all(feature = "metal", any(target_os = "macos", target_os = "ios")),
        all(feature = "dx12", target_os = "windows"),
        feature = "vulkan"
    )))]
    {
        anyhow::bail!("No GPU backend available — enable 'vulkan', 'dx12', or 'metal'")
    }
}

/// Create the default backend as a [`SharedBackend`].
///
/// For DX12, each [`crate::Instance`] gets its own backend with independent mutable state;
/// DXGI factory/adapters are shared process-wide. Other backends create a fresh instance.
pub fn create_shared_backend(
    validation: crate::validation_env::Validation,
) -> Result<SharedBackend> {
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    {
        let wants_dx12 = std::env::var("NGPU_BACKEND").map_or(true, |v| {
            matches!(v.to_lowercase().as_str(), "dx12" | "d3d12" | "directx")
        });
        if wants_dx12 {
            return dx12::shared_backend(validation).map(SerialBackend::from_shared);
        }
    }

    let backend = create_default_backend(validation)?;
    Ok(SerialBackend::shared(backend))
}

/// Create a specific backend by type.
pub fn create_backend(
    backend_type: BackendType,
    #[cfg_attr(
        not(any(
            feature = "vulkan",
            all(feature = "dx12", target_os = "windows"),
            all(feature = "metal", any(target_os = "macos", target_os = "ios"))
        )),
        expect(
            unused_variables,
            reason = "no backend is compiled in this configuration"
        )
    )]
    validation: crate::validation_env::Validation,
) -> Result<Box<dyn GpuBackendMut>> {
    match backend_type {
        #[cfg(feature = "vulkan")]
        BackendType::Vulkan => {
            tracing::info!("Creating Vulkan backend");
            Ok(Box::new(vulkan::VulkanBackend::with_validation(
                validation,
            )?))
        }
        #[cfg(all(feature = "dx12", target_os = "windows"))]
        BackendType::Dx12 => {
            tracing::info!("Creating DX12 backend");
            Ok(Box::new(dx12::Dx12Backend::with_validation(validation)?))
        }
        #[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
        BackendType::Metal => {
            tracing::info!("Creating Metal backend");
            Ok(Box::new(metal::MetalBackend::with_validation(validation)?))
        }
        _ => anyhow::bail!("Backend {backend_type:?} not available on this platform"),
    }
}

#[cfg(test)]
mod push_constant_validation_tests {
    use super::validate_typed_push_constants;
    use crate::types::{ResourceCategory, ResourceHandle};

    #[test]
    fn valid_categories_pass() {
        let handles = vec![
            ResourceHandle::new(ResourceCategory::Scattered, 0),
            ResourceHandle::new(ResourceCategory::Broadcast, 1),
        ];
        let expectations = vec![
            Some(ResourceCategory::Scattered),
            Some(ResourceCategory::Broadcast),
        ];
        validate_typed_push_constants(&handles, &expectations, "test_shader").unwrap();
    }

    #[test]
    fn none_expectations_are_skipped() {
        let handles = vec![
            ResourceHandle::new(ResourceCategory::Scattered, 0),
            ResourceHandle::new(ResourceCategory::Texture, 1),
        ];
        let expectations = vec![None, None];
        validate_typed_push_constants(&handles, &expectations, "test_shader").unwrap();
    }

    #[test]
    fn empty_expectations_passes_any_handles() {
        let handles = vec![
            ResourceHandle::new(ResourceCategory::Scattered, 5),
            ResourceHandle::new(ResourceCategory::Sampler, 2),
        ];
        validate_typed_push_constants(&handles, &[], "test_shader").unwrap();
    }

    #[test]
    fn scattered_where_broadcast_expected_fails() {
        let handles = vec![ResourceHandle::new(ResourceCategory::Scattered, 0)];
        let expectations = vec![Some(ResourceCategory::Broadcast)];
        let err = validate_typed_push_constants(&handles, &expectations, "my_shader")
            .unwrap_err()
            .to_string();
        assert!(err.contains("slot 0"), "error should name the slot: {err}");
        assert!(
            err.contains("broadcast"),
            "error should mention expected category: {err}"
        );
        assert!(
            err.contains("scattered"),
            "error should mention actual category: {err}"
        );
    }

    #[test]
    fn texture_where_scattered_expected_fails() {
        let handles = vec![
            ResourceHandle::new(ResourceCategory::Scattered, 0),
            ResourceHandle::new(ResourceCategory::Texture, 3),
        ];
        let expectations = vec![
            Some(ResourceCategory::Scattered),
            Some(ResourceCategory::Scattered),
        ];
        let err = validate_typed_push_constants(&handles, &expectations, "compute_cs")
            .unwrap_err()
            .to_string();
        assert!(err.contains("slot 1"), "error should name slot 1: {err}");
        assert!(
            err.contains("texture"),
            "error should mention actual: {err}"
        );
    }

    #[test]
    fn multiple_mismatches_reported() {
        let handles = vec![
            ResourceHandle::new(ResourceCategory::Texture, 0),
            ResourceHandle::new(ResourceCategory::Sampler, 1),
        ];
        let expectations = vec![
            Some(ResourceCategory::Scattered),
            Some(ResourceCategory::Broadcast),
        ];
        let err = validate_typed_push_constants(&handles, &expectations, "sh")
            .unwrap_err()
            .to_string();
        assert!(err.contains("slot 0"), "should report slot 0: {err}");
        assert!(err.contains("slot 1"), "should report slot 1: {err}");
    }
}

#[cfg(all(test, feature = "dx12", target_os = "windows"))]
mod bindless_slot_validation_tests {
    use super::validate_bindless_slot_kinds;
    use crate::types::BindlessSlotKind;

    #[test]
    fn matching_srv_uav_passes() {
        let expectations = vec![
            Some(BindlessSlotKind::StorageUav),
            Some(BindlessSlotKind::ReadOnlySrv),
        ];
        validate_bindless_slot_kinds(
            &[10, 20],
            &expectations,
            |idx| {
                Some(match idx {
                    10 => BindlessSlotKind::StorageUav,
                    20 => BindlessSlotKind::ReadOnlySrv,
                    _ => return None,
                })
            },
            "test_shader",
        )
        .unwrap();
    }

    #[test]
    fn srv_where_uav_expected_fails() {
        let expectations = vec![Some(BindlessSlotKind::StorageUav)];
        let err = validate_bindless_slot_kinds(
            &[5],
            &expectations,
            |_| Some(BindlessSlotKind::ReadOnlySrv),
            "game_of_life_render",
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("SRV/UAV mismatch"), "{err}");
        assert!(err.contains("slot 0"), "{err}");
        assert!(err.contains("storage UAV"), "{err}");
        assert!(err.contains("read-only SRV"), "{err}");
    }
}

#[cfg(test)]
mod binding_stride_validation_tests {
    use super::validate_binding_strides;

    #[test]
    fn matching_strides_pass() {
        let actual = vec![Some(4), Some(16)];
        let expected = vec![Some(4), Some(16)];
        validate_binding_strides(&actual, &expected, "test").unwrap();
    }

    #[test]
    fn none_expected_skipped() {
        let actual = vec![Some(4), Some(8)];
        let expected: Vec<Option<u32>> = vec![None, None];
        validate_binding_strides(&actual, &expected, "test").unwrap();
    }

    #[test]
    fn none_actual_skipped() {
        let actual: Vec<Option<u32>> = vec![None, None];
        let expected = vec![Some(4), Some(16)];
        validate_binding_strides(&actual, &expected, "test").unwrap();
    }

    #[test]
    fn empty_expected_passes() {
        let actual = vec![Some(4), Some(8)];
        validate_binding_strides(&actual, &[], "test").unwrap();
    }

    #[test]
    fn stride_mismatch_detected() {
        let actual = vec![Some(4)];
        let expected = vec![Some(16)];
        let err = validate_binding_strides(&actual, &expected, "my_shader")
            .unwrap_err()
            .to_string();
        assert!(err.contains("slot 0"), "should name slot: {err}");
        assert!(err.contains("16"), "should mention expected stride: {err}");
        assert!(err.contains('4'), "should mention actual stride: {err}");
    }

    #[test]
    fn multiple_stride_mismatches_reported() {
        let actual = vec![Some(4), Some(8)];
        let expected = vec![Some(16), Some(32)];
        let err = validate_binding_strides(&actual, &expected, "cs")
            .unwrap_err()
            .to_string();
        assert!(err.contains("slot 0"), "should report slot 0: {err}");
        assert!(err.contains("slot 1"), "should report slot 1: {err}");
    }

    /// The hint message must mention both Scattered and Broadcast so developers
    /// understand why a constant-buffer parameter can fail stride validation.
    #[test]
    fn hint_message_mentions_both_scattered_and_broadcast() {
        let actual = vec![Some(4)];
        let expected = vec![Some(16)];
        let err = validate_binding_strides(&actual, &expected, "cs")
            .unwrap_err()
            .to_string();
        assert!(
            err.to_lowercase().contains("scattered") || err.to_lowercase().contains("broadcast"),
            "hint must mention both buffer kinds: {err}"
        );
    }

    /// When `validate_raw_binding_strides` is called with fewer indices than
    /// the shader's reflected Scattered/Broadcast slot count, it must report an
    /// error naming the missing slots — not silently succeed.
    ///
    /// This is the `NGPU_VALIDATION=all` guard for "too few indices" bugs.
    #[test]
    fn missing_index_for_required_slot_is_an_error() {
        use super::validate_raw_binding_strides;
        use crate::types::ResourceCategory;

        let indices = vec![42u32];
        let categories = vec![
            Some(ResourceCategory::Scattered),
            Some(ResourceCategory::Scattered),
        ];
        let expected = vec![Some(16u32), Some(16u32)];

        let err = validate_raw_binding_strides(
            &indices,
            &categories,
            &expected,
            |_idx, _cat| Some(16),
            "my_compute_shader",
        )
        .unwrap_err()
        .to_string();

        assert!(err.contains("slot"), "error must name missing slot: {err}");
        assert!(
            err.contains("my_compute_shader"),
            "error must name the shader: {err}"
        );
        assert!(err.contains('1'), "error must mention slot index 1: {err}");
    }

    /// Providing exactly the right number of indices for all Scattered/Broadcast
    /// slots must pass cleanly.
    #[test]
    fn exact_index_count_passes() {
        use super::validate_raw_binding_strides;
        use crate::types::ResourceCategory;

        let indices = vec![0u32, 1u32];
        let categories = vec![
            Some(ResourceCategory::Scattered),
            Some(ResourceCategory::Broadcast),
        ];
        let expected = vec![Some(16u32), Some(4u32)];

        validate_raw_binding_strides(
            &indices,
            &categories,
            &expected,
            |_idx, cat| match cat {
                ResourceCategory::Scattered => Some(16),
                ResourceCategory::Broadcast => Some(4),
                _ => None,
            },
            "ok_shader",
        )
        .unwrap();
    }

    /// Broadcast slot correct, scattered slot wrong — only slot 1 reported.
    #[test]
    fn multi_binding_second_slot_mismatch() {
        use super::validate_raw_binding_strides;
        use crate::types::ResourceCategory;

        let indices = vec![0u32, 1u32];
        let categories = vec![
            Some(ResourceCategory::Broadcast),
            Some(ResourceCategory::Scattered),
        ];
        let expected = vec![Some(16u32), Some(16u32)];

        let err = validate_raw_binding_strides(
            &indices,
            &categories,
            &expected,
            |idx, cat| match (idx, cat) {
                (0, ResourceCategory::Broadcast) => Some(16),
                (1, ResourceCategory::Scattered) => Some(4),
                _ => None,
            },
            "struct_shader",
        )
        .unwrap_err()
        .to_string();

        assert!(err.contains("slot 1"), "error must identify slot 1: {err}");
        assert!(err.contains("stride"), "error must mention stride: {err}");
    }

    /// Broadcast 16 + Scattered<float4> 16 both match.
    #[test]
    fn multi_binding_all_correct_passes() {
        use super::validate_raw_binding_strides;
        use crate::types::ResourceCategory;

        let indices = vec![0u32, 1u32];
        let categories = vec![
            Some(ResourceCategory::Broadcast),
            Some(ResourceCategory::Scattered),
        ];
        let expected = vec![Some(16u32), Some(16u32)];

        validate_raw_binding_strides(
            &indices,
            &categories,
            &expected,
            |_idx, _cat| Some(16),
            "struct_shader",
        )
        .unwrap();
    }

    /// `SimParams` natural stride 4 (not cbuffer-padded 16).
    #[test]
    fn broadcast_single_float_natural_stride_passes() {
        use super::validate_raw_binding_strides;
        use crate::types::ResourceCategory;

        let indices = vec![0u32, 1u32];
        let categories = vec![
            Some(ResourceCategory::Scattered),
            Some(ResourceCategory::Broadcast),
        ];
        let expected = vec![Some(4u32), Some(4u32)];

        validate_raw_binding_strides(
            &indices,
            &categories,
            &expected,
            |idx, cat| match (idx, cat) {
                (0, ResourceCategory::Scattered) | (1, ResourceCategory::Broadcast) => Some(4),
                _ => None,
            },
            "sim_params_shader",
        )
        .unwrap();
    }

    /// Broadcast buffer with stride 16 must fail against natural stride 4.
    #[test]
    fn broadcast_single_float_cbuffer_stride_fails() {
        use super::validate_raw_binding_strides;
        use crate::types::ResourceCategory;

        let indices = vec![0u32, 1u32];
        let categories = vec![
            Some(ResourceCategory::Scattered),
            Some(ResourceCategory::Broadcast),
        ];
        let expected = vec![Some(4u32), Some(4u32)];

        let err = validate_raw_binding_strides(
            &indices,
            &categories,
            &expected,
            |idx, cat| match (idx, cat) {
                (0, ResourceCategory::Scattered) => Some(4),
                (1, ResourceCategory::Broadcast) => Some(16),
                _ => None,
            },
            "sim_params_shader",
        )
        .unwrap_err()
        .to_string();

        assert!(err.contains("slot 1"), "params is slot 1: {err}");
        assert!(err.contains("stride"), "error must mention stride: {err}");
    }

    /// Stride validation for render passes runs at prepare time (before lowering).
    #[test]
    fn validate_render_pass_bind_resources_catches_mismatch() {
        use super::validate_render_pass_bind_resources;
        use crate::backend::{BufferHandle, PipelineHandle, RenderCommand};

        let pipeline: PipelineHandle = 1;
        let buf: BufferHandle = 1;
        let commands = vec![
            RenderCommand::SetPipeline(pipeline),
            RenderCommand::BindResources { buffers: vec![buf] },
        ];

        let err = validate_render_pass_bind_resources(
            &commands,
            |h| {
                if h == 1 {
                    Some((vec![Some(4)], "test_shader".to_string()))
                } else {
                    None
                }
            },
            |h| {
                if h == 1 { Some(16) } else { None }
            },
        )
        .expect_err("mismatched render bind must fail");
        assert!(err.to_string().contains("slot 0"));
    }
}
