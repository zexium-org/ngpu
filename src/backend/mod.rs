//! GPU backend abstraction: the `GpuBackendMut` trait each API (Vulkan, Metal, DX12) implements.
//! Platform default backend (macOS Metal, Windows DX12, Linux Vulkan); override with
//! `NGPU_BACKEND=vulkan|dx12|metal`.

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

/// Texture rectangle in texels plus mip level; coordinates are in that level's dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureRegion {
    pub mip_level: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl TextureRegion {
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

/// New texture dimensions; `mip_levels` is at least 1.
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
    pub const fn single_level(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            mip_levels: 1,
        }
    }

    /// # Errors
    /// Zero dimension, or `mip_levels` outside `1..=full chain`.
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

    #[cfg_attr(
        not(any(test, feature = "mock")),
        expect(dead_code, reason = "used by the mock backend")
    )]
    pub fn level_size(&self, level: u32) -> Option<(u32, u32)> {
        (level < self.mip_levels)
            .then(|| ((self.width >> level).max(1), (self.height >> level).max(1)))
    }
}

mod serial;
pub use serial::{GpuBackend, SerialBackend, SharedBackend};
pub mod shared;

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

/// Run `f` only when `validation` enables layout checks; tests call the pure validators directly.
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

/// Validate typed push constants against reflected per-slot categories. `None` expectation
/// means reflection could not infer: skip that slot. Allocates only on the error path.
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

/// Validate bound buffers' `element_stride` against reflection; `None` on either side skips.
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

/// As [`validate_binding_strides`] via raw indices; also reports missing Scattered/Broadcast slots.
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

/// Validate legacy `BindResources` strides at prepare time, while handles exist; legacy bind
/// commands bail at record time, so this is the only stride check for standalone render passes.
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

#[derive(Debug, Clone, PartialEq)]
#[expect(
    dead_code,
    reason = "legacy command variants are handled by backends but no longer constructed by the public API"
)]
pub enum GpuCommand {
    SetPipeline(ComputePipelineHandle),
    /// `indices` go to the frame table, `user` to push-layout user words.
    BindResourcesRaw {
        indices: Vec<u32>,
        user: Vec<u32>,
        frame_table_base: u32,
    },
    Dispatch {
        label: Option<Arc<str>>,
        workgroups_x: u32,
        workgroups_y: u32,
        workgroups_z: u32,
    },
    /// Workgroup counts read from buffer at offset (3 x u32: x, y, z).
    DispatchIndirect {
        label: Option<Arc<str>>,
        buffer: BufferHandle,
        offset: u64,
    },
    ClearBuffer {
        buffer: BufferHandle,
        offset: u64,
        size: u64,
    },
    /// Batched buffer write: staging + GPU copy for `DEVICE_LOCAL`, direct map for `HOST_VISIBLE`,
    /// avoiding a per-upload `queue_wait_idle`.
    WriteBuffer {
        buffer: BufferHandle,
        offset: u64,
        data: Arc<[u8]>,
    },
    WriteTexture {
        texture: TextureHandle,
        data: Arc<[u8]>,
        width: u32,
        height: u32,
    },
    WriteTextureRegion {
        texture: TextureHandle,
        region: TextureRegion,
        data: Arc<[u8]>,
    },
    /// Formats and dimensions must match; the backend transitions layouts and barriers.
    CopyTexture {
        src: TextureHandle,
        dst: TextureHandle,
    },
    /// Formats must match; regions non-empty, in-bounds, equal size, each with its own `mip_level`.
    /// Same-texture overlapping copies are rejected before this command is emitted.
    CopyTextureRegion {
        src: TextureHandle,
        src_region: TextureRegion,
        dst: TextureHandle,
        dst_region: TextureRegion,
    },
    /// Source must have been rendered earlier in this submission, or a completed prior one.
    CopyRenderTarget {
        src: RenderTargetHandle,
        dst: TextureHandle,
    },
    CopyBuffer {
        src: BufferHandle,
        src_offset: u64,
        dst: BufferHandle,
        dst_offset: u64,
        size: u64,
    },
    /// `src_row_pitch == 0`: tightly packed, backend repacks. `> 0`: footprint-aligned, copy directly.
    CopyBufferToTexture {
        src: BufferHandle,
        src_offset: u64,
        src_row_pitch: u32,
        dst: TextureHandle,
        region: TextureRegion,
    },
    CopyTextureToReadback {
        src: TextureHandle,
        dst: BufferHandle,
        layout: TextureCopyFootprint,
    },
    CopyToCpuReadableTwin {
        src: BufferHandle,
        src_offset: u64,
        size: u64,
    },
    /// Consecutive same-pipeline dispatches packed as `[PushLayout | wg_x | wg_y | wg_z]` per entry
    /// (`DISPATCH_BATCH_STRIDE` bytes); one `ExecuteIndirect` on DX12, iteration on Vulkan/Metal.
    DispatchBatch {
        label: Option<Arc<str>>,
        arg_data: Arc<[u8]>,
        count: u32,
    },
    /// Written to upload staging, copied to the device-local table by each submission's prologue.
    FrameTableStaging {
        data: std::sync::Arc<[u32]>,
    },
    ResourceBarrier(Vec<ResourceBarrier>),
    /// Marker only: the queue inserts derived barriers before it; backends may ignore it.
    DeclaredUses(Vec<DeclaredUse>),
    /// The backend inserts an AS-build to shader-read barrier.
    BuildAccelerationStructure(AccelBuildCommand),
    SetRayTracingPipeline(RayTracingPipelineHandle),
    /// Dimensions in rays, not workgroups.
    TraceRays {
        label: Option<Arc<str>>,
        width: u32,
        height: u32,
        depth: u32,
    },
}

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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AccelInstanceRecord {
    pub blas: AccelerationStructureHandle,
    pub transform: [f32; 12],
    pub mask: u8,
    pub custom_index: u32,
}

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

#[derive(Debug, Clone)]
#[cfg_attr(
    not(feature = "graphics"),
    expect(dead_code, reason = "render variant is constructed by graphics code")
)]
pub enum GraphCommand {
    Compute(GpuCommand),
    Render {
        target: RenderTargetHandle,
        colors: Vec<crate::types::ColorPassOps>,
        /// Color attachments in `colors` order. Barrier derivation and mock validation record each as
        /// an attachment write; recording backends may ignore them (the pass transitions them and
        /// leaves them sampled).
        attachments: Vec<TextureHandle>,
        /// Implicit depth use, or `None` without a depth buffer. Recorded under
        /// [`BarrierResource::DepthAttachment`]; recording backends may ignore it. Write usage when
        /// the pass clears depth or a pipeline writes depth, read for load + test-only (store is
        /// always `Store`).
        depth_attachment: Option<crate::barrier::Usage>,
        commands: Vec<RenderCommand>,
    },
}

/// Cloned out under the global lock so [`TimelineBlockingWait::block`] runs without it.
pub trait TimelineBlockingWait: Send {
    fn block(self: Box<Self>) -> Result<()>;
}

/// Teardown detached from lookup tables; wait/finish run without the global backend mutex.
#[doc(hidden)]
pub trait ContextDestroyHandle: Send {
    fn wait(&self) -> Result<()>;
    fn finish(self: Box<Self>) -> Result<()>;
}

pub fn run_context_destroy(handle: Box<dyn ContextDestroyHandle>) {
    if let Err(e) = handle.wait() {
        tracing::error!("context destroy wait failed: {e:#}");
    }
    if let Err(e) = handle.finish() {
        tracing::error!("context destroy finish failed: {e:#}");
    }
}

#[cfg(any(test, feature = "vulkan", all(feature = "dx12", target_os = "windows")))]
pub fn destroy_context_mut(backend: &mut dyn GpuBackendMut, ctx: ContextHandle) {
    if let Some(handle) = backend.detach_context_for_destroy(ctx) {
        run_context_destroy(handle);
    }
}
/// Cloned out so `boundary_crossed` needs no global mutex; implementations compute their own timeline value.
#[doc(hidden)]
pub trait ContextDeferredDeletionFlush: Send + Sync {
    fn flush(&self);
}

#[doc(hidden)]
pub trait ContextGpuProgress: Send + Sync {
    fn gpu_progress(&self) -> crate::timeline::TimelineValue;
}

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

#[cfg(feature = "graphics")]
#[cfg_attr(not(windows), expect(dead_code))]
pub struct PresentFinishState {
    pub frame: FrameToken,
    /// Fence/timeline guarding swapchain image return (0 = immediate).
    pub return_fence: crate::timeline::TimelineValue,
    pub scratch_texture: Option<TextureHandle>,
    pub scratch_layout_updated: bool,
    pub present_timeline: crate::timeline::TimelineValue,
    pub copy_timeline: Option<crate::timeline::TimelineValue>,
    pub frame_compute_timeline: Option<crate::timeline::TimelineValue>,
    pub signal_timeline: Option<crate::timeline::TimelineValue>,
    pub render_pass_submitted: bool,
    pub present_ok: bool,
}

/// Cloned out under the global lock so present can drop it during execution.
#[cfg(feature = "graphics")]
pub trait PresentGpuWork: Send {
    fn run(self: Box<Self>) -> Result<PresentFinishState>;
}

/// Lock-free submit surface cloned at context creation: IR lowering, recording, and submit run
/// without the global backend mutex. Create/destroy still take it; on Metal they also take
/// the shared tables' write guard, waiting out in-flight session recordings.
pub trait ContextSubmitSession: Send + Sync {
    fn submit_graph(
        &self,
        ctx: ContextHandle,
        commands: &[GraphCommand],
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue>;
}

/// Every backend returns a lock-free session; none may reacquire the global mutex in `submit_graph`.
pub trait GpuBackendSubmitSession {
    fn clone_context_submit_session(
        &self,
        ctx: ContextHandle,
        backend: std::sync::Arc<std::sync::Mutex<Box<dyn GpuBackendMut>>>,
    ) -> Result<std::sync::Arc<dyn ContextSubmitSession>>;
}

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

pub trait GpuBackendTimelineWait {
    /// Run the wait without holding the backend mutex, or parallel submits can deadlock with `wait_until`.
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

pub type UnlockedComputePrepare = Box<dyn FnOnce() -> Result<Box<dyn std::any::Any + Send>> + Send>;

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
    #[cfg(test)]
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;

    fn backend_type(&self) -> BackendType;

    fn validation(&self) -> crate::validation_env::Validation;

    fn enumerate_adapters(&self) -> Vec<AdapterInfo>;

    fn adapter_capabilities(&self, adapter_id: u32) -> crate::runtime::RuntimeCapabilities {
        let _ = adapter_id;
        crate::runtime::RuntimeCapabilities::default()
    }

    fn create_device(&mut self, adapter_id: u32) -> Result<DeviceHandle>;
    fn destroy_device(&mut self, device: DeviceHandle);
    fn is_device_valid(&self, device: DeviceHandle) -> bool;

    fn device_wait_idle(&mut self, device: DeviceHandle) -> Result<()>;

    fn create_context(&mut self, device: DeviceHandle) -> Result<ContextHandle>;

    /// Detach under a brief lock; release it before wait/finish. Prefer [`destroy_context`] when holding the wrapper.
    #[doc(hidden)]
    fn detach_context_for_destroy(
        &mut self,
        ctx: ContextHandle,
    ) -> Option<Box<dyn ContextDestroyHandle>>;

    #[doc(hidden)]
    fn clone_context_deletion_flush(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn ContextDeferredDeletionFlush>>;

    #[doc(hidden)]
    fn clone_context_gpu_progress(
        &self,
        ctx: ContextHandle,
    ) -> Option<std::sync::Arc<dyn ContextGpuProgress>> {
        let _ = ctx;
        None
    }

    #[doc(hidden)]
    fn clone_context_gpu_timing(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<crate::context::GpuTimingAccumulator> {
        let _ = ctx;
        std::sync::Arc::default()
    }

    #[doc(hidden)]
    fn clone_context_reclamation_scope(
        &self,
        ctx: ContextHandle,
    ) -> std::sync::Arc<dyn ContextReclamationScope> {
        let _ = ctx;
        std::sync::Arc::new(NoOpReclamationScope)
    }

    /// Set atomically on device loss so the render loop can poll without a lock.
    /// Default `false` for backends that have not wired the flag.
    fn is_device_lost(&self, _device: DeviceHandle) -> bool {
        false
    }

    /// DX12 returns DXGI segment info; other backends default to `None`.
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
    fn alloc_readback_buffer(&mut self, device: DeviceHandle, size: u64) -> Result<BufferHandle>;
    fn read_readback_buffer(&self, buffer: BufferHandle, output: &mut [u8]) -> Result<()>;
    fn free_readback_buffer(&mut self, buffer: BufferHandle);
    /// Uncompressed formats only in v1.
    fn query_texture_copy_footprint(
        &self,
        device: DeviceHandle,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<TextureCopyFootprint>;
    fn alloc_texture_readback_staging(
        &mut self,
        device: DeviceHandle,
        layout: TextureCopyFootprint,
    ) -> Result<BufferHandle>;
    fn read_texture_readback_staging(
        &self,
        buffer: BufferHandle,
        layout: TextureCopyFootprint,
        output: &mut [u8],
    ) -> Result<()>;

    fn buffer_bindless_index(&self, buffer: BufferHandle) -> Option<u32>;
    /// SRV (read-only) index for `StructuredBuffer<T>`; DX12 scattered buffers have separate UAV/SRV
    /// descriptors, unified backends fall back to the primary index.
    fn buffer_bindless_srv_index(&self, buffer: BufferHandle) -> Option<u32>;

    fn create_shader_with_paths(
        &mut self,
        device: DeviceHandle,
        slang_source: &str,
        search_paths: &[&str],
        defines: &[(&str, &str)],
        optimization_level: crate::types::OptimizationLevel,
    ) -> Result<ShaderHandle>;

    /// Like [`Self::create_shader_with_paths`], validating structs against reflection on first
    /// compile. Default: non-empty `layout_checks` is an error.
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

    /// Each color attachment is a backend texture owned by the target; see [`Self::render_target_texture`].
    #[cfg(feature = "graphics")]
    fn create_render_target_with_depth(
        &mut self,
        device: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle>;
    /// Texture backing attachment `index` (`None` out of range), owned by the target: do not destroy.
    /// After a pass it rests sampled, bindable as a bindless texture.
    #[cfg(feature = "graphics")]
    fn render_target_texture(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle>;
    /// Must free GPU resources and recycle descriptor slots; omitting this leaks until the heap overflows.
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

    /// Backends without multi-level support reject `mip_levels > 1`.
    fn create_texture(
        &mut self,
        device: DeviceHandle,
        extent: TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<TextureHandle>;
    /// For pool-recycled textures; backends may use shared heaps, default is a regular texture.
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
    /// Data must match `region.width * region.height * bpp`.
    fn write_texture_region(
        &mut self,
        texture: TextureHandle,
        region: TextureRegion,
        data: &[u8],
    ) -> Result<()>;
    fn destroy_texture(&mut self, texture: TextureHandle);
    /// One texture per plane. Default unsupported; gated on `RuntimeFeatures::EXTERNAL_TEXTURE`.
    fn import_external_texture(
        &mut self,
        _device: DeviceHandle,
        _desc: &crate::types::ExternalTextureDesc<'_>,
    ) -> Result<Vec<TextureHandle>> {
        anyhow::bail!("external texture import is not supported by this backend")
    }
    /// Forwarded to the API's debug naming; default no-op, so callers need no feature gate.
    fn set_texture_debug_name(&mut self, _handle: TextureHandle, _name: &str) {}
    /// Storage: UAV slot of `mip_level`. Sampled-only: SRV slot at level 0. `None` if unregistered
    /// or no slot for the level.
    fn texture_bindless_index(&self, texture: TextureHandle, mip_level: u32) -> Option<u32>;

    /// Sampled-pool (SRV) index covering all mips; `None` without an SRV slot.
    fn texture_bindless_sampled_index(&self, texture: TextureHandle) -> Option<u32>;

    fn create_sampler(&mut self, device: DeviceHandle, desc: &SamplerDesc)
    -> Result<SamplerHandle>;
    fn destroy_sampler(&mut self, sampler: SamplerHandle);
    fn sampler_bindless_index(&self, sampler: SamplerHandle) -> Option<u32>;

    /// Default: unsupported on this backend.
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

    /// Window handle is platform-specific (HWND, `wl_surface`, `NSView`). `format_preference` falls
    /// back to the backend default; an unsupported explicit `alpha_mode` is an error.
    #[cfg(feature = "graphics")]
    fn create_surface(
        &mut self,
        device: DeviceHandle,
        window: &dyn raw_window_handle::HasWindowHandle,
        display: &dyn raw_window_handle::HasDisplayHandle,
        config: &crate::types::SurfaceConfig,
    ) -> Result<SurfaceHandle>;

    #[cfg(feature = "graphics")]
    fn destroy_surface(&mut self, surface: SurfaceHandle);

    #[cfg(feature = "graphics")]
    fn surface_resize(&mut self, surface: SurfaceHandle, width: u32, height: u32) -> Result<()>;

    #[cfg(feature = "graphics")]
    fn surface_size(&self, surface: SurfaceHandle) -> (u32, u32);

    #[cfg(feature = "graphics")]
    fn surface_format(&self, surface: SurfaceHandle) -> TextureFormat;

    #[cfg(feature = "graphics")]
    fn surface_capabilities(
        &self,
        surface: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities>;

    #[cfg(feature = "graphics")]
    fn surface_take_suboptimal(&mut self, _surface: SurfaceHandle) -> bool {
        false
    }

    #[cfg(feature = "graphics")]
    fn surface_set_present_mode(
        &mut self,
        _surface: SurfaceHandle,
        _mode: PresentMode,
    ) -> Result<()> {
        Ok(())
    }

    /// `value` is done when `gpu_progress() >= value`.
    fn gpu_progress(&self, ctx: ContextHandle) -> crate::timeline::TimelineValue;

    /// `progress` is the caller's lock-free value, avoiding a timeline re-query under the mutex.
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

    /// With `sync`, emits scoped prologue barriers/waits instead of the legacy blanket acquire.
    fn submit_standalone(
        &mut self,
        ctx: ContextHandle,
        commands: &[GpuCommand],
        sync: Option<&SubmitSync>,
    ) -> Result<crate::timeline::TimelineValue>;

    /// Default is correct but stalls on CPU between batches/passes; backends should override to
    /// record one command buffer with GPU barriers (Metal, Vulkan, DX12 do).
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

    fn context_device(&self, ctx: ContextHandle) -> Result<DeviceHandle>;

    /// `ctx` owns this surface's timeline; frame submit/present and signals route through it.
    /// Recoverable failures carry a [`crate::SurfaceError`].
    #[cfg(feature = "graphics")]
    fn begin_frame(
        &mut self,
        surface: SurfaceHandle,
        ctx: ContextHandle,
    ) -> Result<(FrameToken, TextureHandle)>;

    /// Does not present. Returns the signaled timeline value; with no recorded work, the latest
    /// completed or scheduled value for the backend.
    #[cfg(feature = "graphics")]
    fn submit_frame(&mut self, frame: &FrameToken) -> Result<crate::timeline::TimelineValue>;

    /// `debug_name` labels the PSO (and Metal function); `None` uses a generic fallback.
    fn create_compute_pipeline(
        &mut self,
        device: DeviceHandle,
        compute_shader: ShaderHandle,
        debug_name: Option<&str>,
    ) -> Result<ComputePipelineHandle>;

    fn destroy_compute_pipeline(&mut self, pipeline: ComputePipelineHandle);

    /// `None` (default): the frontend must not compile (mock reports Vulkan but runs no Slang).
    /// Vulkan/DX12 return their target and implement [`Self::seed_compute_stage`].
    fn compute_shader_target(&self) -> Option<crate::slang::ShaderTarget> {
        None
    }

    /// Install frontend-compiled bytecode/reflection so creation hits the cache. Default no-op: recompile under lock.
    fn seed_compute_stage(
        &mut self,
        _shader: ShaderHandle,
        _bytecode: &[u8],
        _reflection: crate::slang::ShaderReflection,
    ) -> Result<()> {
        Ok(())
    }

    /// Prepare work run with the mutex released; output goes to [`Self::seed_compute_pipeline`]
    /// before creation. `None` leaves all work to `create_compute_pipeline`.
    fn unlocked_compute_prepare(&self, _shader: ShaderHandle) -> Option<UnlockedComputePrepare> {
        None
    }

    fn seed_compute_pipeline(
        &mut self,
        _shader: ShaderHandle,
        _prepared: Box<dyn std::any::Any + Send>,
    ) -> Result<()> {
        Ok(())
    }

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

    #[cfg(feature = "graphics")]
    fn set_shader_stage_slot_remap(
        &mut self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
        remap: std::collections::HashMap<String, u32>,
    ) {
        let _ = (shader, stage, remap);
    }

    #[cfg(feature = "graphics")]
    fn compile_shader_stage(
        &mut self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Result<()> {
        let _ = (shader, stage);
        Ok(())
    }

    #[cfg(feature = "graphics")]
    fn shader_stage_interface(
        &self,
        shader: ShaderHandle,
        stage: crate::slang::SlangStage,
    ) -> Option<crate::slang::graphics_link::StageInterface> {
        let _ = (shader, stage);
        None
    }

    #[cfg(feature = "graphics")]
    fn apply_graphics_resource_contract(
        &mut self,
        pipeline: PipelineHandle,
        contract: &crate::slang::graphics_link::PipelineResourceContract,
    ) {
        let _ = (pipeline, contract);
    }

    fn reset_buffer_heaps(&mut self, _device: DeviceHandle) {}

    /// Call after `reset_buffer_heaps`, before large allocations. No-op by default.
    fn ensure_buffer_heap_capacity(&mut self, _device: DeviceHandle, _min_capacity: u64) {}

    /// Safe after retired buffers/textures dropped. No-op by default.
    fn compact_overflow_heaps(&mut self, _device: DeviceHandle) {}

    /// Safe once lazy stages are resident; a later compile recreates the compiler. No-op by default.
    fn release_idle_shader_compiler(&mut self) {}

    /// `max - live`; slots pending GPU reclamation count live until recycled.
    /// Default `u32::MAX` (unlimited / untracked).
    fn available_bindless_slots(
        &self,
        _device: DeviceHandle,
        _category: crate::types::ResourceCategory,
    ) -> u32 {
        u32::MAX
    }

    /// Default `u32::MAX` (unlimited / untracked).
    fn max_bindless_slots_per_category(
        &self,
        _device: DeviceHandle,
        _category: crate::types::ResourceCategory,
    ) -> u32 {
        u32::MAX
    }

    /// Backends whose descriptors carry no range ignore it.
    fn limit_storage_binding_range(&mut self, _device: DeviceHandle, _bytes: u64) {}

    /// Vulkan pre-allocates a fixed queue pool; DX12/Metal create on demand and report [`u32::MAX`].
    fn max_submission_contexts(&self, _device: DeviceHandle) -> u32 {
        u32::MAX
    }

    #[doc(hidden)]
    fn deferred_deletion_pending_count(&self, _ctx: ContextHandle) -> usize {
        0
    }

    #[doc(hidden)]
    fn device_deferred_deletion_pending_count(&self, _device: DeviceHandle) -> usize {
        0
    }

    #[doc(hidden)]
    fn buffer_heap_stats(&self, _device: DeviceHandle) -> Option<BufferHeapStats> {
        None
    }

    #[doc(hidden)]
    fn texture_heap_stats(&self, _device: DeviceHandle) -> Option<TextureHeapStats> {
        None
    }

    #[doc(hidden)]
    fn in_flight_command_buffer_count(&self, _ctx: ContextHandle) -> usize {
        0
    }
}

/// `NGPU_BACKEND=vulkan|dx12|metal` overrides; else the platform default when compiled in
/// (macOS Metal, Windows DX12, Linux Vulkan).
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

/// DX12: per-`Instance` backend state, process-wide DXGI factory/adapters. Others: fresh instance.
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
