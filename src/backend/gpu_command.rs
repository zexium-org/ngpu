//! Compute/graph commands and acceleration-structure build descriptions.

use super::render_command::{DeclaredUse, RenderCommand, ResourceBarrier};
use super::{
    AccelerationStructureHandle, BufferHandle, ComputePipelineHandle, RayTracingPipelineHandle,
    RenderTargetHandle, ShaderHandle, TextureCopyFootprint, TextureHandle, TextureRegion,
};
use std::sync::Arc;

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
    /// Depth of a rendered target into a buffer, in rows aligned to
    /// [`DEPTH_ROW_ALIGNMENT`](crate::types::DEPTH_ROW_ALIGNMENT) bytes.
    CopyRenderTargetDepth {
        src: RenderTargetHandle,
        dst: BufferHandle,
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
    not(any(
        test,
        feature = "mock",
        feature = "vulkan",
        all(feature = "dx12", target_os = "windows"),
        all(feature = "metal", any(target_os = "macos", target_os = "ios"))
    )),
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
    not(any(feature = "vulkan", all(feature = "dx12", target_os = "windows"))),
    expect(dead_code, reason = "fields are read by GPU backends")
)]
pub struct GpuRayTracingPipelineDesc {
    pub raygen: ShaderHandle,
    pub miss: ShaderHandle,
    pub closest_hit: ShaderHandle,
}

#[derive(Debug, Clone, Copy)]
#[cfg_attr(
    not(any(
        test,
        feature = "mock",
        feature = "vulkan",
        all(feature = "dx12", target_os = "windows"),
        all(feature = "metal", any(target_os = "macos", target_os = "ios"))
    )),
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
