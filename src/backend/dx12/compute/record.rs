use super::{
    ComputePipelineHandle, D3D12_RAYTRACING_GEOMETRY_DESC, DeviceHandle, Dx12GpuProfileResources,
    Dx12SubmitScope, GpuCommand, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7,
    ID3D12Resource, RayTracingPipelineHandle, Result, UploadPrepass, record_barrier_command,
    record_copy_command, record_copy_texture_command, record_pipeline_command,
};

pub(in crate::backend::dx12) struct CmdCtx<'a> {
    pub(in crate::backend::dx12) command_list: &'a ID3D12GraphicsCommandList,
    pub(in crate::backend::dx12) command_list7: &'a ID3D12GraphicsCommandList7,
    pub(in crate::backend::dx12) on_direct_queue: bool,
    pub(in crate::backend::dx12) belt_slices: &'a [(ID3D12Resource, u64)],
    pub(in crate::backend::dx12) belt_idx: usize,
    pub(in crate::backend::dx12) staged_texture_uploads:
        &'a [super::super::texture::StagedTextureUpload],
    pub(in crate::backend::dx12) texture_upload_idx: usize,
    pub(in crate::backend::dx12) gpu_profile: &'a mut Option<Dx12GpuProfileResources>,
    pub(in crate::backend::dx12) dispatch_idx: u32,
    pub(in crate::backend::dx12) current_compute_pipeline: Option<ComputePipelineHandle>,
    pub(in crate::backend::dx12) current_rt: Option<RayTracingPipelineHandle>,
    pub(in crate::backend::dx12) pending_deletions: Vec<super::super::types::PendingDeletion>,
    /// Rows reserved by compute segments in this list, drained into
    /// the submission's row guard by the caller.
    pub(in crate::backend::dx12) frame_table_rows: Vec<u32>,
    /// Bindless slot of the current compute segment's row.
    pub(in crate::backend::dx12) frame_table_slot: Option<u32>,
    #[expect(clippy::vec_box)]
    pub(in crate::backend::dx12) rt_geom_descs: Vec<Box<D3D12_RAYTRACING_GEOMETRY_DESC>>,
}

impl<'a> CmdCtx<'a> {
    pub(in crate::backend::dx12) fn new(
        command_list: &'a ID3D12GraphicsCommandList,
        command_list7: &'a ID3D12GraphicsCommandList7,
        on_direct_queue: bool,
        uploads: &'a UploadPrepass,
        gpu_profile: &'a mut Option<Dx12GpuProfileResources>,
    ) -> Self {
        Self {
            command_list,
            command_list7,
            on_direct_queue,
            belt_slices: &uploads.belt_slices,
            belt_idx: 0,
            staged_texture_uploads: &uploads.texture_uploads,
            texture_upload_idx: 0,
            gpu_profile,
            dispatch_idx: 0,
            current_compute_pipeline: None,
            current_rt: None,
            pending_deletions: Vec::new(),
            frame_table_rows: Vec::new(),
            frame_table_slot: None,
            rt_geom_descs: Vec::new(),
        }
    }
}

/// Some arms update `last_layout` under `textures.write()`; resource exclusivity
/// prevents concurrent recording against the same texture.
/// Some arms update `last_layout` under `textures.write()`; resource exclusivity
/// prevents concurrent recording against the same texture.
pub(in crate::backend::dx12) fn record_gpu_command(
    scope: &Dx12SubmitScope<'_>,
    device_handle: DeviceHandle,
    ctx_handle: super::super::ContextHandle,
    ctx: &mut CmdCtx<'_>,
    cmd: &GpuCommand,
) -> Result<()> {
    match cmd {
        GpuCommand::FrameTableStaging { .. }
        | GpuCommand::SetPipeline(_)
        | GpuCommand::BindResourcesRaw { .. }
        | GpuCommand::Dispatch { .. }
        | GpuCommand::DispatchIndirect { .. }
        | GpuCommand::DispatchBatch { .. } => {
            record_pipeline_command(scope, device_handle, ctx_handle, ctx, cmd)
        }
        GpuCommand::ResourceBarrier(_)
        | GpuCommand::DeclaredUses(_)
        | GpuCommand::ClearBuffer { .. }
        | GpuCommand::WriteBuffer { .. }
        | GpuCommand::WriteTexture { .. }
        | GpuCommand::WriteTextureRegion { .. }
        | GpuCommand::CopyBufferToTexture { .. } => {
            record_barrier_command(scope, device_handle, ctx_handle, ctx, cmd)
        }
        GpuCommand::CopyTexture { .. } | GpuCommand::CopyTextureRegion { .. } => {
            record_copy_texture_command(scope, device_handle, ctx_handle, ctx, cmd)
        }
        GpuCommand::CopyBuffer { .. }
        | GpuCommand::CopyToCpuReadableTwin { .. }
        | GpuCommand::CopyTextureToReadback { .. }
        | GpuCommand::CopyRenderTarget { .. }
        | GpuCommand::CopyRenderTargetDepth { .. }
        | GpuCommand::BuildAccelerationStructure(_)
        | GpuCommand::SetRayTracingPipeline(_)
        | GpuCommand::TraceRays { .. } => {
            record_copy_command(scope, device_handle, ctx_handle, ctx, cmd)
        }
    }
}
