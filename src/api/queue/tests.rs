use super::super::device::{Queue, SubmissionIndex};
use crate::api::device::{Device, Maintain, SlotPolicy};
use crate::api::encoder::{
    BufferUse, CommandBuffer, CommandEncoderDesc, ComputePassDesc, ResourceUse, TextureUse,
};
use crate::api::error::{NgpuError, Result};
use crate::api::pipeline::{AnySignature, ComputePipeline, ComputePipelineDesc};
use crate::api::resource::BufferSlice;
use crate::api::resource::{
    Buffer, BufferDesc, BufferUsage, DirectKind, Extent2D, MemoryPlacement, MipLevels,
    RenderFormat, ScatteredKind, StorageFormat, Texture, TextureDesc, TextureKindMarker,
};
use crate::api::shader::{ComputeStage, ShaderDesc};
use crate::backend::{BarrierResource, DeclaredUse, GpuCommand, GraphCommand, ResourceBarrier};
use crate::barrier::{Usage, UsageTracker};
use crate::types::TextureFlags;
use std::sync::Arc;
use std::time::Duration;

pub(super) fn buffer<'d>(device: &Device<'d>) -> Result<Buffer<'d, ScatteredKind>> {
    device.create_buffer(
        SlotPolicy::Wait,
        &BufferDesc {
            label: None,
            size: crate::types::nonzero_u64::<64>(),
            kind: ScatteredKind {
                element_stride: Some(crate::types::nonzero_u32::<4>()),
                placement: MemoryPlacement::DeviceLocal,
            },
            usage: BufferUsage::empty(),
        },
    )
}

pub(super) fn pipeline<'d>(device: &Device<'d>) -> Result<ComputePipeline<'d, AnySignature>> {
    let shader = device.create_shader_as::<ComputeStage>(&ShaderDesc {
        label: None,
        source: crate::shaders::GENERATE_MIPMAP,
        gpu_types: &[],
    })?;
    device.create_compute_pipeline(
        (),
        None,
        &ComputePipelineDesc {
            label: None,
            shader: &shader,
        },
    )
}

pub(super) fn submit_declared_buffer<'d>(
    device: &Device<'d>,
    queue: &Queue<'d>,
    buffer: &Buffer<'d, ScatteredKind>,
    usage: BufferUse,
) -> Result<()> {
    let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
    {
        let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
        let mut pass = pass.set_pipeline(&pipeline(device)?);
        pass.declare_uses(&[ResourceUse::buffer(buffer, usage)]);
        pass.dispatch_workgroups(
            crate::types::WorkgroupCount::ONE,
            crate::types::WorkgroupCount::ONE,
            crate::types::WorkgroupCount::ONE,
        );
    }
    let _ = queue.submit([encoder.finish()?])?;
    Ok(())
}

pub(super) fn submit_declared_texture<'d, K: TextureKindMarker>(
    device: &Device<'d>,
    queue: &Queue<'d>,
    texture: &Texture<'d, K>,
    usage: TextureUse,
) -> Result<()> {
    let _ = queue.submit([record_declared_texture(device, texture, usage)?])?;
    Ok(())
}

pub(super) fn record_declared_texture<'d, K: TextureKindMarker>(
    device: &Device<'d>,
    texture: &Texture<'d, K>,
    usage: TextureUse,
) -> Result<CommandBuffer<'d>> {
    let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
    {
        let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
        let mut pass = pass.set_pipeline(&pipeline(device)?);
        pass.declare_uses(&[ResourceUse::texture(texture, usage)]);
        pass.dispatch_workgroups(
            crate::types::WorkgroupCount::ONE,
            crate::types::WorkgroupCount::ONE,
            crate::types::WorkgroupCount::ONE,
        );
    }
    encoder.finish()
}

pub(super) fn test_texture<'d>(device: &Device<'d>) -> Result<Texture<'d, DirectKind>> {
    device.create_texture(
        SlotPolicy::Wait,
        &TextureDesc {
            label: None,
            extent: Extent2D::new(
                crate::types::nonzero_u32::<4>(),
                crate::types::nonzero_u32::<4>(),
            ),
            kind: DirectKind {
                format: StorageFormat::Rgba8Unorm,
            },
            flags: TextureFlags::empty(),
            mip_levels: MipLevels::ONE,
        },
    )
}

mod a;
mod b;
mod budget;
