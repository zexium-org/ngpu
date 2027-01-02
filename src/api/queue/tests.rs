use super::super::*;
use super::{Queue, SubmissionIndex};
use crate::api::{
    BufferDesc, BufferKindDesc, BufferUsage, BufferUse, ComputePipeline, ComputePipelineDesc,
    Device, Extent2D, MemoryPlacement, MipLevels, ResourceUse, ShaderDesc, StorageFormat,
    TextureDesc, TextureKindDesc, TextureUse,
};
use crate::backend::{BarrierResource, DeclaredUse, GpuCommand, GraphCommand, ResourceBarrier};
use crate::barrier::{Usage, UsageTracker};
use crate::types::TextureFlags;
use std::sync::Arc;
use std::time::Duration;

pub(super) fn buffer(device: &Device<'static>) -> Result<Buffer<'static>> {
    device.create_buffer(&BufferDesc {
        label: None,
        size: crate::types::nonzero_u64::<64>(),
        kind: BufferKindDesc::Scattered {
            element_stride: Some(crate::types::nonzero_u32::<4>()),
            placement: MemoryPlacement::DeviceLocal,
        },
        usage: BufferUsage::empty(),
    })
}

pub(super) fn pipeline(device: &Device<'static>) -> Result<ComputePipeline<'static>> {
    let shader = device.create_compute_shader(&ShaderDesc {
        label: None,
        source: crate::shaders::GENERATE_MIPMAP,
        gpu_types: &[],
    })?;
    device.create_compute_pipeline(&ComputePipelineDesc {
        label: None,
        shader: &shader,
    })
}

pub(super) fn submit_declared_buffer(
    device: &Device<'static>,
    queue: &Queue<'static>,
    buffer: &Buffer<'static>,
    usage: BufferUse,
) -> Result<()> {
    let mut encoder = device.create_command_encoder(None);
    {
        let pass = encoder.begin_compute_pass(None);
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

pub(super) fn submit_declared_texture(
    device: &Device<'static>,
    queue: &Queue<'static>,
    texture: &Texture<'static>,
    usage: TextureUse,
) -> Result<()> {
    let _ = queue.submit([record_declared_texture(device, texture, usage)?])?;
    Ok(())
}

pub(super) fn record_declared_texture(
    device: &Device<'static>,
    texture: &Texture<'static>,
    usage: TextureUse,
) -> Result<CommandBuffer<'static>> {
    let mut encoder = device.create_command_encoder(None);
    {
        let pass = encoder.begin_compute_pass(None);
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

pub(super) fn test_texture(device: &Device<'static>) -> Result<Texture<'static>> {
    device.create_texture(&TextureDesc {
        label: None,
        extent: Extent2D::new(
            crate::types::nonzero_u32::<4>(),
            crate::types::nonzero_u32::<4>(),
        ),
        kind: TextureKindDesc::Direct {
            format: StorageFormat::Rgba8Unorm,
        },
        flags: TextureFlags::empty(),
        mip_levels: MipLevels::ONE,
    })
}

mod a;
mod b;
mod budget;
