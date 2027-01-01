use super::super::*;
use super::{Queue, SubmissionIndex};
use crate::api::{
    Access, BufferDesc, ComputePipeline, ComputePipelineDesc, Device, ResourceUse, ShaderDesc,
    TextureDesc,
};
use crate::backend::{BarrierResource, DeclaredUse, GpuCommand, GraphCommand, ResourceBarrier};
use crate::barrier::{Usage, UsageTracker};
use crate::types::{BufferFlags, BufferKind, TextureFlags, TextureFormat, TextureKind};
use std::sync::Arc;
use std::time::Duration;

pub(super) fn buffer(device: &Device) -> Result<Buffer> {
    device.create_buffer(&BufferDesc {
        label: None,
        size: crate::types::nonzero_u64::<64>(),
        kind: BufferKind::Scattered,
        element_stride: Some(crate::types::nonzero_u32::<4>()),
        flags: BufferFlags::empty(),
    })
}

pub(super) fn pipeline(device: &Device) -> Result<ComputePipeline> {
    let shader = device.create_shader(&ShaderDesc {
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
    device: &Device,
    queue: &Queue,
    buffer: &Buffer,
    access: Access,
) -> Result<()> {
    let mut encoder = device.create_command_encoder(None);
    {
        let mut pass = encoder.begin_compute_pass(None);
        pass.set_pipeline(&pipeline(device)?);
        pass.declare_uses(&[ResourceUse::buffer(buffer, access)]);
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
    device: &Device,
    queue: &Queue,
    texture: &Texture,
    access: Access,
) -> Result<()> {
    let _ = queue.submit([record_declared_texture(device, texture, access)?])?;
    Ok(())
}

pub(super) fn record_declared_texture(
    device: &Device,
    texture: &Texture,
    access: Access,
) -> Result<CommandBuffer> {
    let mut encoder = device.create_command_encoder(None);
    {
        let mut pass = encoder.begin_compute_pass(None);
        pass.set_pipeline(&pipeline(device)?);
        pass.declare_uses(&[ResourceUse::texture(texture, access)]);
        pass.dispatch_workgroups(
            crate::types::WorkgroupCount::ONE,
            crate::types::WorkgroupCount::ONE,
            crate::types::WorkgroupCount::ONE,
        );
    }
    encoder.finish()
}

pub(super) fn test_texture(device: &Device) -> Result<Texture> {
    device.create_texture(&TextureDesc {
        label: None,
        width: crate::types::nonzero_u32::<4>(),
        height: crate::types::nonzero_u32::<4>(),
        format: TextureFormat::Rgba8Unorm,
        kind: TextureKind::Direct,
        flags: TextureFlags::empty(),
        mip_levels: 1,
    })
}

mod a;
mod b;
mod budget;
