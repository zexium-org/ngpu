use super::super::Result;
use super::super::pipeline::{ComputePipeline, ComputePipelineDesc};
use super::super::resource::{BindlessId, Texture};
use super::*;
use crate::api::{BufferDesc, Device};
use crate::types::{BufferFlags, BufferKind, TextureKind};

mod a;
mod b;

pub(super) fn device() -> Result<Device> {
    Ok(Device::new((*crate::test_support::mock_runtime()).clone())?.0)
}

pub(super) fn buffer(device: &Device, size: u64) -> Result<Buffer> {
    device.create_buffer(&BufferDesc {
        label: None,
        size,
        kind: BufferKind::Scattered,
        element_stride: Some(4),
        flags: BufferFlags::COPY_SRC | BufferFlags::COPY_DST,
    })
}

pub(super) fn mip_texture(device: &Device, kind: TextureKind, mip_levels: u32) -> Result<Texture> {
    device.create_texture(&crate::api::TextureDesc {
        label: None,
        width: 8,
        height: 4,
        format: crate::types::TextureFormat::Rgba8Unorm,
        kind,
        flags: crate::types::TextureFlags::empty(),
        mip_levels,
    })
}

pub(super) fn scattered_pipeline(device: &Device) -> Result<ComputePipeline> {
    let shader = device.create_shader(&crate::api::ShaderDesc {
        label: None,
        source: "import ngpu_std;\n[ngpu_compute]\n[numthreads(1, 1, 1)]\n\
                 void cs_main(Scattered<uint> data, ThreadId id) {}",
        gpu_types: &[],
    })?;
    device.create_compute_pipeline(&ComputePipelineDesc {
        label: None,
        shader: &shader,
    })
}

pub(super) fn record_binding(
    device: &Device,
    pipeline: &ComputePipeline,
    id: BindlessId,
) -> Result<CommandBuffer> {
    let mut encoder = device.create_command_encoder(None);
    {
        let mut pass = encoder.begin_compute_pass(None);
        pass.set_pipeline(pipeline);
        pass.set_bindings(&[id], &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.finish()
}

pub(super) fn device_with(validation: crate::validation_env::Validation) -> Result<Device> {
    Ok(Device::new((*crate::test_support::mock_runtime_with_validation(validation)).clone())?.0)
}
