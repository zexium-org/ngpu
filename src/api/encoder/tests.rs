use super::super::Result;
use super::super::pipeline::{ComputePipeline, ComputePipelineDesc};
use super::super::resource::{BindlessId, Texture};
use super::*;
use crate::api::{BufferDesc, BufferKindDesc, BufferUsage, Device, MemoryPlacement};
use crate::types::{Extent2D, MipLevels, TextureKindDesc};

mod a;
mod b;

pub(super) fn device() -> Result<Device<'static>> {
    Ok(Device::new_for_test((*crate::test_support::mock_runtime()).clone())?.0)
}

pub(super) fn buffer(device: &Device<'static>, size: u64) -> Result<Buffer<'static>> {
    device.create_buffer(&BufferDesc {
        label: None,
        size: std::num::NonZeroU64::new(size).unwrap_or(std::num::NonZeroU64::MIN),
        kind: BufferKindDesc::Scattered {
            element_stride: Some(crate::types::nonzero_u32::<4>()),
            placement: MemoryPlacement::DeviceLocal,
        },
        usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
    })
}

pub(super) fn mip_texture(
    device: &Device<'static>,
    kind: TextureKindDesc,
    mip_levels: MipLevels,
) -> Result<Texture<'static>> {
    device.create_texture(&crate::api::TextureDesc {
        label: None,
        extent: Extent2D::new(
            crate::types::nonzero_u32::<8>(),
            crate::types::nonzero_u32::<4>(),
        ),
        kind,
        flags: crate::types::TextureFlags::empty(),
        mip_levels,
    })
}

pub(super) fn scattered_pipeline(device: &Device<'static>) -> Result<ComputePipeline<'static>> {
    let shader = device.create_compute_shader(&crate::api::ShaderDesc {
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
    device: &Device<'static>,
    pipeline: &ComputePipeline<'static>,
    id: BindlessId<'static>,
) -> Result<CommandBuffer<'static>> {
    let mut encoder = device.create_command_encoder(None);
    {
        let pass = encoder.begin_compute_pass(None);
        let mut pass = pass.set_pipeline(pipeline);
        pass.set_bindings(&[id], crate::types::PushWords::EMPTY);
        pass.dispatch_workgroups(
            crate::types::WorkgroupCount::ONE,
            crate::types::WorkgroupCount::ONE,
            crate::types::WorkgroupCount::ONE,
        );
    }
    encoder.finish()
}

pub(super) fn device_with(
    validation: crate::validation_env::Validation,
) -> Result<Device<'static>> {
    Ok(Device::new_for_test(
        (*crate::test_support::mock_runtime_with_validation(validation)).clone(),
    )?
    .0)
}
