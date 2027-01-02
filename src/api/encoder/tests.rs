use super::super::Result;
use super::super::pipeline::{ComputePipeline, ComputePipelineDesc};
use super::super::resource::{BindlessId, Texture};
use super::*;
use crate::api::{BufferDesc, BufferKindDesc, BufferUsage, Device, MemoryPlacement};
use crate::types::{Extent2D, MipLevels, TextureKindDesc};

mod a;
mod b;

/// Run `f` inside a fresh mock device's brand.
pub(super) fn with_device<R>(f: impl for<'d> FnOnce(Device<'d>) -> R) -> R {
    crate::test_support::with_mock_device(|device, _queue| f(device))
}

/// [`with_device`] over a validation-configured mock runtime.
pub(super) fn with_device_with<R>(
    validation: crate::validation_env::Validation,
    f: impl for<'d> FnOnce(Device<'d>) -> R,
) -> R {
    crate::test_support::with_device(
        (*crate::test_support::mock_runtime_with_validation(validation)).clone(),
        |device, _queue| f(device),
    )
}

pub(super) fn buffer<'d>(device: &Device<'d>, size: u64) -> Result<Buffer<'d>> {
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

pub(super) fn mip_texture<'d>(
    device: &Device<'d>,
    kind: TextureKindDesc,
    mip_levels: MipLevels,
) -> Result<Texture<'d>> {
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

pub(super) fn scattered_pipeline<'d>(device: &Device<'d>) -> Result<ComputePipeline<'d>> {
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

pub(super) fn record_binding<'d>(
    device: &Device<'d>,
    pipeline: &ComputePipeline<'d>,
    id: BindlessId<'d>,
) -> Result<CommandBuffer<'d>> {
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
