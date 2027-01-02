use super::super::error::Result;
use super::super::pipeline::{ComputePipeline, ComputePipelineDesc};
use super::super::resource::{BindlessId, Texture};
use super::*;
use crate::api::device::{Device, SlotPolicy};
use crate::api::encoder::{CommandEncoderDesc, ComputePassDesc};
use crate::api::pipeline::AnySignature;
use crate::api::resource::{AnyAccess, AnyCategory, ScatteredKind, TextureKindMarker};
use crate::api::resource::{BufferDesc, BufferUsage, MemoryPlacement};
use crate::api::shader::ComputeStage;
use crate::types::{Extent2D, MipLevels};

#[path = "tests/a.rs"]
mod a;
#[path = "tests/b.rs"]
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

pub(super) fn buffer<'d>(device: &Device<'d>, size: u64) -> Result<Buffer<'d, ScatteredKind>> {
    device.create_buffer(
        SlotPolicy::Wait,
        &BufferDesc {
            label: None,
            size: std::num::NonZeroU64::new(size).unwrap_or(std::num::NonZeroU64::MIN),
            kind: ScatteredKind {
                element_stride: Some(crate::types::nonzero_u32::<4>()),
                placement: MemoryPlacement::DeviceLocal,
            },
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
        },
    )
}

pub(super) fn mip_texture<'d, K: TextureKindMarker>(
    device: &Device<'d>,
    kind: K,
    mip_levels: MipLevels,
) -> Result<Texture<'d, K>> {
    device.create_texture(
        SlotPolicy::Wait,
        &crate::api::resource::TextureDesc {
            label: None,
            extent: Extent2D::new(
                crate::types::nonzero_u32::<8>(),
                crate::types::nonzero_u32::<4>(),
            ),
            kind,
            flags: crate::types::TextureFlags::empty(),
            mip_levels,
        },
    )
}

pub(super) fn scattered_pipeline<'d>(
    device: &Device<'d>,
) -> Result<ComputePipeline<'d, AnySignature>> {
    let shader = device.create_shader_as::<ComputeStage>(&crate::api::shader::ShaderDesc {
        label: None,
        source: "import ngpu_std;\n[ngpu_compute]\n[numthreads(1, 1, 1)]\n\
                 void cs_main(Scattered<uint> data, ThreadId id) {}",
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

pub(super) fn record_binding<'d>(
    device: &Device<'d>,
    pipeline: &ComputePipeline<'d, AnySignature>,
    id: BindlessId<'d, AnyCategory, AnyAccess>,
) -> Result<CommandBuffer<'d>> {
    let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
    {
        let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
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
