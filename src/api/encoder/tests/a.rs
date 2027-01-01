use super::super::super::Result;
use super::super::super::pipeline::ComputePipelineDesc;
use super::super::super::resource::TextureDataLayout;
use super::super::*;
use super::{buffer, device, mip_texture};
use crate::api::Device;
use crate::backend::{GpuCommand, GraphCommand};
use crate::types::{MipLevels, ResourceAccess, SampledFormat, StorageFormat, TextureKindDesc};

#[test]
fn records_in_order_and_defers_validation_errors() -> Result<()> {
    let device = device()?;
    let (a, b) = (buffer(&device, 64)?, buffer(&device, 64)?);

    let mut encoder = device.create_command_encoder(None);
    encoder.copy_buffer_to_buffer(&a, 0, &b, 0, 64);
    encoder.barrier(&[ResourceBarrier::Buffer {
        buffer: &b,
        before: Usage {
            access: Access::Write,
            stage: Stage::Transfer,
        },
        after: Usage {
            access: Access::Read,
            stage: Stage::Compute,
        },
    }]);
    let recorded = encoder.finish()?;
    assert!(matches!(
        recorded.commands.as_slice(),
        [
            GraphCommand::Compute(GpuCommand::CopyBuffer { size: 64, .. }),
            GraphCommand::Compute(GpuCommand::ResourceBarrier(_))
        ]
    ));

    let mut invalid = device.create_command_encoder(None);
    invalid.copy_buffer_to_buffer(&a, 32, &b, 0, 64);
    assert!(invalid.finish().is_err());
    Ok(())
}

#[test]
fn clear_buffer_records_and_validates() -> Result<()> {
    let device = device()?;
    let a = buffer(&device, 64)?;

    let mut encoder = device.create_command_encoder(None);
    encoder.clear_buffer(&a, 16, None);
    encoder.clear_buffer(&a, 0, Some(8));
    let recorded = encoder.finish()?;
    assert!(matches!(
        recorded.commands.as_slice(),
        [
            GraphCommand::Compute(GpuCommand::ClearBuffer {
                offset: 16,
                size: 48,
                ..
            }),
            GraphCommand::Compute(GpuCommand::ClearBuffer {
                offset: 0,
                size: 8,
                ..
            })
        ]
    ));

    for (offset, size) in [(2, Some(8)), (0, Some(6)), (0, Some(0)), (32, Some(64))] {
        let mut invalid = device.create_command_encoder(None);
        invalid.clear_buffer(&a, offset, size);
        assert!(invalid.finish().is_err(), "offset {offset} size {size:?}");
    }
    Ok(())
}

#[test]
fn rejects_resources_and_submission_indices_from_another_device() -> Result<()> {
    let (device_a, queue_a) = Device::new((*crate::test_support::mock_runtime()).clone())?;
    let (device_b, queue_b) = Device::new((*crate::test_support::mock_runtime()).clone())?;
    let buffer_a = buffer(&device_a, 64)?;
    let buffer_b = buffer(&device_b, 64)?;

    assert!(queue_b.write_buffer_sync(&buffer_a, 0, &[0; 4]).is_err());
    let mut encoder = device_b.create_command_encoder(None);
    encoder.copy_buffer_to_buffer(&buffer_a, 0, &buffer_b, 0, 64);
    assert!(encoder.finish().is_err());

    let index = queue_a.submit([])?;
    assert!(!queue_b.is_complete(index));
    assert!(
        queue_b
            .poll(crate::api::Maintain::WaitForSubmission(index))
            .is_err()
    );
    Ok(())
}

#[test]
fn adjacent_barriers_coalesce_and_read_read_drops() -> Result<()> {
    let device = device()?;
    let (a, b) = (buffer(&device, 64)?, buffer(&device, 64)?);
    let mut encoder = device.create_command_encoder(None);
    // Read->read with unchanged kind is dropped.
    encoder.barrier(&[ResourceBarrier::Buffer {
        buffer: &a,
        before: Usage::COMPUTE_STORAGE_READ,
        after: Usage::VERTEX_STORAGE_READ,
    }]);
    encoder.barrier(&[ResourceBarrier::Buffer {
        buffer: &a,
        before: Usage::COPY_WRITE,
        after: Usage::COMPUTE_STORAGE_READ,
    }]);
    // Adjacent barriers merge: oldest before, union after.
    encoder.barrier(&[
        ResourceBarrier::Buffer {
            buffer: &a,
            before: Usage::COMPUTE_STORAGE_READ,
            after: Usage::VERTEX_STORAGE_READ,
        },
        ResourceBarrier::Buffer {
            buffer: &b,
            before: Usage::COPY_WRITE,
            after: Usage::COMPUTE_STORAGE_WRITE,
        },
    ]);
    let recorded = encoder.finish()?;
    let [GraphCommand::Compute(GpuCommand::ResourceBarrier(barriers))] =
        recorded.commands.as_slice()
    else {
        panic!(
            "expected one coalesced barrier command: {:?}",
            recorded.commands.len()
        );
    };
    assert_eq!(barriers.len(), 2);
    assert_eq!(barriers[0].before, Usage::COPY_WRITE);
    assert_eq!(
        barriers[0].after,
        Usage::COMPUTE_STORAGE_READ.union(Usage::VERTEX_STORAGE_READ)
    );
    assert_eq!(barriers[1].after, Usage::COMPUTE_STORAGE_WRITE);

    // Invalid usage is a validation error.
    let mut invalid = device.create_command_encoder(None);
    invalid.barrier(&[ResourceBarrier::Buffer {
        buffer: &a,
        before: Usage {
            access: Access::READ | Access::WRITE | Access::SAMPLED,
            stage: Stage::COMPUTE,
        },
        after: Usage::COMPUTE_STORAGE_READ,
    }]);
    assert!(invalid.finish().is_err());
    Ok(())
}

#[test]
fn declared_uses_emit_marker_before_dispatch() -> Result<()> {
    let device = device()?;
    let target = buffer(&device, 64)?;
    let shader = device.create_compute_shader(&crate::api::ShaderDesc {
        label: None,
        source: crate::shaders::GENERATE_MIPMAP,
        gpu_types: &[],
    })?;
    let pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
        label: None,
        shader: &shader,
    })?;

    let mut encoder = device.create_command_encoder(None);
    let pass = encoder.begin_compute_pass(None);
    let mut pass = pass.set_pipeline(&pipeline);
    pass.declare_uses(&[ResourceUse::buffer(&target, Access::Write)]);
    pass.dispatch_workgroups(
        crate::types::WorkgroupCount::ONE,
        crate::types::WorkgroupCount::ONE,
        crate::types::WorkgroupCount::ONE,
    );
    let _ = &pass;
    let recorded = encoder.finish()?;
    assert!(matches!(
        recorded.commands.as_slice(),
        [
            GraphCommand::Compute(GpuCommand::SetPipeline(_)),
            GraphCommand::Compute(GpuCommand::DeclaredUses(uses)),
            GraphCommand::Compute(GpuCommand::Dispatch { .. }),
        ] if uses.len() == 1
            && uses[0].usage == Usage::COMPUTE_STORAGE_WRITE
    ));

    // Unconsumed declarations error at finish.
    let mut encoder = device.create_command_encoder(None);
    let mut pass = encoder.begin_compute_pass(None);
    pass.declare_uses(&[ResourceUse::buffer(&target, Access::Read)]);
    let _ = &pass;
    assert!(encoder.finish().is_err());
    Ok(())
}

#[test]
fn generate_mipmaps_records_one_dispatch_and_barrier_per_level() -> Result<()> {
    let device = device()?;
    let texture = mip_texture(
        &device,
        TextureKindDesc::Direct {
            format: StorageFormat::Rgba8Unorm,
        },
        MipLevels::Full,
    )?;
    assert_eq!(texture.mip_levels(), 4);
    let mut encoder = device.create_command_encoder(None);
    encoder.generate_mipmaps(&texture);
    let recorded = encoder.finish()?;
    let count = |matches: fn(&GpuCommand) -> bool| {
        recorded
            .commands
            .iter()
            .filter(|command| matches!(command, GraphCommand::Compute(c) if matches(c)))
            .count()
    };
    assert_eq!(count(|c| matches!(c, GpuCommand::Dispatch { .. })), 3);
    assert_eq!(count(|c| matches!(c, GpuCommand::ResourceBarrier(_))), 3);
    // Barriers must keep storage-write state: a Compute/Read `after` would
    // move dst to a sampled layout (DX12 SRV) right before it is written.
    let compute_write = Usage::COMPUTE_STORAGE_WRITE;
    let mut barriers = 0;
    for command in &recorded.commands {
        let GraphCommand::Compute(GpuCommand::ResourceBarrier(list)) = command else {
            continue;
        };
        for barrier in list {
            assert_eq!(barrier.before, compute_write);
            assert_eq!(barrier.after, compute_write);
            barriers += 1;
        }
    }
    assert_eq!(barriers, 3);
    Ok(())
}

#[test]
fn generate_mipmaps_rejects_sampled_only_and_skips_single_level() -> Result<()> {
    let device = device()?;
    let sampled = mip_texture(
        &device,
        TextureKindDesc::Interpolated {
            format: SampledFormat::Rgba8Unorm,
        },
        MipLevels::Count(crate::types::nonzero_u32::<3>()),
    )?;
    let mut encoder = device.create_command_encoder(None);
    encoder.generate_mipmaps(&sampled);
    assert!(encoder.finish().is_err());

    let single = mip_texture(
        &device,
        TextureKindDesc::Direct {
            format: StorageFormat::Rgba8Unorm,
        },
        MipLevels::ONE,
    )?;
    let mut encoder = device.create_command_encoder(None);
    encoder.generate_mipmaps(&single);
    assert!(encoder.finish()?.commands.is_empty());
    Ok(())
}

#[test]
fn texture_slots_are_per_mip_and_region_checks_use_mip_extent() -> Result<()> {
    let device = device()?;
    let texture = mip_texture(
        &device,
        TextureKindDesc::DirectInterpolated {
            format: StorageFormat::Rgba8Unorm,
        },
        MipLevels::Count(crate::types::nonzero_u32::<3>()),
    )?;
    let ids: Vec<_> = (0..3)
        .map(|mip| texture.bindless_id(ResourceAccess::Write, mip))
        .collect();
    assert!(ids.iter().all(Option::is_some));
    assert_eq!(
        ids.iter()
            .flatten()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        3
    );
    assert_eq!(texture.bindless_id(ResourceAccess::Write, 3), None);
    assert_ne!(texture.bindless_id(ResourceAccess::Read, 0), ids[0]);
    let layout = |mip_level, width| TextureDataLayout {
        mip_level,
        x: 0,
        y: 0,
        width,
        height: 1,
    };
    assert!(texture.check_region(&layout(1, 4)).is_ok());
    assert!(texture.check_region(&layout(1, 5)).is_err());
    assert!(texture.check_region(&layout(3, 1)).is_err());
    assert!(
        mip_texture(
            &device,
            TextureKindDesc::Direct {
                format: StorageFormat::Rgba8Unorm,
            },
            MipLevels::Count(crate::types::nonzero_u32::<5>()),
        )
        .is_err()
    );
    Ok(())
}
