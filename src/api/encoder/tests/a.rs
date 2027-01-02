use super::super::super::encoder::{CommandEncoderDesc, ComputePassDesc};
use super::super::super::error::Result;
use super::super::super::pipeline::ComputePipelineDesc;
use super::super::super::resource::TextureDataLayout;
use super::super::super::shader::ComputeStage;
use super::super::*;
use super::{buffer, mip_texture, with_device};
use crate::api::resource::BufferSlice;
use crate::api::resource::{DirectInterpolatedKind, DirectKind, InterpolatedKind};
use crate::backend::{GpuCommand, GraphCommand};
use crate::types::{MipLevels, ResourceAccess, SampledFormat, StorageFormat};

#[test]
fn records_in_order_and_defers_validation_errors() -> Result<()> {
    with_device(|device| -> Result<()> {
        let (a, b) = (buffer(&device, 64)?, buffer(&device, 64)?);

        let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
        encoder.copy_buffer(&BufferSlice::whole(&a), &BufferSlice::whole(&b));
        encoder.barrier::<_, crate::api::resource::AnyTextureKind>(&[ResourceBarrier::Buffer {
            buffer: &b,
            before: BufferUse::COPY_WRITE,
            after: BufferUse::COMPUTE_SHADER_READ,
        }]);
        let recorded = encoder.finish()?;
        assert!(matches!(
            recorded.commands.as_slice(),
            [
                GraphCommand::Compute(GpuCommand::CopyBuffer { size: 64, .. }),
                GraphCommand::Compute(GpuCommand::ResourceBarrier(_))
            ]
        ));

        // Out-of-range slices are unrepresentable: construction
        // rejects them before recording.
        assert!(BufferSlice::new(&a, 32, 64).is_err());
        let mut invalid = device.create_command_encoder(&CommandEncoderDesc { label: None });
        invalid.copy_buffer(
            &BufferSlice::new(&a, 0, 32).unwrap(),
            &BufferSlice::whole(&b),
        );
        assert!(invalid.finish().is_err());
        Ok(())
    })
}

#[test]
fn clear_buffer_records_and_validates() -> Result<()> {
    with_device(|device| -> Result<()> {
        let a = buffer(&device, 64)?;

        let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
        encoder.clear_buffer(
            &BufferSlice::new(&a, 16, 48)
                .unwrap()
                .try_aligned::<4>()
                .unwrap(),
        );
        encoder.clear_buffer(
            &BufferSlice::new(&a, 0, 8)
                .unwrap()
                .try_aligned::<4>()
                .unwrap(),
        );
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

        // Invalid ranges/alignment are unrepresentable as proven
        // slices: construction rejects them before recording.
        for (offset, size) in [(2, Some(8)), (0, Some(6)), (0, Some(0)), (32, Some(64))] {
            let slice = BufferSlice::new(&a, offset, size.unwrap_or(64 - offset));
            assert!(
                slice.is_err() || slice.unwrap().try_aligned::<4>().is_none(),
                "offset {offset} size {size:?}"
            );
        }
        Ok(())
    })
}

#[test]
fn adjacent_barriers_coalesce_and_read_read_drops() -> Result<()> {
    with_device(|device| -> Result<()> {
        let (a, b) = (buffer(&device, 64)?, buffer(&device, 64)?);
        let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
        // Read->read with unchanged kind is dropped.
        encoder.barrier::<_, crate::api::resource::AnyTextureKind>(&[ResourceBarrier::Buffer {
            buffer: &a,
            before: BufferUse::COMPUTE_STORAGE_READ,
            after: BufferUse::VERTEX_STORAGE_READ,
        }]);
        encoder.barrier::<_, crate::api::resource::AnyTextureKind>(&[ResourceBarrier::Buffer {
            buffer: &a,
            before: BufferUse::COPY_WRITE,
            after: BufferUse::COMPUTE_STORAGE_READ,
        }]);
        // Adjacent barriers merge: oldest before, union after.
        encoder.barrier::<_, crate::api::resource::AnyTextureKind>(&[
            ResourceBarrier::Buffer {
                buffer: &a,
                before: BufferUse::COMPUTE_STORAGE_READ,
                after: BufferUse::VERTEX_STORAGE_READ,
            },
            ResourceBarrier::Buffer {
                buffer: &b,
                before: BufferUse::COPY_WRITE,
                after: BufferUse::COMPUTE_STORAGE_WRITE,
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

        Ok(())
    })
}

#[test]
fn declared_uses_emit_marker_before_dispatch() -> Result<()> {
    with_device(|device| -> Result<()> {
        let target = buffer(&device, 64)?;
        let shader = device.create_shader_as::<ComputeStage>(&crate::api::shader::ShaderDesc {
            label: None,
            source: crate::shaders::GENERATE_MIPMAP,
            gpu_types: &[],
        })?;
        let pipeline = device.create_compute_pipeline::<crate::api::pipeline::AnySignature, _>(
            (),
            None,
            &ComputePipelineDesc {
                label: None,
                shader: &shader,
            },
        )?;

        let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
        let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
        let mut pass = pass.set_pipeline(&pipeline);
        pass.declare_uses(&[ResourceUse::buffer(
            &target,
            BufferUse::COMPUTE_STORAGE_WRITE,
        )]);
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
        let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
        let mut pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
        pass.declare_uses(&[ResourceUse::buffer(&target, BufferUse::COMPUTE_SHADER_READ)]);
        let _ = &pass;
        assert!(encoder.finish().is_err());
        Ok(())
    })
}

#[test]
fn generate_mipmaps_records_one_dispatch_and_barrier_per_level() -> Result<()> {
    with_device(|device| -> Result<()> {
        let texture = mip_texture(
            &device,
            DirectKind {
                format: StorageFormat::Rgba8Unorm,
            },
            MipLevels::Full,
        )?;
        assert_eq!(texture.mip_levels(), 4);
        let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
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
    })
}

#[test]
fn generate_mipmaps_rejects_sampled_only_and_skips_single_level() -> Result<()> {
    with_device(|device| -> Result<()> {
        let sampled = mip_texture(
            &device,
            InterpolatedKind {
                format: SampledFormat::Rgba8Unorm,
            },
            MipLevels::Count(crate::types::nonzero_u32::<3>()),
        )?;
        let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
        encoder.generate_mipmaps(&sampled);
        assert!(encoder.finish().is_err());

        let single = mip_texture(
            &device,
            DirectKind {
                format: StorageFormat::Rgba8Unorm,
            },
            MipLevels::ONE,
        )?;
        let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
        encoder.generate_mipmaps(&single);
        assert!(encoder.finish()?.commands.is_empty());
        Ok(())
    })
}

#[test]
fn texture_slots_are_per_mip_and_region_checks_use_mip_extent() -> Result<()> {
    with_device(|device| -> Result<()> {
        let texture = mip_texture(
            &device,
            DirectInterpolatedKind {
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
                DirectKind {
                    format: StorageFormat::Rgba8Unorm,
                },
                MipLevels::Count(crate::types::nonzero_u32::<5>()),
            )
            .is_err()
        );
        Ok(())
    })
}
