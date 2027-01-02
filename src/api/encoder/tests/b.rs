use super::super::super::error::Result;
use super::super::*;
use super::{buffer, record_binding, scattered_pipeline, with_device, with_device_with};
use crate::api::accel::{BlasDesc, TlasDesc};
use crate::api::device::SlotPolicy;
use crate::api::encoder::{CommandEncoderDesc, ComputePassDesc};
use crate::api::resource::BufferSlice;
use crate::api::resource::{BroadcastKind, BufferDesc, BufferUsage};
use crate::types::BroadcastPlacement;
use crate::types::{ResourceAccess, ResourceCategory};

#[test]
fn set_bindings_accepts_valid_id_and_rejects_wrong_kind() -> Result<()> {
    with_device(|device| -> Result<()> {
        let pipeline = scattered_pipeline(&device)?;
        let scattered = buffer(&device, 64)?;
        let id = scattered
            .bindless_id(ResourceAccess::ReadWrite)
            .expect("scattered bindless id");
        assert_eq!(id.category(), ResourceCategory::Scattered);
        let _ = record_binding(&device, &pipeline, id)?;

        // Broadcast (CBV) into a Scattered slot is a kind mismatch.
        let broadcast = device.create_buffer(
            SlotPolicy::Wait,
            &BufferDesc {
                label: None,
                size: crate::types::nonzero_u64::<64>(),
                kind: BroadcastKind {
                    placement: BroadcastPlacement::DeviceLocal,
                },
                usage: BufferUsage::empty(),
            },
        )?;
        let wrong = broadcast
            .bindless_id(ResourceAccess::Read)
            .expect("broadcast bindless id");
        assert_eq!(wrong.category(), ResourceCategory::Broadcast);
        let error = record_binding(&device, &pipeline, wrong)
            .err()
            .expect("wrong-kind bindless id must be rejected");
        assert!(
            error.to_string().contains("kind mismatch"),
            "unexpected error: {error}"
        );

        // Read (SRV) id into a Scattered (UAV) slot: same category,
        // wrong descriptor kind; reads zeros on DX12/WARP.
        let srv = scattered
            .bindless_id(ResourceAccess::Read)
            .expect("scattered SRV bindless id");
        let error = record_binding(&device, &pipeline, srv)
            .err()
            .expect("SRV id in Scattered slot must be rejected");
        assert!(
            error.to_string().contains("access mismatch"),
            "unexpected error: {error}"
        );

        // Same for samplers.
        let sampler =
            device.create_sampler(SlotPolicy::Wait, &crate::types::SamplerDesc::default())?;
        let wrong = sampler
            .bindless_id()
            .expect("sampler bindless id")
            .erase_kind();
        assert!(record_binding(&device, &pipeline, wrong).is_err());
        Ok(())
    })
}

#[test]
fn declare_miss_partial_declaration_is_validation_error() -> Result<()> {
    use crate::validation_env::Validation;
    // Record one dispatch binding a+b, declaring the first `declared`.
    let record = |validation: Validation, declared: usize| -> Result<()> {
        with_device_with(validation, |device| -> Result<()> {
            let pipeline = scattered_pipeline(&device)?;
            let buffers = [buffer(&device, 64)?, buffer(&device, 64)?];
            let ids: Vec<_> = buffers
                .iter()
                .map(|buffer| {
                    buffer
                        .bindless_id(ResourceAccess::ReadWrite)
                        .expect("bindless id")
                })
                .collect();
            let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
            {
                let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
                let mut pass = pass.set_pipeline(&pipeline);
                pass.set_bindings(&ids, crate::types::PushWords::EMPTY);
                if declared > 0 {
                    let uses: Vec<_> = buffers
                        .iter()
                        .take(declared)
                        .map(|buffer| ResourceUse::buffer(buffer, BufferUse::COMPUTE_STORAGE_WRITE))
                        .collect();
                    pass.declare_uses(&uses);
                }
                pass.dispatch_workgroups(
                    crate::types::WorkgroupCount::ONE,
                    crate::types::WorkgroupCount::ONE,
                    crate::types::WorkgroupCount::ONE,
                );
            }
            encoder.finish().map(|_| ())
        })
    };

    // Partial declaration: b is bound but undeclared, so no barrier
    // would be derived for it.
    let error = record(Validation::DECLARE, 1).expect_err("partial declaration must be rejected");
    assert!(
        error
            .to_string()
            .contains("was not declared via declare_uses"),
        "unexpected error: {error}"
    );
    // Full declaration, no declaration (explicit-barrier style), and
    // validation off all record cleanly.
    record(Validation::DECLARE, 2)?;
    record(Validation::DECLARE, 0)?;
    record(Validation::empty(), 1)?;
    Ok(())
}

#[test]
fn declare_miss_bound_set_persists_across_dispatches() -> Result<()> {
    with_device_with(
        crate::validation_env::Validation::DECLARE,
        |device| -> Result<()> {
            let pipeline = scattered_pipeline(&device)?;
            let (a, b) = (buffer(&device, 64)?, buffer(&device, 64)?);
            let ids = [
                a.bindless_id(ResourceAccess::ReadWrite)
                    .expect("a bindless id"),
                b.bindless_id(ResourceAccess::ReadWrite)
                    .expect("b bindless id"),
            ];
            let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
            {
                let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
                let mut pass = pass.set_pipeline(&pipeline);
                pass.set_bindings(&ids, crate::types::PushWords::EMPTY);
                pass.declare_uses(&[
                    ResourceUse::buffer(&a, BufferUse::COMPUTE_STORAGE_WRITE),
                    ResourceUse::buffer(&b, BufferUse::COMPUTE_STORAGE_WRITE),
                ]);
                pass.dispatch_workgroups(
                    crate::types::WorkgroupCount::ONE,
                    crate::types::WorkgroupCount::ONE,
                    crate::types::WorkgroupCount::ONE,
                );
                // Bindings persist; declaring only a for the second dispatch
                // leaves b undeclared.
                pass.declare_uses(&[ResourceUse::buffer(&a, BufferUse::COMPUTE_STORAGE_WRITE)]);
                pass.dispatch_workgroups(
                    crate::types::WorkgroupCount::ONE,
                    crate::types::WorkgroupCount::ONE,
                    crate::types::WorkgroupCount::ONE,
                );
            }
            assert!(encoder.finish().is_err());
            Ok(())
        },
    )
}

#[test]
fn declare_miss_indirect_buffer_must_be_declared() -> Result<()> {
    with_device_with(
        crate::validation_env::Validation::DECLARE,
        |device| -> Result<()> {
            let pipeline = scattered_pipeline(&device)?;
            let (data, args) = (buffer(&device, 64)?, buffer(&device, 64)?);
            let id = data
                .bindless_id(ResourceAccess::ReadWrite)
                .expect("data bindless id");
            let record = |declare_args: bool| -> Result<()> {
                let mut encoder =
                    device.create_command_encoder(&CommandEncoderDesc { label: None });
                {
                    let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
                    let mut pass = pass.set_pipeline(&pipeline);
                    pass.set_bindings(&[id], crate::types::PushWords::EMPTY);
                    let mut uses =
                        vec![ResourceUse::buffer(&data, BufferUse::COMPUTE_STORAGE_WRITE)];
                    if declare_args {
                        uses.push(ResourceUse::buffer(&args, BufferUse::INDIRECT_READ));
                    }
                    pass.declare_uses(&uses);
                    pass.dispatch_workgroups_indirect(
                        &BufferSlice::whole(&args).try_aligned::<4>().unwrap(),
                    );
                }
                encoder.finish().map(|_| ())
            };
            assert!(record(false).is_err());
            record(true)?;
            Ok(())
        },
    )
}

#[test]
fn user_words_at_limit_are_accepted() -> Result<()> {
    with_device(|device| -> Result<()> {
        let pipeline = scattered_pipeline(&device)?;
        let scattered = buffer(&device, 64)?;
        let id = scattered
            .bindless_id(ResourceAccess::ReadWrite)
            .expect("scattered bindless id");
        for push_only in [false, true] {
            let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
            {
                let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
                let mut pass = pass.set_pipeline(&pipeline);
                if push_only {
                    pass.set_push_constants(crate::types::PushWords::new([0; 8]));
                } else {
                    pass.set_bindings(&[id], crate::types::PushWords::new([0; 8]));
                }
                pass.dispatch_workgroups(
                    crate::types::WorkgroupCount::ONE,
                    crate::types::WorkgroupCount::ONE,
                    crate::types::WorkgroupCount::ONE,
                );
            }
            let _ = encoder.finish()?;
        }
        Ok(())
    })
}

#[test]
fn dispatch_dimension_limit_is_typed() {
    assert_eq!(
        crate::types::WorkgroupCount::from_u32(65535).map(crate::types::WorkgroupCount::get),
        Some(65535)
    );
    assert_eq!(crate::types::WorkgroupCount::from_u32(65536), None);
    assert!(crate::types::WorkgroupCount::try_from(65536).is_err());
}

#[test]
fn blas_geometry_and_unbuilt_instances_are_validated() -> Result<()> {
    with_device(|device| -> Result<()> {
        let vertices = buffer(&device, 36)?;
        let accel = device
            .capability_accel()
            .expect("mock device supports accel");
        let blas = device.create_blas(
            SlotPolicy::Wait,
            accel,
            &BlasDesc {
                label: None,
                max_triangles: crate::types::nonzero_u32::<1>(),
                max_vertices: crate::types::nonzero_u32::<3>(),
                vertex_stride: 12,
            },
        )?;
        // Unbuilt BLAS has no bindless_id and cannot be instanced:
        // both are type-level absences, not runtime checks. Empty
        // TLAS instances are rejected and return the dest.
        let tlas = device.create_tlas(
            SlotPolicy::Wait,
            accel,
            &TlasDesc {
                label: None,
                max_instances: crate::types::nonzero_u32::<1>(),
            },
        )?;
        let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
        let tlas = encoder
            .build_tlas(tlas, &[])
            .expect_err("empty instances rejected");
        assert!(encoder.finish().is_err());

        // Out-of-range geometry (4 vertices need 48 bytes) fails and
        // returns the unbuilt BLAS; the tight 3-vertex range passes.
        let geometry = |vertex_count| crate::api::encoder::BlasGeometry {
            vertex_buffer: &vertices,
            vertex_offset: 0,
            vertex_count,
            vertex_stride: 12,
            index_buffer: None::<
                &crate::api::resource::Buffer<'_, crate::api::resource::ScatteredKind>,
            >,
            index_offset: 0,
            index_count: 0,
        };
        let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
        let blas = encoder
            .build_blas(blas, &geometry(4))
            .expect_err("out-of-range geometry rejected");
        assert!(encoder.finish().is_err());

        let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
        let blas = encoder
            .build_blas(blas, &geometry(3))
            .expect("tight geometry builds");
        assert!(blas.bindless_id().is_some());
        let _ = encoder.finish()?;

        let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
        let tlas = encoder
            .build_tlas(
                tlas,
                &[crate::api::accel::AccelInstance {
                    blas: &blas,
                    transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    mask: 0xFF,
                    custom_index: crate::api::accel::InstanceCustomIndex::ZERO,
                }],
            )
            .expect("built instance builds");
        assert!(tlas.bindless_id().is_some());
        let _ = encoder.finish()?;
        Ok(())
    })
}
