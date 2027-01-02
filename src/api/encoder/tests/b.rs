use super::super::super::Result;
use super::super::*;
use super::{buffer, device, device_with, record_binding, scattered_pipeline};
use crate::api::{BufferDesc, BufferKindDesc, BufferUsage, Device};
use crate::types::{ResourceAccess, ResourceCategory};

#[test]
fn set_bindings_accepts_valid_id_and_rejects_wrong_kind() -> Result<()> {
    let device = device()?;
    let pipeline = scattered_pipeline(&device)?;
    let scattered = buffer(&device, 64)?;
    let id = scattered
        .bindless_id(ResourceAccess::ReadWrite)
        .expect("scattered bindless id");
    assert_eq!(id.category(), ResourceCategory::Scattered);
    let _ = record_binding(&device, &pipeline, id)?;

    // Broadcast (CBV) into a Scattered slot is a kind mismatch.
    let broadcast = device.create_buffer(&BufferDesc {
        label: None,
        size: crate::types::nonzero_u64::<64>(),
        kind: BufferKindDesc::BROADCAST,
        usage: BufferUsage::empty(),
    })?;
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
    let sampler = device.create_sampler(&crate::types::SamplerDesc::default())?;
    let wrong = sampler
        .bindless_id()
        .expect("sampler bindless id")
        .erase_kind();
    assert!(record_binding(&device, &pipeline, wrong).is_err());
    Ok(())
}

#[test]
fn declare_miss_partial_declaration_is_validation_error() -> Result<()> {
    use crate::validation_env::Validation;
    // Record one dispatch binding a+b, declaring the first `declared`.
    let record = |validation: Validation, declared: usize| -> Result<CommandBuffer<'static>> {
        let device = device_with(validation)?;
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
        let mut encoder = device.create_command_encoder(None);
        {
            let pass = encoder.begin_compute_pass(None);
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
        encoder.finish()
    };

    // Partial declaration: b is bound but undeclared, so no barrier
    // would be derived for it.
    let error = record(Validation::DECLARE, 1)
        .err()
        .expect("partial declaration must be rejected");
    assert!(
        error
            .to_string()
            .contains("was not declared via declare_uses"),
        "unexpected error: {error}"
    );
    // Full declaration, no declaration (explicit-barrier style), and
    // validation off all record cleanly.
    let _ = record(Validation::DECLARE, 2)?;
    let _ = record(Validation::DECLARE, 0)?;
    let _ = record(Validation::empty(), 1)?;
    Ok(())
}

#[test]
fn declare_miss_bound_set_persists_across_dispatches() -> Result<()> {
    let device = device_with(crate::validation_env::Validation::DECLARE)?;
    let pipeline = scattered_pipeline(&device)?;
    let (a, b) = (buffer(&device, 64)?, buffer(&device, 64)?);
    let ids = [
        a.bindless_id(ResourceAccess::ReadWrite)
            .expect("a bindless id"),
        b.bindless_id(ResourceAccess::ReadWrite)
            .expect("b bindless id"),
    ];
    let mut encoder = device.create_command_encoder(None);
    {
        let pass = encoder.begin_compute_pass(None);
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
}

#[test]
fn declare_miss_indirect_buffer_must_be_declared() -> Result<()> {
    let device = device_with(crate::validation_env::Validation::DECLARE)?;
    let pipeline = scattered_pipeline(&device)?;
    let (data, args) = (buffer(&device, 64)?, buffer(&device, 64)?);
    let id = data
        .bindless_id(ResourceAccess::ReadWrite)
        .expect("data bindless id");
    let record = |declare_args: bool| -> Result<CommandBuffer<'static>> {
        let mut encoder = device.create_command_encoder(None);
        {
            let pass = encoder.begin_compute_pass(None);
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(&[id], crate::types::PushWords::EMPTY);
            let mut uses = vec![ResourceUse::buffer(&data, BufferUse::COMPUTE_STORAGE_WRITE)];
            if declare_args {
                uses.push(ResourceUse::buffer(&args, BufferUse::INDIRECT_READ));
            }
            pass.declare_uses(&uses);
            pass.dispatch_workgroups_indirect(&args, 0);
        }
        encoder.finish()
    };
    assert!(record(false).is_err());
    let _ = record(true)?;
    Ok(())
}

#[test]
fn user_words_at_limit_are_accepted() -> Result<()> {
    let device = device()?;
    let pipeline = scattered_pipeline(&device)?;
    let scattered = buffer(&device, 64)?;
    let id = scattered
        .bindless_id(ResourceAccess::ReadWrite)
        .expect("scattered bindless id");
    for push_only in [false, true] {
        let mut encoder = device.create_command_encoder(None);
        {
            let pass = encoder.begin_compute_pass(None);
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
}

#[test]
fn set_bindings_rejects_id_from_another_device() -> Result<()> {
    let (device_a, _queue_a) = Device::new((*crate::test_support::mock_runtime()).clone())?;
    let (device_b, _queue_b) = Device::new((*crate::test_support::mock_runtime()).clone())?;
    let pipeline = scattered_pipeline(&device_a)?;

    // The id outlives the resource but is rejected on another device.
    let foreign = buffer(&device_b, 64)?
        .bindless_id(ResourceAccess::ReadWrite)
        .expect("foreign bindless id");
    let error = record_binding(&device_a, &pipeline, foreign)
        .err()
        .expect("cross-device bindless id must be rejected");
    assert!(
        error.to_string().contains("different device"),
        "unexpected error: {error}"
    );

    // Same-device ids pass even when raw slots collide.
    let own_buffer = buffer(&device_a, 64)?;
    let own = own_buffer
        .bindless_id(ResourceAccess::ReadWrite)
        .expect("own bindless id");
    assert_ne!(own, foreign);
    let _ = record_binding(&device_a, &pipeline, own)?;
    Ok(())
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
    let device = device()?;
    let vertices = buffer(&device, 36)?;
    let accel = device.require_accel().expect("mock device supports accel");
    let blas = device.create_blas(
        accel,
        crate::types::nonzero_u32::<1>(),
        crate::types::nonzero_u32::<3>(),
        12,
    )?;
    // Unbuilt: no bindless id, and a TLAS build referencing it fails.
    assert!(blas.bindless_id().is_none());
    let tlas = device.create_tlas(accel, crate::types::nonzero_u32::<1>())?;
    let mut encoder = device.create_command_encoder(None);
    encoder.build_acceleration_structure(&AccelBuild::Tlas {
        dest: &tlas,
        instances: &[crate::api::AccelInstance {
            blas: &blas,
            transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            mask: 0xFF,
            custom_index: crate::api::InstanceCustomIndex::ZERO,
        }],
    });
    assert!(encoder.finish().is_err());

    // Out-of-range geometry (4 vertices need 48 bytes) fails; the tight
    // 3-vertex range passes and marks the BLAS built.
    let mut encoder = device.create_command_encoder(None);
    encoder.build_acceleration_structure(&AccelBuild::Blas {
        dest: &blas,
        vertex_buffer: &vertices,
        vertex_offset: 0,
        vertex_count: 4,
        vertex_stride: 12,
        index_buffer: None,
        index_offset: 0,
        index_count: 0,
    });
    assert!(encoder.finish().is_err());
    assert!(blas.bindless_id().is_none());

    let mut encoder = device.create_command_encoder(None);
    encoder.build_acceleration_structure(&AccelBuild::Blas {
        dest: &blas,
        vertex_buffer: &vertices,
        vertex_offset: 0,
        vertex_count: 3,
        vertex_stride: 12,
        index_buffer: None,
        index_offset: 0,
        index_count: 0,
    });
    let _ = encoder.finish()?;
    assert!(blas.bindless_id().is_some());
    Ok(())
}
