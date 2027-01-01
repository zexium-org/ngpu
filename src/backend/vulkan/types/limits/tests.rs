use super::*;
use crate::types::{Blend, BlendState, ColorWrites, RenderFormat, VertexAttribute, VertexFormat};

fn generous() -> DeviceLimits {
    DeviceLimits {
        max_image_dimension_2d: 16384,
        max_uniform_buffer_range: 65536,
        max_storage_buffer_range: 1 << 27,
        min_storage_buffer_offset_alignment: 256,
        optimal_buffer_copy_offset_alignment: 64,
        max_vertex_input_attributes: 32,
        max_vertex_input_attribute_offset: 2047,
        max_vertex_input_binding_stride: 2048,
        max_fragment_output_attachments: 8,
        max_color_attachments: 8,
        max_framebuffer_width: 16384,
        max_framebuffer_height: 16384,
        max_viewport_dimensions: [16384, 16384],
        max_sampler_anisotropy: 16.0,
        independent_blend: true,
        max_memory_allocation_size: 1 << 32,
        max_buffer_size: 1 << 32,
        descriptor_update_after_bind: DescriptorUpdateAfterBindLimits {
            samplers: 16384,
            uniform_buffers: 16384,
            storage_buffers: 16384,
            sampled_images: 16384,
            storage_images: 16384,
            per_stage_samplers: 16384,
            per_stage_uniform_buffers: 16384,
            per_stage_storage_buffers: 16384,
            per_stage_sampled_images: 16384,
            per_stage_storage_images: 16384,
            per_stage_resources: 81920,
            all_pools_total: 81920,
        },
        mesh: Some(MeshLimits {
            mesh_work_group_total: 1 << 22,
            mesh_work_groups: [65535; 3],
            task_work_group_total: 1 << 22,
            task_work_groups: [65535; 3],
        }),
        accel: Some(AccelLimits {
            max_geometry_count: 1 << 24,
            max_instance_count: 1 << 24,
            max_primitive_count: 1 << 29,
            max_descriptor_set_update_after_bind: 16384,
            max_per_stage_descriptor_update_after_bind: 16384,
            scratch_offset_alignment: 128,
        }),
    }
}

#[test]
fn buffer_checks_cover_size_allocation_and_uniform_range() {
    let limits = generous();
    assert!(limits.validate_buffer(1024, 1024, true).is_ok());
    assert!(limits.validate_buffer(0, 0, false).is_err());
    let error = limits
        .validate_buffer((1 << 32) + 1, 1, false)
        .unwrap_err()
        .to_string();
    assert!(error.contains("maxBufferSize"), "{error}");
    let mut small_alloc = generous();
    small_alloc.max_memory_allocation_size = 4096;
    let error = small_alloc
        .validate_buffer(8192, 8192, false)
        .unwrap_err()
        .to_string();
    assert!(error.contains("maxMemoryAllocationSize"), "{error}");
    // Storage buffers window past the range; uniform buffers cannot.
    assert!(limits.validate_buffer(1 << 20, 1 << 20, false).is_ok());
    let error = limits
        .validate_buffer(1 << 20, 1 << 20, true)
        .unwrap_err()
        .to_string();
    assert!(error.contains("maxUniformBufferRange"), "{error}");
    assert!(limits.validate_buffer(65536, 65536, true).is_ok());
}

#[test]
fn render_target_checks_framebuffer_viewport_and_color_count() {
    let mut limits = generous();
    limits.max_viewport_dimensions = [8192, 16384];
    assert!(limits.validate_render_target(8192, 16384, 8).is_ok());
    assert!(limits.validate_render_target(8193, 16, 1).is_err());
    assert!(limits.validate_render_target(16, 16385, 1).is_err());
    assert!(limits.validate_render_target(0, 16, 1).is_err());
    assert!(limits.validate_render_target(16, 16, 9).is_err());
}

fn target(blend: Blend, write_mask: ColorWrites) -> ColorTargetState {
    ColorTargetState {
        format: RenderFormat::Rgba8Unorm,
        blend,
        write_mask,
    }
}

#[test]
fn color_targets_check_fragment_outputs_and_independent_blend() {
    let mut limits = generous();
    limits.max_fragment_output_attachments = 4;
    let five = vec![target(Blend::Replace, ColorWrites::ALL); 5];
    let error = limits
        .validate_color_targets(&five)
        .unwrap_err()
        .to_string();
    assert!(error.contains("maxFragmentOutputAttachments"), "{error}");

    limits.max_fragment_output_attachments = 8;
    limits.independent_blend = false;
    let differing = [
        target(Blend::State(BlendState::ALPHA), ColorWrites::ALL),
        target(Blend::Replace, ColorWrites::ALL),
    ];
    assert!(limits.validate_color_targets(&differing).is_err());
    let differing_mask = [
        target(Blend::Replace, ColorWrites::ALL),
        target(Blend::Replace, ColorWrites::RED),
    ];
    assert!(limits.validate_color_targets(&differing_mask).is_err());
    let uniform = [target(Blend::State(BlendState::ALPHA), ColorWrites::ALL); 4];
    assert!(limits.validate_color_targets(&uniform).is_ok());
    limits.independent_blend = true;
    assert!(limits.validate_color_targets(&differing).is_ok());
}

#[test]
fn vertex_input_checks_count_location_offset_and_stride() {
    let limits = generous();
    let attribute = |location, offset| VertexAttribute {
        location,
        format: VertexFormat::Float32x4,
        offset,
    };
    let layout = VertexBufferLayout {
        stride: 32,
        attributes: vec![attribute(0, 0), attribute(1, 16)],
    };
    assert!(limits.validate_vertex_input(&layout).is_ok());
    assert!(
        limits
            .validate_vertex_input(&VertexBufferLayout::empty())
            .is_ok()
    );
    let bad_stride = VertexBufferLayout {
        stride: 4096,
        attributes: vec![attribute(0, 0)],
    };
    assert!(limits.validate_vertex_input(&bad_stride).is_err());
    let bad_location = VertexBufferLayout {
        stride: 16,
        attributes: vec![attribute(32, 0)],
    };
    assert!(limits.validate_vertex_input(&bad_location).is_err());
    let bad_offset = VertexBufferLayout {
        stride: 16,
        attributes: vec![attribute(0, 2048)],
    };
    assert!(limits.validate_vertex_input(&bad_offset).is_err());
    let duplicate = VertexBufferLayout {
        stride: 32,
        attributes: vec![attribute(1, 0), attribute(1, 16)],
    };
    assert!(limits.validate_vertex_input(&duplicate).is_err());
    let many = VertexBufferLayout {
        stride: 16,
        attributes: (0..33).map(|location| attribute(location, 0)).collect(),
    };
    assert!(limits.validate_vertex_input(&many).is_err());
}

#[test]
fn accel_counts_and_scratch_alignment() {
    let mut limits = generous();
    assert!(limits.validate_accel_count(false, 1 << 29).is_ok());
    assert!(limits.validate_accel_count(false, (1 << 29) + 1).is_err());
    assert!(limits.validate_accel_count(true, (1 << 24) + 1).is_err());
    limits.accel = None;
    assert!(limits.validate_accel_count(true, 1).is_err());

    let limits = generous();
    assert_eq!(limits.padded_scratch_size(100), 256);
    assert_eq!(limits.padded_scratch_size(128), 256);
    assert_eq!(scratch_address_offset(0x1000, 128), 0);
    assert_eq!(scratch_address_offset(0x1001, 128), 127);
    assert_eq!(scratch_address_offset(0x1001, 1), 0);
    // Padded size always leaves the build size after the offset.
    for address in [0_u64, 1, 63, 127, 129, 4095] {
        let offset = scratch_address_offset(address, 128);
        assert!(offset + 100 <= limits.padded_scratch_size(100));
    }
}

#[test]
fn image_checks_core_and_format_limits() {
    let limits = generous();
    let format = ImageFormatLimits {
        max_width: 8192,
        max_height: 8192,
        max_mip_levels: 14,
        max_resource_size: 1 << 31,
        sample_counts: 0b101,
    };
    assert!(
        limits
            .validate_image(8192, 8192, 14, 0b100, &format)
            .is_ok()
    );
    assert!(limits.validate_image(8193, 16, 1, 1, &format).is_err());
    assert!(limits.validate_image(16, 16, 15, 1, &format).is_err());
    assert!(limits.validate_image(16, 16, 1, 0b10, &format).is_err());
    let mut small_core = generous();
    small_core.max_image_dimension_2d = 4096;
    assert!(small_core.validate_image(8192, 16, 1, 1, &format).is_err());
}

#[test]
fn bindless_capacity_resolves_against_every_ceiling() {
    use std::num::NonZeroU32;
    let nz = |n| NonZeroU32::new(n);
    // Generous five-binding ceilings admit the portable default; the
    // six-binding totals (81920 / 6) lower it when accel is enabled.
    let limits = generous();
    assert_eq!(limits.bindless_capacity(None, false).unwrap(), 16384);
    assert_eq!(limits.bindless_capacity(None, true).unwrap(), 81920 / 6);
    assert_eq!(
        limits.bindless_capacity(nz(81920 / 6), true).unwrap(),
        81920 / 6
    );
    let error = limits
        .bindless_capacity(nz(16384), true)
        .unwrap_err()
        .to_string();
    assert!(error.contains("16384"), "{error}");
    assert!(error.contains(&(81920 / 6).to_string()), "{error}");

    // A device below the default resolves down instead of failing;
    // per-stage and category limits both bind.
    let mut small = generous();
    small.descriptor_update_after_bind.per_stage_samplers = 1024;
    assert_eq!(small.bindless_capacity(None, false).unwrap(), 1024);
    assert!(small.bindless_capacity(nz(1025), false).is_err());
    small.descriptor_update_after_bind.storage_buffers = 512;
    assert_eq!(small.bindless_capacity(None, false).unwrap(), 512);

    // Accel limits bind only when accel is enabled.
    let mut accel_small = generous();
    accel_small
        .accel
        .as_mut()
        .unwrap()
        .max_per_stage_descriptor_update_after_bind = 256;
    assert_eq!(accel_small.bindless_capacity(None, false).unwrap(), 16384);
    assert_eq!(accel_small.bindless_capacity(None, true).unwrap(), 256);
    accel_small.accel = None;
    assert!(accel_small.bindless_capacity(None, true).is_err());

    // At or below the frame-table reservation nothing is usable,
    // requested or device-imposed.
    assert!(limits.bindless_capacity(nz(2), false).is_err());
    assert_eq!(limits.bindless_capacity(nz(3), false).unwrap(), 3);
    let mut tiny = generous();
    tiny.descriptor_update_after_bind.samplers = 2;
    let error = tiny.bindless_capacity(None, false).unwrap_err().to_string();
    assert!(error.contains("frame table"), "{error}");
}
