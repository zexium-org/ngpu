use crate::types::Color;

use super::tests_common::*;
use super::types_a::*;

use super::*;
#[cfg(feature = "graphics")]
#[cfg(feature = "graphics")]
#[test]
fn test_surface_format_multiple_formats() {
    impl raw_window_handle::HasDisplayHandle for MockWindow {
        fn display_handle(
            &self,
        ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
            Ok(unsafe {
                raw_window_handle::DisplayHandle::borrow_raw(
                    raw_window_handle::RawDisplayHandle::Web(
                        raw_window_handle::WebDisplayHandle::new(),
                    ),
                )
            })
        }
    }
    impl raw_window_handle::HasWindowHandle for MockWindow {
        fn window_handle(
            &self,
        ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError> {
            Ok(unsafe {
                raw_window_handle::WindowHandle::borrow_raw(
                    raw_window_handle::RawWindowHandle::Web(
                        raw_window_handle::WebWindowHandle::new(0),
                    ),
                )
            })
        }
    }
    struct MockWindow;
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();

    let surface1 = backend
        .create_surface(device, &MockWindow, &MockWindow, &surface_config())
        .unwrap();
    assert_eq!(
        backend.surface_format(surface1),
        TextureFormat::Bgra8UnormSrgb
    );

    backend.default_surface_format = TextureFormat::Rgba8UnormSrgb;
    let surface2 = backend
        .create_surface(device, &MockWindow, &MockWindow, &surface_config())
        .unwrap();

    assert_eq!(
        backend.surface_format(surface1),
        TextureFormat::Bgra8UnormSrgb
    );
    assert_eq!(
        backend.surface_format(surface2),
        TextureFormat::Rgba8UnormSrgb
    );
}

#[test]
fn test_buffer_bindless_index() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();

    let buffer1 = backend
        .create_buffer(
            device,
            64,
            BufferKind::Broadcast,
            None,
            BufferFlags::empty(),
        )
        .unwrap();
    let buffer2 = backend
        .create_buffer(
            device,
            128,
            BufferKind::Scattered,
            None,
            BufferFlags::empty(),
        )
        .unwrap();
    let buffer3 = backend
        .create_buffer(
            device,
            256,
            BufferKind::Scattered,
            None,
            BufferFlags::empty(),
        )
        .unwrap();

    assert_eq!(backend.buffer_bindless_index(buffer1), Some(1));
    assert_eq!(backend.buffer_bindless_index(buffer2), Some(2));
    assert_eq!(backend.buffer_bindless_index(buffer3), Some(3));
}

#[test]
fn test_texture_bindless_index() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();

    let _buffer = backend
        .create_buffer(
            device,
            64,
            BufferKind::Broadcast,
            None,
            BufferFlags::empty(),
        )
        .unwrap();

    let texture1 = backend
        .create_texture(
            device,
            crate::backend::TextureExtent::single_level(256, 256),
            TextureFormat::Rgba8Unorm,
            TextureKind::Interpolated,
            TextureFlags::empty(),
        )
        .unwrap();
    let texture2 = backend
        .create_texture(
            device,
            crate::backend::TextureExtent::single_level(512, 512),
            TextureFormat::Rgba8Unorm,
            TextureKind::Interpolated,
            TextureFlags::empty(),
        )
        .unwrap();

    assert_eq!(backend.texture_bindless_index(texture1, 0), Some(2));
    assert_eq!(backend.texture_bindless_index(texture2, 0), Some(3));
}

#[test]
fn test_texture_bindless_index_rejects_missing_mip() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let texture = backend
        .create_texture(
            device,
            crate::backend::TextureExtent::single_level(4, 4),
            TextureFormat::Rgba8Unorm,
            TextureKind::Direct,
            TextureFlags::empty(),
        )
        .unwrap();

    assert!(backend.texture_bindless_index(texture, 0).is_some());
    assert_eq!(backend.texture_bindless_index(texture, 1), None);
}

#[test]
fn test_texture_bindless_slots_per_mip() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();

    let storage = mip_texture(&mut backend, device, TextureKind::Direct, 3);
    let slots: Vec<_> = (0..4)
        .map(|mip| backend.texture_bindless_index(storage, mip))
        .collect();
    assert_eq!(slots, [Some(1), Some(2), Some(3), None]);
    assert_eq!(backend.texture_bindless_sampled_index(storage), None);

    let dual = mip_texture(&mut backend, device, TextureKind::DirectInterpolated, 2);
    assert_eq!(backend.texture_bindless_index(dual, 0), Some(4));
    assert_eq!(backend.texture_bindless_index(dual, 1), Some(5));
    assert_eq!(backend.texture_bindless_sampled_index(dual), Some(6));

    let sampled = mip_texture(&mut backend, device, TextureKind::Interpolated, 3);
    assert_eq!(backend.texture_bindless_index(sampled, 0), Some(7));
    assert_eq!(backend.texture_bindless_index(sampled, 1), None);
    assert_eq!(backend.texture_bindless_sampled_index(sampled), Some(7));
}

#[test]
fn test_create_texture_rejects_invalid_mip_count() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    for mip_levels in [0, 5] {
        let result = backend.create_texture(
            device,
            crate::backend::TextureExtent {
                width: 8,
                height: 4,
                mip_levels,
            },
            TextureFormat::Rgba8Unorm,
            TextureKind::Direct,
            TextureFlags::empty(),
        );
        assert!(result.is_err(), "mip_levels {mip_levels} must be rejected");
    }
}

#[test]
fn test_write_texture_region_targets_mip_level() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let texture = mip_texture(&mut backend, device, TextureKind::Direct, 3);
    let region = |mip_level, width, height| crate::backend::TextureRegion {
        mip_level,
        x: 0,
        y: 0,
        width,
        height,
    };

    backend
        .write_texture_region(texture, region(1, 4, 2), &[7u8; 4 * 2 * 4])
        .unwrap();
    assert!(
        backend
            .texture_level_data(texture, 0)
            .iter()
            .all(|&byte| byte == 0)
    );
    assert!(
        backend
            .texture_level_data(texture, 1)
            .iter()
            .all(|&byte| byte == 7)
    );
    assert!(
        backend
            .texture_level_data(texture, 2)
            .iter()
            .all(|&byte| byte == 0)
    );

    assert!(
        backend
            .write_texture_region(texture, region(1, 5, 2), &[0u8; 40])
            .is_err()
    );
    assert!(
        backend
            .write_texture_region(texture, region(3, 1, 1), &[0u8; 4])
            .is_err()
    );
}

#[test]
fn test_texture_readback_reads_requested_mip_level() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let texture = mip_texture(&mut backend, device, TextureKind::Direct, 2);
    backend
        .write_texture_region(
            texture,
            crate::backend::TextureRegion {
                mip_level: 1,
                x: 0,
                y: 0,
                width: 4,
                height: 2,
            },
            &[9u8; 4 * 2 * 4],
        )
        .unwrap();

    let mut layout = backend
        .query_texture_copy_footprint(device, 4, 2, TextureFormat::Rgba8Unorm)
        .unwrap();
    layout.mip_level = 1;
    let staging = backend
        .alloc_texture_readback_staging(device, layout)
        .unwrap();
    backend
        .execute_copy_texture_to_readback(texture, staging, layout)
        .unwrap();
    let mut out = vec![0u8; usize::try_from(layout.logical_bytes).unwrap()];
    backend
        .read_texture_readback_staging(staging, layout, &mut out)
        .unwrap();
    assert!(out.iter().all(|&byte| byte == 9));
}

#[test]
fn test_sampler_bindless_index() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();

    let sampler1 = backend
        .create_sampler(device, &SamplerDesc::default())
        .unwrap();
    let sampler2 = backend
        .create_sampler(device, &SamplerDesc::default())
        .unwrap();

    assert_eq!(backend.sampler_bindless_index(sampler1), Some(1));
    assert_eq!(backend.sampler_bindless_index(sampler2), Some(2));
}

#[test]
fn test_bindless_indices_shared_namespace() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();

    let buffer1 = backend
        .create_buffer(
            device,
            64,
            BufferKind::Broadcast,
            None,
            BufferFlags::empty(),
        )
        .unwrap();
    let texture1 = backend
        .create_texture(
            device,
            crate::backend::TextureExtent::single_level(256, 256),
            TextureFormat::Rgba8Unorm,
            TextureKind::Interpolated,
            TextureFlags::empty(),
        )
        .unwrap();
    let sampler1 = backend
        .create_sampler(device, &SamplerDesc::default())
        .unwrap();
    let buffer2 = backend
        .create_buffer(
            device,
            128,
            BufferKind::Scattered,
            None,
            BufferFlags::empty(),
        )
        .unwrap();

    assert_eq!(backend.buffer_bindless_index(buffer1), Some(1));
    assert_eq!(backend.texture_bindless_index(texture1, 0), Some(2));
    assert_eq!(backend.sampler_bindless_index(sampler1), Some(3));
    assert_eq!(backend.buffer_bindless_index(buffer2), Some(4));
}

#[test]
fn test_bindless_index_invalid_handle() {
    let backend = MockBackend::new();

    assert_eq!(
        backend.buffer_bindless_index(crate::handles::BufferHandle::from_raw(999)),
        None
    );
    assert_eq!(
        backend.texture_bindless_index(crate::handles::TextureHandle::from_raw(999), 0),
        None
    );
    assert_eq!(
        backend.sampler_bindless_index(crate::handles::SamplerHandle::from_raw(999)),
        None
    );
}

#[cfg(feature = "graphics")]
#[test]
fn test_bind_resources_command_recording() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let target = backend
        .create_render_target_with_depth(device, &rgba_target(100, 100))
        .unwrap();

    let buffer1 = backend
        .create_buffer(
            device,
            64,
            BufferKind::Broadcast,
            None,
            BufferFlags::empty(),
        )
        .unwrap();
    let buffer2 = backend
        .create_buffer(
            device,
            128,
            BufferKind::Scattered,
            None,
            BufferFlags::empty(),
        )
        .unwrap();

    let commands = vec![RenderCommand::BindResources {
        buffers: vec![buffer1, buffer2],
    }];

    backend
        .render_to_target(device, target, &clear0(Color::BLACK), &commands)
        .unwrap();

    assert_eq!(backend.recorded_commands().len(), 1);
    assert_eq!(backend.recorded_commands()[0].len(), 1);

    match &backend.recorded_commands()[0][0] {
        RenderCommand::BindResources { buffers } => {
            assert_eq!(buffers.len(), 2);
            assert_eq!(buffers[0], buffer1);
            assert_eq!(buffers[1], buffer2);
        }
        _ => panic!("Expected BindResources command"),
    }
}

#[cfg(feature = "graphics")]
#[test]
fn test_bind_resources_raw_command_recording() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let target = backend
        .create_render_target_with_depth(device, &rgba_target(100, 100))
        .unwrap();

    let commands = vec![RenderCommand::BindResourcesRaw {
        indices: vec![0, 1, 2, 3],
        user: vec![],
        frame_table_base: 0,
    }];

    backend
        .render_to_target(device, target, &clear0(Color::BLACK), &commands)
        .unwrap();

    assert_eq!(backend.recorded_commands().len(), 1);
    assert_eq!(backend.recorded_commands()[0].len(), 1);

    match &backend.recorded_commands()[0][0] {
        RenderCommand::BindResourcesRaw { indices, .. } => {
            assert_eq!(*indices, vec![0, 1, 2, 3]);
        }
        _ => panic!("Expected BindResourcesRaw command"),
    }
}

#[test]
fn mock_bindless_capacity_reflects_request() {
    use crate::types::ResourceCategory;
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(
            0,
            crate::backend::DeviceCreateParams {
                bindless_capacity: std::num::NonZeroU32::new(8),
                retained_memory_budget: None,
            },
        )
        .unwrap();
    assert_eq!(
        backend.max_bindless_slots_per_category(device, ResourceCategory::Sampler),
        8
    );
    assert_eq!(
        backend.available_bindless_slots(device, ResourceCategory::Sampler),
        8
    );
    backend
        .create_sampler(device, &crate::types::SamplerDesc::default())
        .unwrap();
    assert_eq!(
        backend.available_bindless_slots(device, ResourceCategory::Sampler),
        7
    );
    let default_device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    assert_eq!(
        backend.max_bindless_slots_per_category(default_device, ResourceCategory::Texture),
        crate::runtime::DEFAULT_BINDLESS_CAPACITY.get()
    );
}
