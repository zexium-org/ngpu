use super::tests_common::*;
use super::types_a::*;

use super::*;
#[cfg(feature = "graphics")]
use crate::types::{Color, ColorPassOps, LoadOp, RenderTargetSpec, StoreOp};

#[cfg(feature = "graphics")]
#[test]
fn test_multi_target_clears_each_attachment_independently() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let formats = [TextureFormat::Rgba8Unorm, TextureFormat::Rgba8Unorm];
    let target = backend
        .create_render_target_with_depth(
            device,
            &RenderTargetSpec {
                width: 2,
                height: 2,
                color_formats: &formats,
                samples: crate::types::SampleCount::X1,
                depth: None,
            },
        )
        .unwrap();

    let first = backend.render_target_texture(target, 0).unwrap();
    let second = backend.render_target_texture(target, 1).unwrap();
    assert_ne!(first, second);
    assert_ne!(
        backend.texture_bindless_index(first, 0),
        backend.texture_bindless_index(second, 0)
    );
    assert!(backend.render_target_texture(target, 2).is_none());
    assert_eq!(
        backend.target_format_lists_created(),
        vec![formats.to_vec()]
    );

    let ops = [ColorPassOps {
        index: 1,
        load: LoadOp::Clear(Color::RED),
        store: StoreOp::Store,
    }];
    backend.render_to_target(device, target, &ops, &[]).unwrap();
    assert!(
        backend
            .texture_level_data(first, 0)
            .iter()
            .all(|&byte| byte == 0)
    );
    assert_eq!(
        &backend.texture_level_data(second, 0)[..4],
        &[255, 0, 0, 255]
    );

    let out_of_range = [ColorPassOps { index: 2, ..ops[0] }];
    assert!(
        backend
            .render_to_target(device, target, &out_of_range, &[])
            .is_err()
    );

    backend.destroy_render_target(target);
    assert!(!backend.has_texture(first));
}

#[cfg(feature = "graphics")]
#[test]
fn test_mock_backend_creation() {
    let backend = MockBackend::new();
    assert_eq!(backend.enumerate_adapters().len(), 1);
    assert_eq!(backend.enumerate_adapters()[0].name, "Mock GPU");
}

#[test]
fn test_device_creation() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    assert!(backend.is_device_valid(device));

    backend.destroy_device(device);
    assert!(!backend.is_device_valid(device));
}

#[cfg(feature = "graphics")]
#[test]
fn test_render_target_creation() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();

    let _target = backend
        .create_render_target_with_depth(device, &rgba_target(800, 600))
        .unwrap();

    assert_eq!(backend.targets_created().len(), 1);
    assert_eq!(
        backend.targets_created()[0],
        (800, 600, TextureFormat::Rgba8Unorm)
    );
}

#[cfg(feature = "graphics")]
#[test]
fn test_render_without_readback() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let target = backend
        .create_render_target_with_depth(device, &rgba_target(100, 100))
        .unwrap();

    let commands: Vec<RenderCommand> = vec![];
    backend
        .render_to_target(device, target, &clear0(Color::RED), &commands)
        .unwrap();

    assert_eq!(backend.recorded_commands().len(), 1);
}

#[cfg(feature = "graphics")]
#[test]
fn test_multiple_renders_same_target() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let target = backend
        .create_render_target_with_depth(device, &rgba_target(10, 10))
        .unwrap();

    backend
        .render_to_target(device, target, &clear0(Color::RED), &[])
        .unwrap();
    backend
        .render_to_target(device, target, &clear0(Color::GREEN), &[])
        .unwrap();
    backend
        .render_to_target(device, target, &clear0(Color::BLUE), &[])
        .unwrap();

    assert_eq!(backend.recorded_commands().len(), 3);

    assert_eq!(backend.targets_created().len(), 1);
}

#[cfg(feature = "graphics")]
#[test]
fn test_indexed_drawing_commands() {
    use crate::types::IndexFormat;

    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let target = backend
        .create_render_target_with_depth(device, &rgba_target(100, 100))
        .unwrap();

    let index_buffer = backend
        .create_buffer(
            device,
            12,
            BufferKind::Scattered,
            None,
            BufferFlags::empty(),
        )
        .unwrap();

    let indices: [u16; 6] = [0, 1, 2, 2, 3, 0];
    backend
        .write_buffer(index_buffer, 0, bytemuck::cast_slice(&indices))
        .unwrap();

    let commands = vec![
        RenderCommand::SetIndexBuffer {
            buffer: index_buffer,
            offset: 0,
            format: IndexFormat::Uint16,
        },
        RenderCommand::DrawIndexed {
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        },
    ];

    backend
        .render_to_target(device, target, &clear0(Color::BLACK), &commands)
        .unwrap();

    assert_eq!(backend.recorded_commands().len(), 1);
    assert_eq!(backend.recorded_commands()[0].len(), 2);

    match &backend.recorded_commands()[0][0] {
        RenderCommand::SetIndexBuffer {
            buffer,
            offset,
            format,
        } => {
            assert_eq!(*buffer, index_buffer);
            assert_eq!(*offset, 0);
            assert_eq!(*format, IndexFormat::Uint16);
        }
        _ => panic!("Expected SetIndexBuffer command"),
    }

    match &backend.recorded_commands()[0][1] {
        RenderCommand::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            base_vertex,
            first_instance,
        } => {
            assert_eq!(*index_count, 6);
            assert_eq!(*instance_count, 1);
            assert_eq!(*first_index, 0);
            assert_eq!(*base_vertex, 0);
            assert_eq!(*first_instance, 0);
        }
        _ => panic!("Expected DrawIndexed command"),
    }
}

#[cfg(feature = "graphics")]
#[test]
fn test_indexed_drawing_with_offset() {
    use crate::types::IndexFormat;

    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let target = backend
        .create_render_target_with_depth(device, &rgba_target(100, 100))
        .unwrap();
    let index_buffer = backend
        .create_buffer(
            device,
            24,
            BufferKind::Scattered,
            None,
            BufferFlags::empty(),
        )
        .unwrap();

    let commands = vec![
        RenderCommand::SetIndexBuffer {
            buffer: index_buffer,
            offset: 12,
            format: IndexFormat::Uint32,
        },
        RenderCommand::DrawIndexed {
            index_count: 3,
            instance_count: 10,
            first_index: 0,
            base_vertex: 100,
            first_instance: 5,
        },
    ];

    backend
        .render_to_target(device, target, &clear0(Color::BLACK), &commands)
        .unwrap();

    match &backend.recorded_commands()[0][0] {
        RenderCommand::SetIndexBuffer { offset, format, .. } => {
            assert_eq!(*offset, 12);
            assert_eq!(*format, IndexFormat::Uint32);
        }
        _ => panic!("Expected SetIndexBuffer command"),
    }

    match &backend.recorded_commands()[0][1] {
        RenderCommand::DrawIndexed {
            base_vertex,
            first_instance,
            instance_count,
            ..
        } => {
            assert_eq!(*base_vertex, 100);
            assert_eq!(*first_instance, 5);
            assert_eq!(*instance_count, 10);
        }
        _ => panic!("Expected DrawIndexed command"),
    }
}

#[cfg(feature = "graphics")]
#[test]
fn test_surface_format_default() {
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

    let surface = backend
        .create_surface(device, &MockWindow, &MockWindow, &surface_config())
        .unwrap();

    assert_eq!(
        backend.surface_format(surface),
        TextureFormat::Bgra8UnormSrgb
    );
}

#[cfg(feature = "graphics")]
#[test]
fn test_surface_format_configurable() {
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

    backend.default_surface_format = TextureFormat::Rgba8Unorm;

    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();

    let surface = backend
        .create_surface(device, &MockWindow, &MockWindow, &surface_config())
        .unwrap();

    assert_eq!(backend.surface_format(surface), TextureFormat::Rgba8Unorm);
}

#[cfg(feature = "graphics")]
#[test]
fn begin_frame_propagates_each_surface_error_once() {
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
    let ctx = backend.create_context(device).unwrap();
    let surface = backend
        .create_surface(device, &MockWindow, &MockWindow, &surface_config())
        .unwrap();

    for expected in [
        crate::error::SurfaceError::Outdated,
        crate::error::SurfaceError::Lost,
        crate::error::SurfaceError::Timeout,
        crate::error::SurfaceError::Occluded,
    ] {
        backend.next_acquire_error = Some(expected);
        let error = backend.begin_frame(surface, ctx).unwrap_err();
        assert_eq!(
            error.downcast_ref::<crate::error::SurfaceError>(),
            Some(&expected)
        );
    }
    assert!(backend.begin_frame(surface, ctx).is_ok());
}
