use crate::types::Color;

use super::tests_common::*;
use super::types_a::*;

use super::*;
#[cfg(feature = "graphics")]
#[test]
fn test_compute_bind_resources_recording() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();

    let buffer1 = backend
        .create_buffer(
            device,
            64,
            BufferKind::Scattered,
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

    let idx1 = backend.buffer_bindless_index(buffer1).unwrap();
    let idx2 = backend.buffer_bindless_index(buffer2).unwrap();
    let commands = vec![
        GpuCommand::BindResourcesRaw {
            indices: vec![idx1, idx2],
            user: Vec::new(),
            frame_table_base: 0,
        },
        GpuCommand::Dispatch {
            label: None,
            workgroups_x: 8,
            workgroups_y: 8,
            workgroups_z: 1,
        },
    ];

    let ctx = backend.create_context(device).unwrap();
    let tv = backend.submit_standalone(ctx, commands, None).unwrap();
    backend.wait_until(ctx, tv).unwrap();

    assert_eq!(backend.recorded_compute_commands().len(), 1);
    assert_eq!(backend.recorded_compute_commands()[0].len(), 2);

    match &backend.recorded_compute_commands()[0][0] {
        GpuCommand::BindResourcesRaw { indices, .. } => {
            assert_eq!(indices.as_slice(), &[idx1, idx2]);
        }
        _ => panic!("Expected BindResourcesRaw command"),
    }
}

#[cfg(feature = "graphics")]
#[test]
fn submit_graph_does_not_cpu_wait() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let target = backend
        .create_render_target_with_depth(device, &rgba_target(8, 8))
        .unwrap();

    let commands = vec![
        GraphCommand::Compute(GpuCommand::SetPipeline(
            crate::handles::ComputePipelineHandle::from_raw(1),
        )),
        GraphCommand::Compute(GpuCommand::Dispatch {
            label: None,
            workgroups_x: 1,
            workgroups_y: 1,
            workgroups_z: 1,
        }),
        GraphCommand::Render {
            target,
            colors: clear0(Color::RED).to_vec(),
            attachments: vec![backend.render_target_texture(target, 0).unwrap()],
            depth_attachment: None,
            commands: vec![],
        },
        GraphCommand::Compute(GpuCommand::SetPipeline(
            crate::handles::ComputePipelineHandle::from_raw(1),
        )),
        GraphCommand::Compute(GpuCommand::Dispatch {
            label: None,
            workgroups_x: 1,
            workgroups_y: 1,
            workgroups_z: 1,
        }),
    ];

    assert_eq!(backend.wait_until_count(), 0);
    let ctx = backend.create_context(device).unwrap();
    backend.submit_graph(ctx, commands, None).unwrap();
    assert_eq!(
        backend.wait_until_count(),
        0,
        "submit_graph should not call wait_until (no CPU waits)"
    );
}

#[cfg(feature = "graphics")]
#[test]
fn acquire_release_pairs_on_mock() {
    struct MockWindow;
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

    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let ctx = backend.create_context(device).unwrap();
    let surface = backend
        .create_surface(device, &MockWindow, &MockWindow, &surface_config())
        .unwrap();

    let (frame, _tex) = backend.begin_frame(surface, ctx).unwrap();
    assert_eq!(mock_pending_acquire(&backend, surface), 1);

    mock_present(&mut backend, frame, 0);
    assert_eq!(mock_pending_acquire(&backend, surface), 0);

    let signals = backend.poll_signals(ctx, backend.gpu_progress(ctx));
    // Swapchain signals coalesce per image_index: the acquire is
    // superseded by the return of the same image before this drain,
    // so only the latest state is delivered.
    assert!(!signals.iter().any(|s| {
        matches!(
            s,
            crate::signal::QueuedSignal::Client(crate::signal::Signal::SwapchainAcquired { .. })
        )
    }));
    assert!(signals.iter().any(|s| {
        matches!(
            s,
            crate::signal::QueuedSignal::Client(crate::signal::Signal::SwapchainReturned { .. })
        )
    }));
}

#[cfg(feature = "graphics")]
#[test]
fn surface_frame_signals_stay_on_presenting_context() {
    struct MockWindow;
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

    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let ctx_a = backend.create_context(device).unwrap();
    let ctx_b = backend.create_context(device).unwrap();
    let surface = backend
        .create_surface(device, &MockWindow, &MockWindow, &surface_config())
        .unwrap();

    let (frame, _tex) = backend.begin_frame(surface, ctx_a).unwrap();
    assert_eq!(
        backend.poll_signals(ctx_b, backend.gpu_progress(ctx_b)),
        [] as [crate::signal::QueuedSignal; 0]
    );

    let tv = backend.submit_frame(&frame).unwrap();
    assert_eq!(backend.gpu_progress(ctx_a), tv);
    assert_eq!(backend.gpu_progress(ctx_b), 0);

    mock_present(&mut backend, frame, tv);
    let a_signals = backend.poll_signals(ctx_a, backend.gpu_progress(ctx_a));
    assert!(a_signals.iter().any(|s| {
        matches!(
            s,
            crate::signal::QueuedSignal::Client(crate::signal::Signal::SwapchainReturned { .. })
        )
    }));
    assert_eq!(
        backend.poll_signals(ctx_b, backend.gpu_progress(ctx_b)),
        [] as [crate::signal::QueuedSignal; 0]
    );
}

#[cfg(feature = "graphics")]
#[test]
fn counter_zero_after_resize() {
    struct MockWindow;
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

    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let ctx = backend.create_context(device).unwrap();
    let surface = backend
        .create_surface(device, &MockWindow, &MockWindow, &surface_config())
        .unwrap();

    let (_frame, _tex) = backend.begin_frame(surface, ctx).unwrap();
    assert_eq!(mock_pending_acquire(&backend, surface), 1);

    backend.surface_resize(surface, 1024, 768).unwrap();
    assert_eq!(mock_pending_acquire(&backend, surface), 0);

    let signals = backend.poll_signals(ctx, backend.gpu_progress(ctx));
    assert!(!signals.iter().any(|s| {
        matches!(
            s,
            crate::signal::QueuedSignal::Client(crate::signal::Signal::SwapchainReturned { .. })
        )
    }));
}

#[cfg(feature = "graphics")]
#[test]
fn abandon_frame_settles_pending_and_signals_return_once() {
    struct MockWindow;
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

    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let ctx = backend.create_context(device).unwrap();
    let surface = backend
        .create_surface(device, &MockWindow, &MockWindow, &surface_config())
        .unwrap();

    let (_frame, _tex) = backend.begin_frame(surface, ctx).unwrap();
    assert_eq!(mock_pending_acquire(&backend, surface), 1);
    backend.abandon_frame(surface, ctx).unwrap();
    assert_eq!(mock_pending_acquire(&backend, surface), 0);
    // Idempotent: a second abandon neither decrements nor re-signals.
    backend.abandon_frame(surface, ctx).unwrap();
    assert_eq!(mock_pending_acquire(&backend, surface), 0);

    let signals = backend.poll_signals(ctx, backend.gpu_progress(ctx));
    let returned = signals
        .iter()
        .filter(|s| {
            matches!(
                s,
                crate::signal::QueuedSignal::Client(
                    crate::signal::Signal::SwapchainReturned { .. }
                )
            )
        })
        .count();
    assert_eq!(returned, 1);

    // The next frame can be acquired after abandon.
    let (frame, _tex) = backend.begin_frame(surface, ctx).unwrap();
    assert_eq!(mock_pending_acquire(&backend, surface), 1);
    mock_present(&mut backend, frame, 0);
    assert_eq!(mock_pending_acquire(&backend, surface), 0);
    // Abandon after present is a no-op.
    backend.abandon_frame(surface, ctx).unwrap();
    assert_eq!(mock_pending_acquire(&backend, surface), 0);
}

#[test]
fn destroy_context_floors_device_retired_when_signaled_lags_submitted() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let ctx = backend.create_context(device).unwrap();
    {
        let state = backend.context_arc(ctx).expect("context exists");
        let mut state = state.lock_unpoisoned();
        state.completed = 7;
        state.last_submitted_seq = 10;
    }
    backend
        .shared
        .tables
        .read()
        .devices
        .get(&device)
        .unwrap()
        .timeline_next
        .store(10, std::sync::atomic::Ordering::Relaxed);

    crate::backend::destroy_context_mut(&mut backend, ctx);

    assert_eq!(
        backend.device_retired(device),
        10,
        "retired floor must include last_submitted_seq after destroy removes the context"
    );
}

#[test]
fn barrier_write_then_read_needs_barrier() {
    let (backend, _device, ctx, buffer) = barrier_setup();
    let err = backend
        .submit_standalone(
            ctx,
            vec![
                declared(buffer, WRITE),
                dispatch(),
                declared(buffer, READ),
                dispatch(),
            ],
            None,
        )
        .expect_err("write -> read without barrier must fail");
    assert!(err.to_string().contains("barrier violation"), "{err}");
    // Nothing recorded or committed: the corrected stream succeeds on the same backend.
    assert_eq!(
        backend.recorded_compute_commands(),
        Vec::<Vec<GpuCommand>>::new()
    );
    backend
        .submit_standalone(
            ctx,
            vec![
                declared(buffer, WRITE),
                dispatch(),
                barrier_cmd(buffer, WRITE, READ),
                declared(buffer, READ),
                dispatch(),
            ],
            None,
        )
        .expect("write -> barrier -> read");
}

#[test]
fn barrier_write_then_write_needs_barrier() {
    let (backend, _device, ctx, buffer) = barrier_setup();
    backend
        .submit_standalone(
            ctx,
            vec![
                declared(buffer, WRITE),
                dispatch(),
                declared(buffer, WRITE),
                dispatch(),
            ],
            None,
        )
        .expect_err("write -> write without barrier must fail");
    backend
        .submit_standalone(
            ctx,
            vec![
                declared(buffer, WRITE),
                dispatch(),
                barrier_cmd(buffer, WRITE, WRITE),
                declared(buffer, WRITE),
                dispatch(),
            ],
            None,
        )
        .expect("write -> barrier -> write");
}
