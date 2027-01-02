use super::tests_common::*;
use super::types_a::*;

use super::*;
#[cfg(feature = "graphics")]
#[cfg(feature = "graphics")]
#[test]
fn barrier_compute_write_then_render_declared_read() {
    let (mut backend, device, ctx, buffer) = barrier_setup();
    let target = backend
        .create_render_target_with_depth(device, &rgba_target(8, 8))
        .unwrap();
    let attachment = backend.render_target_texture(target, 0).unwrap();
    let texture = backend
        .create_texture(
            device,
            crate::backend::TextureExtent::single_level(8, 8),
            TextureFormat::Rgba8Unorm,
            TextureKind::DirectInterpolated,
            TextureFlags::empty(),
        )
        .unwrap();
    let render_read = Usage::new(
        Access::READ | Access::SAMPLED,
        Stage::VERTEX | Stage::FRAGMENT | Stage::MESH,
    );
    let sampled = backend.texture_bindless_sampled_index(texture).unwrap();
    let segment = |indices: Vec<u32>| {
        render_segment_cmd(
            target,
            attachment,
            vec![
                RenderCommand::BindResourcesRaw {
                    indices,
                    user: Vec::new(),
                    frame_table_base: 0,
                },
                draw_cmd(),
            ],
        )
    };

    // Inferred fragment sampled read against the pending compute write fails.
    backend
        .submit_graph(
            ctx,
            vec![
                GraphCommand::Compute(declared_texture(texture, Usage::COMPUTE_STORAGE_WRITE)),
                GraphCommand::Compute(dispatch()),
                segment(vec![sampled]),
            ],
            None,
        )
        .expect_err("undeclared draw read after compute write must fail");

    // Declared read with its barrier passes; the segment also binds `buffer` declared read,
    // proving bindless inference (conservative write) did not run on top.
    let buffer_index = backend.buffer_bindless_index(buffer).unwrap();
    let render_buffer_read = Usage::new(
        Access::READ | Access::STORAGE | Access::UNIFORM,
        Stage::VERTEX | Stage::FRAGMENT | Stage::MESH,
    );
    backend
        .submit_graph(
            ctx,
            vec![
                GraphCommand::Compute(declared_texture(texture, Usage::COMPUTE_STORAGE_WRITE)),
                GraphCommand::Compute(dispatch()),
                GraphCommand::Compute(barrier_texture_cmd(
                    texture,
                    Usage::COMPUTE_STORAGE_WRITE,
                    render_read,
                )),
                GraphCommand::Compute(GpuCommand::DeclaredUses(vec![
                    crate::backend::DeclaredUse {
                        resource: BarrierResource::Texture(texture),
                        usage: render_read,
                    },
                    crate::backend::DeclaredUse {
                        resource: BarrierResource::Buffer(buffer),
                        usage: render_buffer_read,
                    },
                ])),
                segment(vec![sampled, buffer_index]),
            ],
            None,
        )
        .expect("compute write -> barrier -> render declared read");

    // Read-to-read across the segment boundary needs no barrier.
    backend
        .submit_graph(
            ctx,
            vec![
                GraphCommand::Compute(declared_texture(texture, Usage::COMPUTE_SAMPLED_READ)),
                GraphCommand::Compute(dispatch()),
            ],
            None,
        )
        .expect("sampled read after render declared read");
}

#[test]
fn barrier_validation_can_be_disabled() {
    let (mut backend, _device, ctx, buffer) = barrier_setup();
    backend.barrier_validation = false;
    backend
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
        .expect("validation disabled absorbs the hazard");
}

/// Both submits must reach the rendezvous, which holds no locks; under the old global-mutex
/// design the second could never arrive.
#[test]
fn parallel_submit_sessions_rendezvous() {
    use crate::backend::GpuBackendSubmitSession;
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let ctx_a = backend.create_context(device).unwrap();
    let ctx_b = backend.create_context(device).unwrap();
    let dummy = || {
        Arc::new(Mutex::new(
            Box::new(MockBackend::new()) as Box<dyn GpuBackendMut>
        ))
    };
    let session_a = backend
        .clone_context_submit_session(ctx_a, dummy())
        .unwrap();
    let session_b = backend
        .clone_context_submit_session(ctx_b, dummy())
        .unwrap();
    backend.set_submit_rendezvous(Some(Arc::new(ThreadBarrier::new(2))));
    let (tx, rx) = std::sync::mpsc::channel();
    for (session, ctx) in [(session_a, ctx_a), (session_b, ctx_b)] {
        let tx = tx.clone();
        std::thread::spawn(move || {
            let commands = vec![GraphCommand::Compute(dispatch())];
            let result: Result<crate::timeline::TimelineValue, String> = session
                .submit_graph(ctx, commands, None)
                .map_err(|err| err.to_string());
            let _ = tx.send(result);
        });
    }
    drop(tx);
    let first = rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("first submit must complete (rendezvous reached by both)")
        .expect("first submit ok");
    let second = rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("second submit must complete (rendezvous reached by both)")
        .expect("second submit ok");
    backend.set_submit_rendezvous(None);
    assert_ne!(first, second, "timeline values must be distinct");
}

#[test]
fn debug_names_are_recorded_for_buffer_sampler_and_surface() {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let buffer = backend
        .create_buffer(
            device,
            64,
            BufferKind::Scattered,
            None,
            BufferFlags::empty(),
        )
        .unwrap();
    backend.set_buffer_debug_name(buffer, "vertices");
    let sampler = backend
        .create_sampler(device, &crate::types::SamplerDesc::default())
        .unwrap();
    backend.set_sampler_debug_name(sampler, "linear");
    let tables = backend.tables_mut();
    assert_eq!(
        tables.buffers[&buffer].debug_name.as_deref(),
        Some("vertices")
    );
    assert_eq!(
        tables.samplers[&sampler].debug_name.as_deref(),
        Some("linear")
    );
    drop(tables);
    #[cfg(feature = "graphics")]
    {
        struct Window;
        impl raw_window_handle::HasWindowHandle for Window {
            fn window_handle(
                &self,
            ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError>
            {
                Err(raw_window_handle::HandleError::Unavailable)
            }
        }
        impl raw_window_handle::HasDisplayHandle for Window {
            fn display_handle(
                &self,
            ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError>
            {
                Err(raw_window_handle::HandleError::Unavailable)
            }
        }
        let window = Window;
        let surface = backend
            .create_surface(
                device,
                &window,
                &window,
                &crate::types::SurfaceDesc::default(),
            )
            .unwrap();
        backend.set_surface_debug_name(surface, "main window");
        assert_eq!(
            backend.tables_mut().surfaces[&surface]
                .debug_name
                .as_deref(),
            Some("main window")
        );
    }
}
