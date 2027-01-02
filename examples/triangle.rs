//! Offscreen render pass copied to the window (or capture) output.
//! Run: `cargo run --example triangle --features examples`

use ngpu::api::device::{AdapterRequestDesc, Instance, RuntimeDesc};
use ngpu::api::device::{Device, Queue, SlotPolicy};
use ngpu::api::encoder::{Color, LoadOp, StoreOp};
use ngpu::api::encoder::{ColorAttachment, CommandEncoderDesc, RenderPassDesc};
use ngpu::api::pipeline::{AnySignature, RenderPipeline, RenderPipelineDesc};
use ngpu::api::pipeline::{ColorTargetState, PrimitiveTopology, Vertex2D};
use ngpu::api::resource::{Buffer, BufferInitDesc, BufferUsage, MemoryPlacement, ScatteredKind};
use ngpu::api::shader::{ShaderDesc, Unstaged};
use ngpu::api::shaders;
use ngpu_example_support::{
    FpsWindow, Output, capture_requested, create_hidden_window, exit_if_timed_out, init_tracing,
    leak_window, reveal_window, run_limit_secs,
};
use std::sync::Arc;
use std::time::Instant;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{Key, NamedKey},
    window::{Window, WindowId},
};

const BACKGROUND: Color = Color {
    r: 0.1,
    g: 0.1,
    b: 0.2,
    a: 1.0,
};

struct Gpu<'d> {
    device: Device<'d>,
    queue: Queue<'d>,
    output: Output<'d, 'static>,
    vertex_buffer: Buffer<'d, ScatteredKind>,
    pipeline: RenderPipeline<'d, 1, AnySignature>,
}

struct App<'d> {
    gpu: Option<Gpu<'d>>,
    window: Option<Arc<Window>>,
    frame_count: u64,
    /// Set after GPU init; FPS excludes startup and shader compile.
    perf_start: Option<Instant>,
    fps_window: FpsWindow,
    device: Device<'d>,
    queue: Queue<'d>,
    _instance: Instance,
}

impl<'d> App<'d> {
    fn new(instance: Instance, device: Device<'d>, queue: Queue<'d>) -> Self {
        Self {
            gpu: None,
            window: None,
            frame_count: 0,
            perf_start: None,
            fps_window: FpsWindow::new(5.0),
            device,
            queue,
            _instance: instance,
        }
    }

    const fn fps_window_secs() -> f64 {
        5.0
    }

    /// `NGPU_EXAMPLE_TIMEOUT` / `EXAMPLE_TIMEOUT` override.
    fn soak_secs() -> f64 {
        run_limit_secs().unwrap_or(60.0)
    }

    fn init_gpu(&mut self, window: Option<Arc<Window>>) -> ngpu::api::error::Result<()> {
        let device = self.device.clone();
        let queue = self.queue.clone();
        let output = match window {
            Some(window) => Output::window(&device, &queue, leak_window(window))?,
            None => Output::capture(&device, &queue)?,
        };

        let vertices = [
            Vertex2D::new(0.0, -0.5, Color::RED),
            Vertex2D::new(-0.5, 0.5, Color::GREEN),
            Vertex2D::new(0.5, 0.5, Color::BLUE),
        ];
        let vertex_buffer = device.create_buffer_init_sync(
            SlotPolicy::Wait,
            &BufferInitDesc {
                label: Some("triangle_vertices"),
                contents: bytemuck::cast_slice(&vertices),
                kind: ScatteredKind {
                    element_stride: Some(ngpu::api::resource::stride_of::<Vertex2D>()),
                    placement: MemoryPlacement::DeviceLocal,
                },
                usage: BufferUsage::empty(),
            },
        )?;

        let shader = device.create_shader_as::<Unstaged>(&ShaderDesc {
            label: Some("vertex_color_2d"),
            source: shaders::VERTEX_COLOR_2D,
            gpu_types: &[],
        })?;
        let pipeline = device.create_render_pipeline(
            None,
            &RenderPipelineDesc {
                label: None,
                vertex: &shader.stage()?,
                fragment: &shader.stage()?,
                vertex_layout: Vertex2D::layout(),
                topology: PrimitiveTopology::TriangleList,
                targets: [ColorTargetState {
                    format: output.format(),
                    ..Default::default()
                }],
                depth_stencil: None,
                sample_count: ngpu::api::pipeline::SampleCount::X1,
            },
        )?;

        self.gpu = Some(Gpu {
            device,
            queue,
            output,
            vertex_buffer,
            pipeline,
        });
        self.perf_start = Some(Instant::now());
        Ok(())
    }

    fn render_frame(&mut self) -> ngpu::api::error::Result<()> {
        if let Some(window) = self.window.as_ref() {
            let size = window.inner_size();
            if size.width == 0 || size.height == 0 {
                return Ok(());
            }
        }

        let Some(gpu) = self.gpu.as_mut() else {
            return Ok(());
        };
        let mut encoder = gpu.device.create_command_encoder(&CommandEncoderDesc {
            label: Some("triangle"),
        });
        {
            let pass = encoder.begin_render_pass(&RenderPassDesc {
                label: Some("triangle"),
                colors: &[ColorAttachment {
                    target: gpu.output.target(),
                    index: 0,
                    load: LoadOp::Clear(BACKGROUND),
                    store: StoreOp::Store,
                }],
                depth_clear: None,
                proof: None,
            });
            let mut pass = pass.set_pipeline(&gpu.pipeline);
            pass.set_vertex_buffer(&gpu.vertex_buffer, 0);
            pass.draw(
                ngpu::api::encoder::DrawRange::count(3),
                ngpu::api::encoder::DrawRange::count(1),
            );
        }
        let _ = gpu.output.present(&gpu.device, &gpu.queue, encoder)?;

        self.frame_count += 1;
        if self.perf_start.is_some() {
            self.fps_window.record(Instant::now());
        }
        Ok(())
    }

    fn capture_done(&self) -> bool {
        self.gpu.as_ref().is_none_or(|gpu| gpu.output.finished())
    }

    fn handle_resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        if let Some(gpu) = self.gpu.as_mut()
            && let Err(e) = gpu
                .output
                .resize(&gpu.device, new_size.width, new_size.height)
        {
            tracing::error!("Failed to resize output: {e}");
        }
    }
}

impl Drop for App<'_> {
    fn drop(&mut self) {
        let Some(perf_start) = self.perf_start else {
            return;
        };
        let stats = self.fps_window.stats(Instant::now()).unwrap_or_default();
        let elapsed = perf_start.elapsed().as_secs_f64();
        println!(
            "NGPU_PERF: frames={} elapsed={elapsed:.2}s last_{:.0}s_fps={:.1} (window_frames={} window_secs={:.2} present=Auto soak={:.0}s)",
            self.frame_count,
            Self::fps_window_secs(),
            stats.fps,
            stats.frames,
            stats.span_secs,
            Self::soak_secs()
        );
    }
}

impl ApplicationHandler for App<'_> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let Some(window) = create_hidden_window(event_loop, "Ngpu - Animated Triangle", 800, 600)
        else {
            return;
        };
        self.window = Some(window.clone());
        if let Err(e) = self.init_gpu(Some(window.clone())) {
            tracing::error!("GPU init failed: {e}");
            event_loop.exit();
            return;
        }
        if let Err(e) = self.render_frame() {
            tracing::error!("First frame error: {e}");
        }
        reveal_window(&window);
        window.request_redraw();
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        exit_if_timed_out(event_loop, self.perf_start.unwrap_or_else(Instant::now));
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } if event.state.is_pressed() => {
                if matches!(event.logical_key, Key::Named(NamedKey::Escape)) {
                    event_loop.exit();
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.render_frame() {
                    tracing::error!("Render error: {e}");
                }
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            WindowEvent::Resized(new_size) => {
                self.handle_resize(new_size);
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() -> ngpu::api::error::Result<()> {
    init_tracing();

    let instance = Instance::new()?;
    let runtime = instance
        .request_adapter(&AdapterRequestDesc::default())?
        .request_runtime(&RuntimeDesc::default())?;
    Device::with(runtime, |device, queue| {
        let mut app = App::new(instance, device, queue);
        if capture_requested() {
            app.init_gpu(None)?;
            while !app.capture_done() {
                app.render_frame()?;
            }
        } else {
            println!("Ngpu Triangle Example");
            println!(
                "PresentMode::Auto (vsync). Auto-exits after {:.0}s soak.",
                App::soak_secs()
            );
            println!(
                "Reports FPS over the last {:.0}s window at exit.",
                App::fps_window_secs()
            );
            println!("Press Escape or close window to exit early.\n");
            let event_loop = EventLoop::new().map_err(std::io::Error::other)?;
            event_loop.set_control_flow(ControlFlow::Poll);
            event_loop
                .run_app(&mut app)
                .map_err(std::io::Error::other)?;
        }
        Ok(())
    })?
}
