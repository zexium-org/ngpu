//! Triangle example - render a colored triangle in an interactive window.
//!
//! Demonstrates an offscreen render pass copied to the window (or capture) output.
//!
//! Run with: cargo run --example triangle --features examples

use ngpu::api::{
    Buffer, BufferInitDesc, Device, Queue, RenderPassDesc, RenderPipeline, RenderPipelineDesc, ShaderDesc,
};
use ngpu::{
    BufferFlags, BufferKind, Color, Instance, PrimitiveTopology, RequestAdapterOptions, RuntimeDescriptor, TargetLoad,
    Vertex2D, shader::builtins,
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
mod common;
use common::{FpsWindow, Output};

const BACKGROUND: Color = Color {
    r: 0.1,
    g: 0.1,
    b: 0.2,
    a: 1.0,
};

struct Gpu {
    device: Device,
    queue: Queue,
    output: Output,
    vertex_buffer: Buffer,
    pipeline: RenderPipeline,
}

struct App {
    instance: Instance,
    gpu: Option<Gpu>,
    window: Option<Arc<Window>>,
    frame_count: u64,
    /// Set after GPU init; FPS excludes startup / shader compile.
    perf_start: Option<Instant>,
    fps_window: FpsWindow,
}

impl App {
    fn new() -> anyhow::Result<Self> {
        Ok(Self {
            instance: Instance::new()?,
            gpu: None,
            window: None,
            frame_count: 0,
            perf_start: None,
            fps_window: FpsWindow::new(5.0),
        })
    }

    /// Trailing FPS window in seconds.
    const fn fps_window_secs() -> f64 {
        5.0
    }

    /// Soak duration before auto-exit (`NGPU_EXAMPLE_TIMEOUT` / `EXAMPLE_TIMEOUT` override).
    fn soak_secs() -> f64 {
        common::run_limit_secs().unwrap_or(60.0)
    }

    fn init_gpu(&mut self, window: Option<&Window>) -> anyhow::Result<()> {
        let runtime = self
            .instance
            .request_adapter(&RequestAdapterOptions::default())?
            .request_runtime(&RuntimeDescriptor::default())?;
        let (device, queue) = Device::new(runtime)?;
        let output = match window {
            Some(window) => Output::window(&device, &queue, window)?,
            None => Output::capture(&device, &queue)?,
        };

        let vertices = [
            Vertex2D::new(0.0, -0.5, Color::RED),
            Vertex2D::new(-0.5, 0.5, Color::GREEN),
            Vertex2D::new(0.5, 0.5, Color::BLUE),
        ];
        let vertex_buffer = device.create_buffer_init(&BufferInitDesc {
            label: Some("triangle_vertices"),
            contents: bytemuck::cast_slice(&vertices),
            kind: BufferKind::Scattered,
            element_stride: u32::try_from(size_of::<Vertex2D>()).ok(),
            flags: BufferFlags::empty(),
        })?;

        let shader = device.create_shader(&ShaderDesc {
            label: Some("vertex_color_2d"),
            source: builtins::VERTEX_COLOR_2D,
            gpu_types: &[],
        })?;
        let pipeline = device.create_render_pipeline(&RenderPipelineDesc {
            vertex: &shader,
            fragment: &shader,
            vertex_layout: Vertex2D::layout(),
            topology: PrimitiveTopology::TriangleList,
            target_format: output.format(),
            depth_stencil: None,
        })?;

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

    fn render_frame(&mut self) -> anyhow::Result<()> {
        if let Some(window) = self.window.as_ref() {
            let size = window.inner_size();
            if size.width == 0 || size.height == 0 {
                return Ok(());
            }
        }

        let gpu = self.gpu.as_mut().expect("gpu initialised");
        let mut encoder = gpu.device.create_command_encoder(Some("triangle"));
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDesc {
                label: Some("triangle"),
                target: gpu.output.target(),
                load: TargetLoad::Clear(BACKGROUND),
                depth_clear: None,
            });
            pass.set_pipeline(&gpu.pipeline);
            pass.set_vertex_buffer(0, &gpu.vertex_buffer, 0);
            pass.draw(0..3, 0..1);
        }
        gpu.output.present(&gpu.queue, encoder)?;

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
            && let Err(e) = gpu.output.resize(&gpu.device, new_size.width, new_size.height)
        {
            tracing::error!("Failed to resize output: {e}");
        }
    }
}

impl Drop for App {
    fn drop(&mut self) {
        let Some(perf_start) = self.perf_start else {
            return;
        };
        let now = Instant::now();
        let elapsed = perf_start.elapsed().as_secs_f64();
        let (window_frames, window_secs, fps) = self.fps_window.stats(now).unwrap_or((0, 0.0, 0.0));
        println!(
            "NGPU_PERF: frames={} elapsed={elapsed:.2}s last_{:.0}s_fps={fps:.1} (window_frames={window_frames} window_secs={window_secs:.2} present=Auto soak={:.0}s)",
            self.frame_count,
            Self::fps_window_secs(),
            Self::soak_secs()
        );
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let window = Arc::new(
                event_loop
                    .create_window(common::hidden_window("Ngpu - Animated Triangle", 800, 600))
                    .unwrap(),
            );
            self.window = Some(window.clone());
            self.init_gpu(Some(window.as_ref())).unwrap();
            if let Err(e) = self.render_frame() {
                tracing::error!("First frame error: {e}");
            }
            common::reveal_window(&window);
            window.request_redraw();
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        common::exit_if_timed_out(event_loop, self.perf_start.unwrap_or_else(Instant::now));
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
                    tracing::error!("Render error: {}", e);
                }
                self.window.as_ref().unwrap().request_redraw();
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

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    if common::capture_requested() {
        let mut app = App::new()?;
        app.init_gpu(None)?;
        while !app.capture_done() {
            app.render_frame()?;
        }
        return Ok(());
    }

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

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    event_loop.run_app(&mut App::new()?)?;
    Ok(())
}
