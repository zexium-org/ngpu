//! Depth quads example - two fullscreen quads whose depths cross periodically.
//!
//! Depth-tested rendering into an offscreen target with a depth attachment,
//! copied to the window (or capture) output.
//!
//! Run with: cargo run --example depth_quads --features examples

use ngpu::api::{
    Buffer, BufferInitDesc, Device, Queue, RenderPassDesc, RenderPipeline, RenderPipelineDesc, ShaderDesc,
};
use ngpu::{
    BufferFlags, BufferKind, Color, CompareFunction, DepthFormat, DepthStencilState, Instance, PrimitiveTopology,
    RequestAdapterOptions, RuntimeDescriptor, TargetLoad,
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
use common::Output;
use ngpu::StructuredBufferElement;

ngpu::gpu_struct! {
    struct DepthVertex {
        position: [f32; 3],
        color: [f32; 4],
    }
}

const QUAD_VERTEX_COUNT: u32 = 6;
const WARM: [f32; 3] = [0.95, 0.35, 0.1];
const COOL: [f32; 3] = [0.1, 0.6, 0.95];
const DEPTH_FORMAT: DepthFormat = DepthFormat::Depth32Float;

/// Fullscreen quad at depth `z` as two triangles.
fn fullscreen_quad(z: f32, [r, g, b]: [f32; 3]) -> [DepthVertex; 6] {
    let vertex = |x: f32, y: f32| DepthVertex {
        position: [x, y, z],
        color: [r, g, b, 1.0],
    };
    let (tl, bl, br, tr) = (
        vertex(-1.0, 1.0),
        vertex(-1.0, -1.0),
        vertex(1.0, -1.0),
        vertex(1.0, 1.0),
    );
    [tl, bl, br, tl, br, tr]
}

struct Gpu {
    device: Device,
    queue: Queue,
    output: Output,
    pipeline: RenderPipeline,
    warm: Buffer,
    cool: Buffer,
}

struct App {
    instance: Instance,
    gpu: Option<Gpu>,
    window: Option<Arc<Window>>,
    frame_count: u64,
    start_time: Instant,
}

impl App {
    fn new() -> anyhow::Result<Self> {
        Ok(Self {
            instance: Instance::new()?,
            gpu: None,
            window: None,
            frame_count: 0,
            start_time: Instant::now(),
        })
    }

    fn quad_buffer(device: &Device, label: &str, z: f32, color: [f32; 3]) -> anyhow::Result<Buffer> {
        Ok(device.create_buffer_init(&BufferInitDesc {
            label: Some(label),
            contents: &DepthVertex::gpu_encode_slice(&fullscreen_quad(z, color)),
            kind: BufferKind::Scattered,
            element_stride: u32::try_from(DepthVertex::gpu_element_stride()).ok(),
            flags: BufferFlags::empty(),
        })?)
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
        }
        .with_depth(&device, DEPTH_FORMAT)?;

        let shader = device.create_shader(&ShaderDesc {
            label: Some("depth_test"),
            source: include_str!("../shaders/depth_test.slang"),
            gpu_types: &[],
        })?;
        let pipeline = device.create_render_pipeline(&RenderPipelineDesc {
            vertex: &shader,
            fragment: &shader,
            vertex_layout: DepthVertex::GPU_TYPE.vertex_buffer_layout()?,
            topology: PrimitiveTopology::TriangleList,
            target_format: output.format(),
            depth_stencil: Some(DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: CompareFunction::Less,
            }),
        })?;

        let warm = Self::quad_buffer(&device, "depth_quads_warm", 0.5, WARM)?;
        let cool = Self::quad_buffer(&device, "depth_quads_cool", 0.5, COOL)?;
        self.gpu = Some(Gpu {
            device,
            queue,
            output,
            pipeline,
            warm,
            cool,
        });
        Ok(())
    }

    fn render_frame(&mut self) -> anyhow::Result<()> {
        if let Some(window) = self.window.as_ref() {
            let size = window.inner_size();
            if size.width == 0 || size.height == 0 {
                return Ok(());
            }
        }
        let Some(gpu) = self.gpu.as_mut() else {
            return Ok(());
        };

        let t = self.frame_count as f32 * 0.04;
        let warm_z = t.sin().mul_add(0.4, 0.5);
        let cool_z = t.mul_add(1.3, 1.0).sin().mul_add(0.4, 0.5);
        if let Some(window) = &self.window {
            let winner = if warm_z < cool_z { "WARM wins" } else { "COOL wins" };
            window.set_title(&format!(
                "Depth Quads  |  warm z={warm_z:.3}  cool z={cool_z:.3}  →  {winner}"
            ));
        }

        gpu.queue.write_buffer(
            &gpu.warm,
            0,
            &DepthVertex::gpu_encode_slice(&fullscreen_quad(warm_z, WARM)),
        )?;
        gpu.queue.write_buffer(
            &gpu.cool,
            0,
            &DepthVertex::gpu_encode_slice(&fullscreen_quad(cool_z, COOL)),
        )?;

        let mut encoder = gpu.device.create_command_encoder(Some("depth_quads"));
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDesc {
                label: Some("depth_quads"),
                target: gpu.output.target(),
                load: TargetLoad::Clear(Color::BLACK),
                depth_clear: Some(1.0),
            });
            pass.set_pipeline(&gpu.pipeline);
            for quad in [&gpu.warm, &gpu.cool] {
                pass.set_vertex_buffer(0, quad, 0);
                pass.draw(0..QUAD_VERTEX_COUNT, 0..1);
            }
        }
        gpu.output.present(&gpu.queue, encoder)?;
        self.frame_count += 1;
        Ok(())
    }

    fn capture_done(&self) -> bool {
        self.gpu.as_ref().is_none_or(|gpu| gpu.output.finished())
    }

    fn handle_resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        if let Some(gpu) = self.gpu.as_mut() {
            if let Err(e) = gpu.output.resize(&gpu.device, new_size.width, new_size.height) {
                tracing::error!("Failed to resize output: {e}");
            }
        }
    }
}

impl Drop for App {
    fn drop(&mut self) {
        let elapsed = self.start_time.elapsed().as_secs_f64();
        let fps = if elapsed > 0.0 {
            self.frame_count as f64 / elapsed
        } else {
            0.0
        };
        println!(
            "NGPU_PERF: frames={} elapsed={elapsed:.2}s avg_fps={fps:.1}",
            self.frame_count
        );
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let window = match event_loop.create_window(common::hidden_window("Ngpu - Depth Quads", 900, 600)) {
            Ok(window) => Arc::new(window),
            Err(e) => {
                tracing::error!("Window creation failed: {e}");
                event_loop.exit();
                return;
            }
        };
        self.window = Some(window.clone());
        if let Err(e) = self.init_gpu(Some(window.as_ref())) {
            tracing::error!("GPU init failed: {e}");
            event_loop.exit();
            return;
        }
        if let Err(e) = self.render_frame() {
            tracing::error!("First frame error: {e}");
        }
        common::reveal_window(&window);
        window.request_redraw();
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        common::exit_if_timed_out(event_loop, self.start_time);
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

    println!("Ngpu Depth Quads Example");
    println!("Press Escape or close window to exit.\n");

    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    event_loop.run_app(&mut App::new()?)?;
    Ok(())
}
