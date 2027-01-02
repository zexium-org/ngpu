//! Two fullscreen quads whose depths cross periodically, depth-tested offscreen.
//! Run: `cargo run --example depth_quads --features examples`

use ngpu::api::device::{AdapterRequestDesc, Instance, RuntimeDesc};
use ngpu::api::device::{Device, Queue, SlotPolicy};
use ngpu::api::encoder::{Color, LoadOp, StoreOp};
use ngpu::api::encoder::{ColorAttachment, CommandEncoderDesc, RenderPassDesc};
use ngpu::api::pipeline::{AnySignature, RenderPipeline, RenderPipelineDesc};
use ngpu::api::pipeline::{ColorTargetState, DepthStencilState, DepthWrite, PrimitiveTopology};
use ngpu::api::resource::{Buffer, BufferInitDesc, BufferUsage, MemoryPlacement, ScatteredKind};
use ngpu::api::resource::{CompareFunction, DepthFormat, StructuredBufferElement};
use ngpu::api::shader::{ShaderDesc, Unstaged};
use ngpu_example_support::{
    Output, capture_requested, create_hidden_window, exit_if_timed_out, init_tracing, leak_window,
    report_average_fps, reveal_window,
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
const PHASE_STEP: f32 = 0.04;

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

struct Gpu<'d> {
    device: Device<'d>,
    queue: Queue<'d>,
    output: Output<'d, 'static>,
    pipeline: RenderPipeline<'d, 1, AnySignature>,
    warm: Buffer<'d, ScatteredKind>,
    cool: Buffer<'d, ScatteredKind>,
}

struct App<'d> {
    gpu: Option<Gpu<'d>>,
    window: Option<Arc<Window>>,
    frame_count: u32,
    phase: f32,
    start_time: Instant,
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
            phase: 0.0,
            start_time: Instant::now(),
            device,
            queue,
            _instance: instance,
        }
    }

    fn quad_buffer(
        device: &Device<'d>,
        label: &str,
        z: f32,
        color: [f32; 3],
    ) -> ngpu::api::error::Result<Buffer<'d, ScatteredKind>> {
        device.create_buffer_init_sync(
            SlotPolicy::Wait,
            &BufferInitDesc {
                label: Some(label),
                contents: &DepthVertex::gpu_encode_slice(&fullscreen_quad(z, color)),
                kind: ScatteredKind {
                    element_stride: u32::try_from(DepthVertex::gpu_element_stride())
                        .ok()
                        .and_then(std::num::NonZeroU32::new),
                    placement: MemoryPlacement::DeviceLocal,
                },
                usage: BufferUsage::empty(),
            },
        )
    }

    fn init_gpu(&mut self, window: Option<Arc<Window>>) -> ngpu::api::error::Result<()> {
        let device = self.device.clone();
        let queue = self.queue.clone();
        let output = match window {
            Some(window) => Output::window(&device, &queue, leak_window(window))?,
            None => Output::capture(&device, &queue)?,
        }
        .with_depth(&device, DEPTH_FORMAT)?;

        let shader = device.create_shader_as::<Unstaged>(&ShaderDesc {
            label: Some("depth_test"),
            source: include_str!("../shaders/depth_test.slang"),
            gpu_types: &[],
        })?;
        let pipeline = device.create_render_pipeline(
            None,
            &RenderPipelineDesc {
                label: None,
                vertex: &shader.stage()?,
                fragment: &shader.stage()?,
                vertex_layout: DepthVertex::GPU_TYPE.vertex_buffer_layout()?,
                topology: PrimitiveTopology::TriangleList,
                targets: [ColorTargetState {
                    format: output.format(),
                    ..Default::default()
                }],
                depth_stencil: Some(DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write: DepthWrite::Enabled,
                    depth_compare: CompareFunction::Less,
                }),
                sample_count: ngpu::api::pipeline::SampleCount::X1,
            },
        )?;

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

        let t = self.phase;
        let warm_z = t.sin().mul_add(0.4, 0.5);
        let cool_z = t.mul_add(1.3, 1.0).sin().mul_add(0.4, 0.5);
        if let Some(window) = &self.window {
            let winner = if warm_z < cool_z {
                "WARM wins"
            } else {
                "COOL wins"
            };
            window.set_title(&format!(
                "Depth Quads  |  warm z={warm_z:.3}  cool z={cool_z:.3}  →  {winner}"
            ));
        }

        gpu.queue.write_buffer_sync(
            &gpu.warm,
            0,
            &DepthVertex::gpu_encode_slice(&fullscreen_quad(warm_z, WARM)),
        )?;
        gpu.queue.write_buffer_sync(
            &gpu.cool,
            0,
            &DepthVertex::gpu_encode_slice(&fullscreen_quad(cool_z, COOL)),
        )?;

        let mut encoder = gpu.device.create_command_encoder(&CommandEncoderDesc {
            label: Some("depth_quads"),
        });
        {
            let pass = encoder.begin_render_pass(&RenderPassDesc {
                label: Some("depth_quads"),
                colors: &[ColorAttachment {
                    target: gpu.output.target(),
                    index: 0,
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                }],
                depth_clear: Some(1.0),
                proof: None,
            });
            let mut pass = pass.set_pipeline(&gpu.pipeline);
            for quad in [&gpu.warm, &gpu.cool] {
                pass.set_vertex_buffer(quad, 0);
                pass.draw(
                    ngpu::api::encoder::DrawRange::count(QUAD_VERTEX_COUNT),
                    ngpu::api::encoder::DrawRange::count(1),
                );
            }
        }
        let _ = gpu.output.present(&gpu.device, &gpu.queue, encoder)?;
        self.frame_count += 1;
        self.phase += PHASE_STEP;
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
        report_average_fps(self.frame_count, self.start_time);
    }
}

impl ApplicationHandler for App<'_> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let Some(window) = create_hidden_window(event_loop, "Ngpu - Depth Quads", 900, 600) else {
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
        exit_if_timed_out(event_loop, self.start_time);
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
            println!("Ngpu Depth Quads Example");
            println!("Press Escape or close window to exit.\n");
            let event_loop = EventLoop::new().map_err(std::io::Error::other)?;
            event_loop.set_control_flow(ControlFlow::Poll);
            event_loop
                .run_app(&mut app)
                .map_err(std::io::Error::other)?;
        }
        Ok(())
    })?
}
