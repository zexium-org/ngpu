//! CPU-projected cube, painter's algorithm; vertices/indices rewritten each frame.
//! Run: `cargo run --example solid_cube --features examples`

use ngpu::api::device::{AdapterRequestDesc, Instance, RuntimeDesc};
use ngpu::api::device::{Device, Queue, SlotPolicy};
use ngpu::api::encoder::{Color, LoadOp, StoreOp};
use ngpu::api::encoder::{ColorAttachment, CommandEncoderDesc, RenderPassDesc};
use ngpu::api::pipeline::{AnySignature, RenderPipeline, RenderPipelineDesc};
use ngpu::api::pipeline::{ColorTargetState, IndexFormat, PrimitiveTopology, Vertex2D};
use ngpu::api::resource::{Buffer, BufferDesc, BufferUsage, MemoryPlacement, ScatteredKind};
use ngpu::api::shader::{ShaderDesc, Unstaged};
use ngpu::api::shaders;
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

const BACKGROUND: Color = Color {
    r: 0.02,
    g: 0.02,
    b: 0.05,
    a: 1.0,
};
const FACE_COUNT: usize = 6;
const VERTICES_PER_FACE: usize = 4;
const INDICES_PER_FACE: usize = 6;
const MAX_CUBE_VERTICES: usize = FACE_COUNT * VERTICES_PER_FACE;
const MAX_CUBE_INDICES: usize = FACE_COUNT * INDICES_PER_FACE;
const CAMERA_DISTANCE: f32 = 4.0;
const FIELD_OF_VIEW: f32 = 2.0;

const fn face_color(r: f32, g: f32, b: f32) -> Color {
    Color { r, g, b, a: 1.0 }
}

const FACE_COLORS: [Color; FACE_COUNT] = [
    face_color(1.0, 0.3, 0.3),
    face_color(0.3, 1.0, 0.3),
    face_color(0.3, 0.3, 1.0),
    face_color(1.0, 1.0, 0.3),
    face_color(1.0, 0.3, 1.0),
    face_color(0.3, 1.0, 1.0),
];

const FACES: [[[f32; 3]; VERTICES_PER_FACE]; FACE_COUNT] = [
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
    ],
    [
        [1.0, -1.0, 1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ],
    [
        [-1.0, -1.0, 1.0],
        [-1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, 1.0, 1.0],
    ],
    [
        [1.0, -1.0, -1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
    ],
    [
        [-1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    [
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
    ],
];

#[derive(Clone, Copy)]
struct Vertex3D {
    position: [f32; 3],
    color: Color,
}

type Face = [Vertex3D; VERTICES_PER_FACE];

fn cube_faces() -> Vec<Face> {
    FACES
        .into_iter()
        .zip(FACE_COLORS)
        .map(|(corners, color)| corners.map(|position| Vertex3D { position, color }))
        .collect()
}

fn rotate_y(p: [f32; 3], angle: f32) -> [f32; 3] {
    let (s, c) = (angle.sin(), angle.cos());
    [p[2].mul_add(s, p[0] * c), p[1], p[2].mul_add(c, -p[0] * s)]
}

fn rotate_x(p: [f32; 3], angle: f32) -> [f32; 3] {
    let (s, c) = (angle.sin(), angle.cos());
    [p[0], p[2].mul_add(-s, p[1] * c), p[2].mul_add(c, p[1] * s)]
}

fn project(p: [f32; 3]) -> [f32; 2] {
    let scale = FIELD_OF_VIEW / (p[2] + CAMERA_DISTANCE);
    [p[0] * scale, p[1] * scale]
}

struct ProjectedFace {
    /// Summed corner z; orders faces like their mean.
    depth: f32,
    vertices: [Vertex2D; VERTICES_PER_FACE],
}

fn project_face(face: &Face, time: f32) -> ProjectedFace {
    let corners = face.map(|vertex| {
        let rotated = rotate_x(rotate_y(vertex.position, time), time * 0.7);
        let [x, y] = project(rotated);
        (rotated[2], Vertex2D::new(x, y, vertex.color))
    });
    ProjectedFace {
        depth: corners.iter().map(|(z, _)| z).sum(),
        vertices: corners.map(|(_, vertex)| vertex),
    }
}

fn build_frame(cube: &[Face], time: f32) -> ngpu::api::error::Result<(Vec<Vertex2D>, Vec<u16>)> {
    let mut faces: Vec<ProjectedFace> = cube.iter().map(|face| project_face(face, time)).collect();
    faces.sort_by(|a, b| b.depth.total_cmp(&a.depth));

    let mut vertices = Vec::with_capacity(MAX_CUBE_VERTICES);
    let mut indices = Vec::with_capacity(MAX_CUBE_INDICES);
    for (slot, face) in faces.into_iter().enumerate() {
        let base = u16::try_from(slot * VERTICES_PER_FACE)?;
        vertices.extend(face.vertices);
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    Ok((vertices, indices))
}

struct Gpu<'d> {
    device: Device<'d>,
    queue: Queue<'d>,
    output: Output<'d, 'static>,
    pipeline: RenderPipeline<'d, 1, AnySignature>,
    vertex_buffer: Buffer<'d, ScatteredKind>,
    index_buffer: Buffer<'d, ScatteredKind>,
}

struct App<'d> {
    gpu: Option<Gpu<'d>>,
    window: Option<Arc<Window>>,
    cube: Vec<Face>,
    start_time: Instant,
    frame_count: u32,
    device: Device<'d>,
    queue: Queue<'d>,
    _instance: Instance,
}

impl<'d> App<'d> {
    fn new(instance: Instance, device: Device<'d>, queue: Queue<'d>) -> Self {
        Self {
            gpu: None,
            window: None,
            cube: cube_faces(),
            start_time: Instant::now(),
            frame_count: 0,
            device,
            queue,
            _instance: instance,
        }
    }

    fn init_gpu(&mut self, window: Option<Arc<Window>>) -> ngpu::api::error::Result<()> {
        let device = self.device.clone();
        let queue = self.queue.clone();
        let output = match window {
            Some(window) => Output::window(&device, &queue, leak_window(window))?,
            None => Output::capture(&device, &queue)?,
        };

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

        let vertex_buffer = device.create_buffer(
            SlotPolicy::Wait,
            &BufferDesc {
                label: Some("solid_cube_vertices"),
                size: ngpu::api::resource::nonzero_u64::<
                    { (MAX_CUBE_VERTICES * size_of::<Vertex2D>()) as u64 },
                >(),
                kind: ScatteredKind {
                    element_stride: Some(ngpu::api::resource::stride_of::<Vertex2D>()),
                    placement: MemoryPlacement::DeviceLocal,
                },
                usage: BufferUsage::empty(),
            },
        )?;
        let index_buffer = device.create_buffer(
            SlotPolicy::Wait,
            &BufferDesc {
                label: Some("solid_cube_indices"),
                size: ngpu::api::resource::nonzero_u64::<
                    { (MAX_CUBE_INDICES * size_of::<u16>()) as u64 },
                >(),
                kind: ScatteredKind {
                    element_stride: Some(ngpu::api::resource::stride_of::<u16>()),
                    placement: MemoryPlacement::DeviceLocal,
                },
                usage: BufferUsage::empty(),
            },
        )?;

        self.gpu = Some(Gpu {
            device,
            queue,
            output,
            pipeline,
            vertex_buffer,
            index_buffer,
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

        let time = gpu
            .output
            .capture_time()
            .unwrap_or_else(|| self.start_time.elapsed().as_secs_f32());
        let (vertices, indices) = build_frame(&self.cube, time)?;
        gpu.queue
            .write_buffer_sync(&gpu.vertex_buffer, 0, bytemuck::cast_slice(&vertices))?;
        gpu.queue
            .write_buffer_sync(&gpu.index_buffer, 0, bytemuck::cast_slice(&indices))?;

        let mut encoder = gpu.device.create_command_encoder(&CommandEncoderDesc {
            label: Some("solid_cube"),
        });
        {
            let pass = encoder.begin_render_pass(&RenderPassDesc {
                label: Some("solid_cube"),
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
            pass.set_index_buffer(&gpu.index_buffer, 0, IndexFormat::Uint16);
            pass.draw_indexed(
                ngpu::api::encoder::DrawRange::count(u32::try_from(indices.len())?),
                0,
                ngpu::api::encoder::DrawRange::count(1),
            );
        }
        let _ = gpu.output.present(&gpu.device, &gpu.queue, encoder)?;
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
        let Some(window) = create_hidden_window(event_loop, "Ngpu - Solid Cube", 800, 800) else {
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
            println!("Ngpu Solid Cube Example - Press Escape to exit");
            let event_loop = EventLoop::new().map_err(std::io::Error::other)?;
            event_loop.set_control_flow(ControlFlow::Poll);
            event_loop
                .run_app(&mut app)
                .map_err(std::io::Error::other)?;
        }
        Ok(())
    })?
}
