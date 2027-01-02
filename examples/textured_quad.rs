//! Stage-local resources and a sampled texture: the fragment stage declares `tex`/`smp`,
//! bound in declaration order via `set_bindings`.
//! Run: `cargo run --example textured_quad --features examples`

use ngpu::api::device::{AdapterRequestDesc, Instance, RuntimeDesc, SlotPolicy};
use ngpu::api::device::{Device, Queue};
use ngpu::api::encoder::{Color, CommandEncoderDesc, LoadOp, StoreOp};
use ngpu::api::encoder::{ColorAttachment, RenderPassDesc};
use ngpu::api::error::{NgpuError, Result};
use ngpu::api::pipeline::{AnySignature, ColorTargetState, PrimitiveTopology, Vertex2DUv};
use ngpu::api::pipeline::{RenderPipeline, RenderPipelineDesc};
use ngpu::api::resource::{
    AddressMode, Anisotropy, AnyAccess, AnyCategory, BufferUsage, Extent2D, FilterMode,
    InterpolatedKind, LodRange, MemoryPlacement, MipLevels, ResourceAccess, SampledFormat,
    SamplerDesc, ScatteredKind, TextureFlags,
};
use ngpu::api::resource::{
    BindlessId, Buffer, BufferInitDesc, Sampler, Texture, TextureDataLayout, TextureDesc,
};
use ngpu::api::shader::ShaderDesc;
use ngpu::api::shader::Unstaged;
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

const TEXTURED_SHADER: &str = r"
import ngpu_std;

[ngpu_vertex]
FullscreenVarying vs_main(FullscreenVertex input) {
    return vs_fullscreen(input);
}

[ngpu_fragment]
float4 fs_main(Interpolated<float4> tex, Filter smp, FullscreenVarying input) : SV_Target {
    return tex.Sample(smp, input.uv);
}
";

fn generate_checkerboard(width: u32, height: u32, checker_size: u32) -> Vec<u8> {
    let mut data = Vec::with_capacity((width * height * 4) as usize);

    for y in 0..height {
        for x in 0..width {
            let checker_x = (x / checker_size) % 2;
            let checker_y = (y / checker_size) % 2;
            let is_white = (checker_x + checker_y).is_multiple_of(2);

            if is_white {
                data.extend_from_slice(&[255, 255, 255, 255]);
            } else {
                data.extend_from_slice(&[50, 100, 200, 255]);
            }
        }
    }

    data
}

const QUAD_VERTICES: [Vertex2DUv; 6] = [
    Vertex2DUv {
        position: [-1.0, -1.0],
        uv: [0.0, 1.0],
    },
    Vertex2DUv {
        position: [1.0, -1.0],
        uv: [1.0, 1.0],
    },
    Vertex2DUv {
        position: [1.0, 1.0],
        uv: [1.0, 0.0],
    },
    Vertex2DUv {
        position: [-1.0, -1.0],
        uv: [0.0, 1.0],
    },
    Vertex2DUv {
        position: [1.0, 1.0],
        uv: [1.0, 0.0],
    },
    Vertex2DUv {
        position: [-1.0, 1.0],
        uv: [0.0, 0.0],
    },
];

struct Gpu<'d> {
    device: Device<'d>,
    queue: Queue<'d>,
    output: Output<'d, 'static>,
    pipeline: RenderPipeline<'d, 1, AnySignature>,
    vertex_buffer: Buffer<'d, ScatteredKind>,
    texture_id: BindlessId<'d, AnyCategory, AnyAccess>,
    sampler_id: BindlessId<'d, AnyCategory, AnyAccess>,
    _texture: Texture<'d, InterpolatedKind>,
    _sampler: Sampler<'d>,
}

struct App<'d> {
    gpu: Option<Gpu<'d>>,
    window: Option<Arc<Window>>,
    start_time: Instant,
    frame_count: u32,
    device: Device<'d>,
    queue: Queue<'d>,
    _instance: Instance,
}

fn create_checkerboard_texture_and_sampler<'d>(
    device: &Device<'d>,
    queue: &Queue<'d>,
) -> Result<(Texture<'d, InterpolatedKind>, Sampler<'d>)> {
    let (tex_width, tex_height) = (256u32, 256u32);
    let texture = device.create_texture(
        SlotPolicy::Wait,
        &TextureDesc {
            label: Some("checkerboard"),
            extent: Extent2D::new(
                std::num::NonZeroU32::new(tex_width).unwrap_or(std::num::NonZeroU32::MIN),
                std::num::NonZeroU32::new(tex_height).unwrap_or(std::num::NonZeroU32::MIN),
            ),
            kind: InterpolatedKind {
                format: SampledFormat::Rgba8Unorm,
            },
            flags: TextureFlags::COPY_DST,
            mip_levels: MipLevels::ONE,
        },
    )?;
    queue.write_texture_sync(
        &texture.clone().erase_kind(),
        &generate_checkerboard(tex_width, tex_height, 32),
        &TextureDataLayout {
            mip_level: 0,
            x: 0,
            y: 0,
            width: tex_width,
            height: tex_height,
        },
    )?;

    let sampler = device.create_sampler(
        SlotPolicy::Wait,
        &SamplerDesc {
            label: Some("textured_quad sampler"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Nearest,
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::Repeat,
            anisotropy: Anisotropy::DISABLED,
            compare: None,
            lod: LodRange::DEFAULT,
        },
    )?;
    Ok((texture, sampler))
}

impl<'d> App<'d> {
    fn new(instance: Instance, device: Device<'d>, queue: Queue<'d>) -> Self {
        Self {
            gpu: None,
            window: None,
            start_time: Instant::now(),
            frame_count: 0,
            device,
            queue,
            _instance: instance,
        }
    }

    fn init_gpu(&mut self, window: Option<Arc<Window>>) -> Result<()> {
        let device = self.device.clone();
        let queue = self.queue.clone();
        let output = match window {
            Some(window) => Output::window(&device, &queue, leak_window(window))?,
            None => Output::capture(&device, &queue)?,
        };

        let shader = device.create_shader_as::<Unstaged>(&ShaderDesc {
            label: Some("textured_quad"),
            source: TEXTURED_SHADER,
            gpu_types: &[],
        })?;

        let (texture, sampler) = create_checkerboard_texture_and_sampler(&device, &queue)?;

        let pipeline = device.create_render_pipeline(
            None,
            &RenderPipelineDesc {
                label: None,
                vertex: &shader.stage()?,
                fragment: &shader.stage()?,
                vertex_layout: Vertex2DUv::layout(),
                topology: PrimitiveTopology::TriangleList,
                targets: [ColorTargetState {
                    format: output.format(),
                    ..Default::default()
                }],
                depth_stencil: None,
                sample_count: ngpu::api::pipeline::SampleCount::X1,
            },
        )?;

        let vertex_buffer = device.create_buffer_init_sync(
            SlotPolicy::Wait,
            &BufferInitDesc {
                label: Some("quad_vertices"),
                contents: bytemuck::cast_slice(&QUAD_VERTICES),
                kind: ScatteredKind {
                    element_stride: Some(ngpu::api::resource::stride_of::<Vertex2DUv>()),
                    placement: MemoryPlacement::DeviceLocal,
                },
                usage: BufferUsage::empty(),
            },
        )?;

        let texture_id = texture
            .bindless_id(ResourceAccess::Read, 0)
            .ok_or_else(|| NgpuError::Validation("texture has no read binding".to_owned()))?;
        let sampler_id = sampler
            .bindless_id()
            .ok_or_else(|| NgpuError::Validation("sampler has no binding".to_owned()))?
            .erase_kind();

        self.gpu = Some(Gpu {
            device,
            queue,
            output,
            pipeline,
            vertex_buffer,
            texture_id,
            sampler_id,
            _texture: texture,
            _sampler: sampler,
        });
        Ok(())
    }

    fn render_frame(&mut self) -> Result<()> {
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
            label: Some("textured_quad"),
        });
        {
            let pass = encoder.begin_render_pass(&RenderPassDesc {
                label: Some("textured_quad"),
                colors: &[ColorAttachment {
                    target: gpu.output.target(),
                    index: 0,
                    load: LoadOp::Clear(Color {
                        r: 0.1,
                        g: 0.1,
                        b: 0.15,
                        a: 1.0,
                    }),
                    store: StoreOp::Store,
                }],
                depth_clear: None,
                proof: None,
            });
            let mut pass = pass.set_pipeline(&gpu.pipeline);
            pass.set_bindings(
                &[gpu.texture_id, gpu.sampler_id],
                ngpu::api::encoder::PushWords::EMPTY,
            );
            pass.set_vertex_buffer(&gpu.vertex_buffer, 0);
            pass.draw(
                ngpu::api::encoder::DrawRange::count(6),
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
        let Some(window) = create_hidden_window(event_loop, "Ngpu - Textured Quad", 800, 800)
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
        exit_if_timed_out(event_loop, self.start_time);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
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

fn main() -> Result<()> {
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
            println!("Ngpu Textured Quad Example");
            println!("Press Escape to exit");
            let event_loop = EventLoop::new().map_err(std::io::Error::other)?;
            event_loop.set_control_flow(ControlFlow::Poll);
            event_loop
                .run_app(&mut app)
                .map_err(std::io::Error::other)?;
        }
        Ok(())
    })?
}
