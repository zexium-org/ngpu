use super::types_a::*;

use super::*;
#[cfg(feature = "graphics")]
use crate::backend::GpuBackendPresentSplit;
use crate::types::{Color, ColorPassOps, LoadOp, RenderTargetSpec, StoreOp};

#[cfg(feature = "graphics")]
pub(super) const fn rgba_target(width: u32, height: u32) -> RenderTargetSpec<'static> {
    RenderTargetSpec {
        width,
        height,
        color_formats: &[TextureFormat::Rgba8Unorm],
        samples: crate::types::SampleCount::X1,
        depth: None,
    }
}

#[cfg(feature = "graphics")]
pub(super) const fn clear0(color: Color) -> [ColorPassOps; 1] {
    [ColorPassOps {
        index: 0,
        load: LoadOp::Clear(color),
        store: StoreOp::Store,
    }]
}

pub(super) fn mock_pending_acquire(backend: &MockBackend, surface: SurfaceHandle) -> u32 {
    backend
        .shared
        .tables
        .read()
        .surface_pending_acquire
        .get(&surface)
        .copied()
        .unwrap_or(0)
}

#[cfg(feature = "graphics")]
pub(super) fn mock_present(backend: &mut MockBackend, frame: FrameToken, submit_tv: u64) {
    let work = backend.take_present_gpu_work(frame, submit_tv).unwrap();
    let finish = work.run().unwrap();
    backend.finish_present(finish, submit_tv).unwrap();
}

pub(super) fn mip_texture(
    backend: &mut MockBackend,
    device: DeviceHandle,
    kind: TextureKind,
    mip_levels: u32,
) -> TextureHandle {
    backend
        .create_texture(
            device,
            crate::backend::TextureExtent {
                width: 8,
                height: 4,
                mip_levels,
            },
            TextureFormat::Rgba8Unorm,
            kind,
            TextureFlags::empty(),
        )
        .unwrap()
}

pub(super) fn barrier_setup() -> (MockBackend, DeviceHandle, ContextHandle, BufferHandle) {
    let mut backend = MockBackend::new();
    let device = backend
        .create_device(0, crate::backend::DeviceCreateParams::default())
        .unwrap();
    let ctx = backend.create_context(device).unwrap();
    let buffer = backend
        .create_buffer(
            device,
            64,
            BufferKind::Scattered,
            None,
            BufferFlags::empty(),
        )
        .unwrap();
    (backend, device, ctx, buffer)
}

pub(super) fn declared(buffer: BufferHandle, usage: Usage) -> GpuCommand {
    GpuCommand::DeclaredUses(vec![crate::backend::DeclaredUse {
        resource: BarrierResource::Buffer(buffer),
        usage,
    }])
}

pub(super) fn barrier_cmd(buffer: BufferHandle, before: Usage, after: Usage) -> GpuCommand {
    GpuCommand::ResourceBarrier(vec![crate::backend::ResourceBarrier {
        resource: BarrierResource::Buffer(buffer),
        before,
        after,
    }])
}

pub(super) fn dispatch() -> GpuCommand {
    GpuCommand::Dispatch {
        label: None,
        workgroups_x: 1,
        workgroups_y: 1,
        workgroups_z: 1,
    }
}

pub(super) const WRITE: Usage = Usage::COMPUTE_STORAGE_WRITE;
pub(super) const READ: Usage = Usage::COMPUTE_STORAGE_READ;

pub(super) fn declared_texture(texture: TextureHandle, usage: Usage) -> GpuCommand {
    GpuCommand::DeclaredUses(vec![crate::backend::DeclaredUse {
        resource: BarrierResource::Texture(texture),
        usage,
    }])
}

#[cfg(feature = "graphics")]
pub(super) fn barrier_texture_cmd(
    texture: TextureHandle,
    before: Usage,
    after: Usage,
) -> GpuCommand {
    GpuCommand::ResourceBarrier(vec![crate::backend::ResourceBarrier {
        resource: BarrierResource::Texture(texture),
        before,
        after,
    }])
}

#[cfg(feature = "graphics")]
pub(super) fn render_segment_cmd(
    target: RenderTargetHandle,
    attachment: TextureHandle,
    commands: Vec<RenderCommand>,
) -> GraphCommand {
    render_segment_depth_cmd(target, attachment, None, commands)
}

#[cfg(feature = "graphics")]
pub(super) fn render_segment_depth_cmd(
    target: RenderTargetHandle,
    attachment: TextureHandle,
    depth_attachment: Option<Usage>,
    commands: Vec<RenderCommand>,
) -> GraphCommand {
    GraphCommand::Render {
        target,
        colors: clear0(Color::RED).to_vec(),
        attachments: vec![attachment],
        depth_attachment,
        commands,
    }
}

#[cfg(feature = "graphics")]
pub(super) fn draw_cmd() -> RenderCommand {
    RenderCommand::Draw {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    }
}

/// Surface config with an explicit initial extent; the mock invents
/// no size, so a default config would start occluded at (0, 0).
#[cfg(feature = "graphics")]
pub(super) fn surface_config() -> crate::types::SurfaceDesc<'static> {
    crate::types::SurfaceDesc {
        initial_extent: Some((
            std::num::NonZeroU32::new(800).expect("non-zero"),
            std::num::NonZeroU32::new(600).expect("non-zero"),
        )),
        ..crate::types::SurfaceDesc::default()
    }
}
