use super::super::TextureHandle;
use super::super::{DeviceHandle, RenderTargetHandle};
use super::mtl;
use super::render_commands::{create_render_pass, record};
use super::types::{MAX_TEXTURE_DIMENSION_2D, MetalState, RenderTargetState};
use super::utils::format_to_mtl;
use crate::types::{ColorPassOps, RenderTargetSpec, TextureFlags, TextureKind};
use anyhow::{Context, Result};
use mtl::{
    MTLCommandBuffer as _, MTLCommandEncoder as _, MTLCommandQueue as _, MTLDevice as _,
    MTLRenderCommandEncoder as _,
};
use mtl::{MTLStorageMode, MTLTextureUsage};

/// Render texture, optional resolve destination and operations of one pass slot.
pub(super) type ColorSlot = (mtl::Texture, Option<mtl::Texture>, ColorPassOps);

/// Color attachments in pass-slot order.
pub(super) fn color_attachments(
    state: &MetalState,
    render_target: &RenderTargetState,
    color_ops: &[ColorPassOps],
) -> Result<Vec<ColorSlot>> {
    color_ops
        .iter()
        .map(|ops| {
            let handle = usize::try_from(ops.index)
                .ok()
                .and_then(|index| render_target.colors.get(index))
                .context("Color attachment index out of range")?;
            let texture = state
                .resources
                .textures
                .get(handle)
                .context("Render target color texture missing")?;
            let single = texture.texture.clone();
            Ok(
                match usize::try_from(ops.index)
                    .ok()
                    .and_then(|index| render_target.msaa.get(index))
                {
                    Some(msaa) => (msaa.clone(), Some(single), *ops),
                    None => (single, None, *ops),
                },
            )
        })
        .collect()
}

/// MSAA color textures (empty when single-sampled) and the depth texture.
fn create_msaa_and_depth(
    logical_device: &super::types::LogicalDevice,
    spec: &RenderTargetSpec<'_>,
) -> Result<(Vec<mtl::Texture>, Option<mtl::Texture>)> {
    let (width, height) = (spec.width, spec.height);
    let samples = u64::from(spec.samples.get());
    let multisampled = |desc: &mtl::MTLTextureDescriptor| {
        if samples > 1 {
            desc.setTextureType(mtl::MTLTextureType::Type2DMultisample);
            unsafe {
                desc.setSampleCount(mtl::ns_uint(samples));
            }
        }
    };
    let msaa_formats: &[crate::types::TextureFormat] =
        if samples > 1 { spec.color_formats } else { &[] };
    let msaa = msaa_formats
        .iter()
        .map(|&format| {
            let desc = mtl::MTLTextureDescriptor::new();
            unsafe {
                desc.setWidth(mtl::ns_uint(width));
                desc.setHeight(mtl::ns_uint(height));
            }
            desc.setPixelFormat(format_to_mtl(format));
            desc.setUsage(MTLTextureUsage::RenderTarget);
            desc.setStorageMode(MTLStorageMode::Private);
            multisampled(&desc);
            logical_device
                .device
                .newTextureWithDescriptor(&desc)
                .map(mtl::Texture::from)
                .ok_or_else(|| anyhow::anyhow!("newTextureWithDescriptor returned nil"))
        })
        .collect::<anyhow::Result<Vec<mtl::Texture>>>()?;

    let depth_texture = spec
        .depth
        .map(|df| {
            let depth_desc = mtl::MTLTextureDescriptor::new();
            unsafe {
                depth_desc.setWidth(mtl::ns_uint(width));
                depth_desc.setHeight(mtl::ns_uint(height));
            }
            depth_desc.setPixelFormat(super::utils::depth_format_to_mtl(df));
            depth_desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
            depth_desc.setStorageMode(MTLStorageMode::Private);
            multisampled(&depth_desc);
            logical_device
                .device
                .newTextureWithDescriptor(&depth_desc)
                .map(mtl::Texture::from)
                .ok_or_else(|| anyhow::anyhow!("newTextureWithDescriptor returned nil"))
        })
        .transpose()?;
    Ok((msaa, depth_texture))
}

/// Create a render target with 1 to `MAX_COLOR_TARGETS` color attachments and an optional depth buffer.
pub(super) fn create_with_depth(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    spec: &RenderTargetSpec<'_>,
) -> Result<RenderTargetHandle> {
    let (width, height) = (spec.width, spec.height);
    anyhow::ensure!(
        width > 0
            && height > 0
            && width <= MAX_TEXTURE_DIMENSION_2D
            && height <= MAX_TEXTURE_DIMENSION_2D,
        "render target extent {width}x{height} is outside 1..={MAX_TEXTURE_DIMENSION_2D}"
    );
    anyhow::ensure!(
        (1..=crate::types::MAX_COLOR_TARGETS).contains(&spec.color_formats.len()),
        "color attachment count {} is outside 1..={}",
        spec.color_formats.len(),
        crate::types::MAX_COLOR_TARGETS
    );
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    anyhow::ensure!(
        logical_device
            .device
            .supportsTextureSampleCount(mtl::ns_uint(spec.samples.get())),
        "sample count {} is not supported by this Metal device",
        spec.samples.get()
    );

    let mut colors: Vec<TextureHandle> = Vec::with_capacity(spec.color_formats.len());
    for &format in spec.color_formats {
        let created = super::texture::create(
            state,
            device_handle,
            crate::backend::TextureExtent::single_level(width, height),
            format,
            TextureKind::Interpolated,
            TextureFlags::RENDER_TARGET | TextureFlags::COPY_SRC,
        );
        match created {
            Ok(handle) => colors.push(handle),
            Err(error) => {
                for handle in colors {
                    super::texture::destroy(state, handle);
                }
                return Err(error.context("Failed to create render target color attachment"));
            }
        }
    }
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;

    // MSAA/depth failure must not leak the color attachments (textures and
    // their bindless slots) created above.
    let (msaa, depth_texture) = match create_msaa_and_depth(logical_device, spec) {
        Ok(pair) => pair,
        Err(error) => {
            for handle in colors {
                super::texture::destroy(state, handle);
            }
            return Err(error);
        }
    };

    let handle = state.resources.next_render_target_handle;
    state.resources.next_render_target_handle += 1;

    state.resources.render_targets.insert(
        handle,
        RenderTargetState {
            device_handle,
            width,
            height,
            colors,
            msaa,
            depth_texture,
        },
    );

    tracing::debug!(
        "Created render target {} ({}x{}, {:?})",
        handle,
        width,
        height,
        spec.color_formats
    );
    Ok(handle)
}

pub(super) fn destroy(state: &mut MetalState, target: RenderTargetHandle) {
    if let Some(render_target) = state.resources.render_targets.remove(&target) {
        for color in render_target.colors {
            super::texture::destroy(state, color);
        }
    }
}

pub(super) fn render_to(
    state: &MetalState,
    device_handle: DeviceHandle,
    target: RenderTargetHandle,
    color_ops: &[ColorPassOps],
    commands: &[super::super::RenderCommand],
) -> Result<()> {
    let logical_device = state
        .devices
        .logical
        .get(&device_handle)
        .context("Invalid device handle")?;
    logical_device.ensure_alive()?;

    let (staging_data, lowered_commands, has_bindings) =
        super::frame_table::prepare_render_commands(
            state.validation,
            &state.resources.buffers,
            &state.resources.pipelines,
            commands,
        )?;

    let completed = super::context::device_retired(state, device_handle);
    let snapshot = if has_bindings {
        Some(super::frame_table::run_prologue_for_device(
            logical_device,
            &staging_data,
            completed,
        )?)
    } else {
        None
    };
    let frame_table_slot = snapshot.as_ref().map(|s| s.table_slot);

    let render_target = state
        .resources
        .render_targets
        .get(&target)
        .context("Invalid render target")?;

    let clear_depth = commands.iter().find_map(|cmd| match cmd {
        super::super::RenderCommand::ClearDepth(depth) => Some(*depth),
        _ => None,
    });

    let color_textures = color_attachments(state, render_target, color_ops)?;
    let attachments: Vec<_> = color_textures
        .iter()
        .map(|(texture, resolve, ops)| (&**texture, resolve.as_ref().map(|r| &**r), *ops))
        .collect();
    let render_pass = create_render_pass(
        &attachments,
        render_target.depth_texture.as_deref(),
        clear_depth,
    )?;

    let command_buffer = logical_device
        .command_queue
        .commandBuffer()
        .map(mtl::CommandBuffer::from)
        .ok_or_else(|| anyhow::anyhow!("commandBuffer returned nil"))?;
    super::frame_table::stage_bindless_uploads(logical_device, &command_buffer)?;
    let encoder = command_buffer
        .renderCommandEncoderWithDescriptor(&render_pass)
        .ok_or_else(|| anyhow::anyhow!("renderCommandEncoderWithDescriptor returned nil"))?;

    let is_mesh = super::render_commands::commands_use_mesh(commands);
    super::render_commands::declare_pass_resources(
        &encoder,
        logical_device,
        super::render_commands::PassResourceDeclaration {
            buffers: &state.resources.buffers,
            textures: &state.resources.textures,
            accels: &state.resources.accels,
            device_handle: render_target.device_handle,
            is_mesh,
            snapshot: snapshot.as_ref(),
        },
    )?;

    encoder.setViewport(mtl::MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: f64::from(render_target.width),
        height: f64::from(render_target.height),
        znear: 0.0,
        zfar: 1.0,
    });
    encoder.setScissorRect(mtl::MTLScissorRect {
        x: 0,
        y: 0,
        width: render_target.width as usize,
        height: render_target.height as usize,
    });

    record(
        &encoder,
        &lowered_commands,
        &state.resources.pipelines,
        &state.resources.buffers,
        frame_table_slot,
    )?;

    if is_mesh {
        super::objc_catch::catch_objc("end_encoding(mesh)", || encoder.endEncoding())?;
    } else {
        encoder.endEncoding();
    }
    // Ordered after queued submissions, status-checked; never a direct
    // commit that overtakes the submission worker.
    let committed =
        super::pending_submit::commit_synchronous(logical_device, &command_buffer, "render-to");

    // Synchronous path: the snapshot blit has completed (or errored), so
    // its source can return to the free pool immediately either way.
    if let Some(snapshot) = snapshot {
        super::frame_table::release_snapshots_for_device(logical_device, vec![snapshot]);
    }

    committed
}
