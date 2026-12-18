//! Render target management logic.

use super::super::TextureHandle;
use super::super::{DeviceHandle, RenderTargetHandle};
use super::render_commands::{create_render_pass, record};
use super::types::{MetalState, RenderTargetState};
use super::utils::format_to_mtl;
use crate::types::{ColorPassOps, RenderTargetSpec, TextureFlags, TextureKind};
use ::metal as mtl;
use anyhow::{Context, Result};
use mtl::{MTLStorageMode, MTLTextureUsage, TextureDescriptor};

/// Render texture, optional resolve destination and operations of one pass slot.
pub(super) type ColorSlot = (mtl::Texture, Option<mtl::Texture>, ColorPassOps);

/// Metal textures of the requested color attachments, in pass-slot order.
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

/// Create a render target with 1 to `MAX_COLOR_TARGETS` color attachments and an optional depth buffer.
pub(super) fn create_with_depth(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    spec: &RenderTargetSpec<'_>,
) -> Result<RenderTargetHandle> {
    let (width, height, depth_format) = (spec.width, spec.height, spec.depth);
    anyhow::ensure!(
        state.devices.contains_key(&device_handle),
        "Invalid device handle"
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
        .get(&device_handle)
        .context("Invalid device handle")?;

    let samples = u64::from(spec.samples.get());
    let multisampled = |desc: &TextureDescriptor| {
        if samples > 1 {
            desc.set_texture_type(mtl::MTLTextureType::D2Multisample);
            desc.set_sample_count(samples);
        }
    };
    let msaa_formats: &[crate::types::TextureFormat] =
        if samples > 1 { spec.color_formats } else { &[] };
    let msaa = msaa_formats
        .iter()
        .map(|&format| {
            let desc = TextureDescriptor::new();
            desc.set_width(u64::from(width));
            desc.set_height(u64::from(height));
            desc.set_pixel_format(format_to_mtl(format));
            desc.set_usage(MTLTextureUsage::RenderTarget);
            desc.set_storage_mode(MTLStorageMode::Private);
            multisampled(&desc);
            logical_device.device.new_texture(&desc)
        })
        .collect();

    let depth_texture = depth_format.map(|df| {
        let depth_desc = TextureDescriptor::new();
        depth_desc.set_width(u64::from(width));
        depth_desc.set_height(u64::from(height));
        depth_desc.set_pixel_format(super::utils::depth_format_to_mtl(df));
        depth_desc.set_usage(MTLTextureUsage::RenderTarget);
        depth_desc.set_storage_mode(MTLStorageMode::Private);
        multisampled(&depth_desc);
        logical_device.device.new_texture(&depth_desc)
    });

    let handle = state.next_render_target_handle;
    state.next_render_target_handle += 1;

    state.render_targets.insert(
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

/// Destroy a Metal offscreen render target (ARC drop frees GPU objects).
pub(super) fn destroy(state: &mut MetalState, target: RenderTargetHandle) {
    if let Some(render_target) = state.render_targets.remove(&target) {
        for color in render_target.colors {
            super::texture::destroy(state, color);
        }
    }
}

/// Render into an offscreen render target.
pub(super) fn render_to(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    target: RenderTargetHandle,
    color_ops: &[ColorPassOps],
    commands: &[super::super::RenderCommand],
) -> Result<()> {
    let logical_device = state
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?;

    let (staging_data, lowered_commands, has_bindings) =
        super::frame_table::prepare_render_commands(
            state.validation,
            &state.buffers,
            &state.pipelines,
            commands,
        )?;

    let completed = super::context::device_retired(state, device_handle);
    let prologue_row = if has_bindings {
        Some(super::frame_table::run_prologue_for_device(
            state,
            device_handle,
            logical_device,
            &staging_data,
            completed,
        )?)
    } else {
        None
    };

    let render_target = state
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
        .map(|(texture, resolve, ops)| (&**texture, resolve.as_deref(), *ops))
        .collect();
    let render_pass = create_render_pass(
        &attachments,
        render_target.depth_texture.as_deref(),
        clear_depth,
    );

    let command_buffer = logical_device.command_queue.new_command_buffer();
    super::frame_table::stage_bindless_uploads(logical_device, command_buffer);
    let encoder = command_buffer.new_render_command_encoder(render_pass);

    let is_mesh = super::render_commands::commands_use_mesh(commands);
    super::render_commands::declare_pass_resources(
        encoder,
        logical_device,
        &state.buffers,
        &state.textures,
        render_target.device_handle,
        is_mesh,
    )?;

    encoder.set_viewport(mtl::MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: f64::from(render_target.width),
        height: f64::from(render_target.height),
        znear: 0.0,
        zfar: 1.0,
    });
    encoder.set_scissor_rect(mtl::MTLScissorRect {
        x: 0,
        y: 0,
        width: u64::from(render_target.width),
        height: u64::from(render_target.height),
    });

    record(
        encoder,
        &lowered_commands,
        &state.pipelines,
        &state.buffers,
        prologue_row,
    )?;

    if is_mesh {
        super::objc_catch::catch_objc("end_encoding(mesh)", || encoder.end_encoding())?;
    } else {
        encoder.end_encoding();
    }
    command_buffer.commit();
    command_buffer.wait_until_completed();

    if let Some(row) = prologue_row
        && let Some(ld) = state.devices.get(&device_handle)
    {
        super::frame_table::record_submission_for_device(ld, row, completed);
    }

    Ok(())
}
