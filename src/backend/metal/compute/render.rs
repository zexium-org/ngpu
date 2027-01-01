use super::{
    Context, DeviceHandle, MTLCommandBuffer, MTLCommandEncoder, MTLRenderCommandEncoder,
    MetalState, RenderCommand, RenderPassSubmit, Result, msg_send, mtl,
};

/// Record into an existing command buffer; no commit/wait.
pub(in super::super) fn record_render_pass_to_buffer(
    state: &MetalState,
    command_buffer: &mtl::CommandBufferRef,
    logical_device: &super::super::types::LogicalDevice,
    device_handle: DeviceHandle,
    pass: RenderPassSubmit<'_>,
) -> Result<()> {
    let RenderPassSubmit {
        target,
        color_ops,
        commands,
        frame_table_slot,
        snapshot,
    } = pass;
    let render_target = state
        .resources
        .render_targets
        .get(&target)
        .context("Invalid render target")?;

    let clear_depth = commands.iter().find_map(|cmd| match cmd {
        RenderCommand::ClearDepth(depth) => Some(*depth),
        _ => None,
    });

    let color_textures =
        super::super::render_target::color_attachments(state, render_target, color_ops)?;
    let attachments: Vec<_> = color_textures
        .iter()
        .map(|(texture, resolve, ops)| (&**texture, resolve.as_ref().map(|r| &**r), *ops))
        .collect();
    let render_pass = super::super::render_commands::create_render_pass(
        &attachments,
        render_target.depth_texture.as_deref(),
        clear_depth,
    )?;

    let is_mesh = super::super::render_commands::commands_use_mesh(commands);
    super::super::frame_table::stage_bindless_uploads(logical_device, command_buffer)?;
    let encoder = if is_mesh {
        super::super::objc_catch::catch_objc("new_render_command_encoder(mesh)", || {
            command_buffer.renderCommandEncoderWithDescriptor(&render_pass)
        })?
        .ok_or_else(|| anyhow::anyhow!("renderCommandEncoderWithDescriptor returned nil"))?
    } else {
        command_buffer
            .renderCommandEncoderWithDescriptor(&render_pass)
            .ok_or_else(|| anyhow::anyhow!("renderCommandEncoderWithDescriptor returned nil"))?
    };
    super::super::render_commands::declare_pass_resources(
        &encoder,
        logical_device,
        super::super::render_commands::PassResourceDeclaration {
            buffers: &state.resources.buffers,
            textures: &state.resources.textures,
            accels: &state.resources.accels,
            device_handle,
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

    super::super::render_commands::record(
        &encoder,
        commands,
        &state.resources.pipelines,
        &state.resources.buffers,
        frame_table_slot,
    )?;

    if is_mesh {
        super::super::objc_catch::catch_objc("end_encoding(mesh)", || encoder.endEncoding())?;
    } else {
        encoder.endEncoding();
    }
    Ok(())
}

/// `localizedDescription` of the command buffer error, or `"<none>"`.
pub(in super::super) fn read_command_buffer_error_description(
    buf: &mtl::CommandBufferRef,
) -> String {
    use objc2::runtime::AnyObject;
    unsafe {
        let err: *mut AnyObject = msg_send![buf, error];
        if err.is_null() {
            return "<none>".into();
        }
        let nsstr: *mut AnyObject = msg_send![err, localizedDescription];
        if nsstr.is_null() {
            return "<error with no description>".into();
        }
        let utf8: *const std::os::raw::c_char = msg_send![nsstr, UTF8String];
        if utf8.is_null() {
            return "<error with null UTF8>".into();
        }
        std::ffi::CStr::from_ptr(utf8)
            .to_string_lossy()
            .into_owned()
    }
}
