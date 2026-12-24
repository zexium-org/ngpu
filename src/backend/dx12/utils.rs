use super::types::LogicalDevice;
use crate::sync::MutexExt;
use anyhow::{Context, Result};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use windows::Win32::{
    Foundation::{CloseHandle, WAIT_OBJECT_0},
    Graphics::Direct3D12::{ID3D12CommandList, ID3D12CommandQueue, ID3D12Fence},
    System::Threading::{CreateEventA, INFINITE, WaitForSingleObject},
};

use crate::types::{
    AddressMode, BlendFactor, BlendOp, ColorTargetState, CompareFunction, DepthFormat, FilterMode,
    IndexFormat, PrimitiveTopology, TextureFormat, VertexFormat,
};
use windows::Win32::Graphics::{Direct3D, Direct3D12, Dxgi};

pub const fn format_to_dxgi(format: TextureFormat) -> Dxgi::Common::DXGI_FORMAT {
    match format {
        TextureFormat::R8Unorm => Dxgi::Common::DXGI_FORMAT_R8_UNORM,
        TextureFormat::Rg8Unorm => Dxgi::Common::DXGI_FORMAT_R8G8_UNORM,
        TextureFormat::Rgba8UnormSrgb => Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        TextureFormat::Rgba8Unorm => Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
        TextureFormat::Bgra8UnormSrgb => Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        TextureFormat::Bgra8Unorm => Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM,
        TextureFormat::Rgba16Float => Dxgi::Common::DXGI_FORMAT_R16G16B16A16_FLOAT,
        TextureFormat::Rgba32Float => Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT,
        TextureFormat::R16Unorm => Dxgi::Common::DXGI_FORMAT_R16_UNORM,
        TextureFormat::Rg16Unorm => Dxgi::Common::DXGI_FORMAT_R16G16_UNORM,
    }
}

pub const fn dxgi_to_format(format: Dxgi::Common::DXGI_FORMAT) -> Option<TextureFormat> {
    match format {
        Dxgi::Common::DXGI_FORMAT_R8_UNORM => Some(TextureFormat::R8Unorm),
        Dxgi::Common::DXGI_FORMAT_R8G8_UNORM => Some(TextureFormat::Rg8Unorm),
        Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => Some(TextureFormat::Rgba8UnormSrgb),
        Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM => Some(TextureFormat::Rgba8Unorm),
        Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => Some(TextureFormat::Bgra8UnormSrgb),
        Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM => Some(TextureFormat::Bgra8Unorm),
        Dxgi::Common::DXGI_FORMAT_R16G16B16A16_FLOAT => Some(TextureFormat::Rgba16Float),
        Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT => Some(TextureFormat::Rgba32Float),
        Dxgi::Common::DXGI_FORMAT_R16_UNORM => Some(TextureFormat::R16Unorm),
        Dxgi::Common::DXGI_FORMAT_R16G16_UNORM => Some(TextureFormat::Rg16Unorm),
        _ => None,
    }
}

pub const fn vertex_format_to_dxgi(format: VertexFormat) -> Dxgi::Common::DXGI_FORMAT {
    match format {
        VertexFormat::Float32 => Dxgi::Common::DXGI_FORMAT_R32_FLOAT,
        VertexFormat::Float32x2 => Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT,
        VertexFormat::Float32x3 => Dxgi::Common::DXGI_FORMAT_R32G32B32_FLOAT,
        VertexFormat::Float32x4 => Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT,
        VertexFormat::Uint32 => Dxgi::Common::DXGI_FORMAT_R32_UINT,
        VertexFormat::Sint32 => Dxgi::Common::DXGI_FORMAT_R32_SINT,
        VertexFormat::Uint8x4 => Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UINT,
        VertexFormat::Unorm8x4 => Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
    }
}

pub const fn topology_to_d3d12(topology: PrimitiveTopology) -> Direct3D::D3D_PRIMITIVE_TOPOLOGY {
    match topology {
        PrimitiveTopology::PointList => Direct3D::D3D_PRIMITIVE_TOPOLOGY_POINTLIST,
        PrimitiveTopology::LineList => Direct3D::D3D_PRIMITIVE_TOPOLOGY_LINELIST,
        PrimitiveTopology::LineStrip => Direct3D::D3D_PRIMITIVE_TOPOLOGY_LINESTRIP,
        PrimitiveTopology::TriangleList => Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        PrimitiveTopology::TriangleStrip => Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
    }
}

pub const fn topology_type_to_d3d12(
    topology: PrimitiveTopology,
) -> Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE {
    match topology {
        PrimitiveTopology::PointList => Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
        PrimitiveTopology::LineList | PrimitiveTopology::LineStrip => {
            Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE
        }
        PrimitiveTopology::TriangleList | PrimitiveTopology::TriangleStrip => {
            Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
        }
    }
}

pub const fn index_format_to_dxgi(format: IndexFormat) -> Dxgi::Common::DXGI_FORMAT {
    match format {
        IndexFormat::Uint16 => Dxgi::Common::DXGI_FORMAT_R16_UINT,
        IndexFormat::Uint32 => Dxgi::Common::DXGI_FORMAT_R32_UINT,
    }
}

pub const fn vendor_name(vendor_id: u32) -> &'static str {
    match vendor_id {
        0x1002 | 0x1022 => "AMD",
        0x10DE => "NVIDIA",
        0x8086 => "Intel",
        0x13B5 => "ARM",
        0x5143 => "Qualcomm",
        0x106B => "Apple",
        0x1414 => "Microsoft",
        _ => "Unknown",
    }
}

pub const fn device_type_from_flags(flags: Dxgi::DXGI_ADAPTER_FLAG) -> crate::types::DeviceType {
    if flags.contains(Dxgi::DXGI_ADAPTER_FLAG_SOFTWARE) {
        crate::types::DeviceType::Cpu
    } else {
        crate::types::DeviceType::DiscreteGpu
    }
}

pub const fn depth_format_to_dxgi(format: DepthFormat) -> Dxgi::Common::DXGI_FORMAT {
    match format {
        DepthFormat::Depth16Unorm => Dxgi::Common::DXGI_FORMAT_D16_UNORM,
        DepthFormat::Depth24PlusStencil8 => Dxgi::Common::DXGI_FORMAT_D24_UNORM_S8_UINT,
        DepthFormat::Depth24Plus | DepthFormat::Depth32Float => Dxgi::Common::DXGI_FORMAT_D32_FLOAT,
        DepthFormat::Depth32FloatStencil8 => Dxgi::Common::DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    }
}

/// D3D12 rejects color factors on alpha; `alpha` maps them to alpha counterparts.
pub const fn blend_factor_to_d3d12(factor: BlendFactor, alpha: bool) -> Direct3D12::D3D12_BLEND {
    match (factor, alpha) {
        (BlendFactor::Zero, _) => Direct3D12::D3D12_BLEND_ZERO,
        (BlendFactor::One, _) => Direct3D12::D3D12_BLEND_ONE,
        (BlendFactor::SrcColor, false) => Direct3D12::D3D12_BLEND_SRC_COLOR,
        (BlendFactor::OneMinusSrcColor, false) => Direct3D12::D3D12_BLEND_INV_SRC_COLOR,
        (BlendFactor::DstColor, false) => Direct3D12::D3D12_BLEND_DEST_COLOR,
        (BlendFactor::OneMinusDstColor, false) => Direct3D12::D3D12_BLEND_INV_DEST_COLOR,
        (BlendFactor::SrcAlpha | BlendFactor::SrcColor, _) => Direct3D12::D3D12_BLEND_SRC_ALPHA,
        (BlendFactor::OneMinusSrcAlpha | BlendFactor::OneMinusSrcColor, _) => {
            Direct3D12::D3D12_BLEND_INV_SRC_ALPHA
        }
        (BlendFactor::DstAlpha | BlendFactor::DstColor, _) => Direct3D12::D3D12_BLEND_DEST_ALPHA,
        (BlendFactor::OneMinusDstAlpha | BlendFactor::OneMinusDstColor, _) => {
            Direct3D12::D3D12_BLEND_INV_DEST_ALPHA
        }
        (BlendFactor::SrcAlphaSaturated, _) => Direct3D12::D3D12_BLEND_SRC_ALPHA_SAT,
    }
}

pub const fn blend_op_to_d3d12(op: BlendOp) -> Direct3D12::D3D12_BLEND_OP {
    match op {
        BlendOp::Add => Direct3D12::D3D12_BLEND_OP_ADD,
        BlendOp::Subtract => Direct3D12::D3D12_BLEND_OP_SUBTRACT,
        BlendOp::ReverseSubtract => Direct3D12::D3D12_BLEND_OP_REV_SUBTRACT,
        BlendOp::Min => Direct3D12::D3D12_BLEND_OP_MIN,
        BlendOp::Max => Direct3D12::D3D12_BLEND_OP_MAX,
    }
}

/// `None` writes output unmodified; `Min`/`Max` require `ONE` factors in D3D12.
pub fn render_target_blend_desc(
    target: ColorTargetState,
) -> Direct3D12::D3D12_RENDER_TARGET_BLEND_DESC {
    let opaque = Direct3D12::D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: false.into(),
        LogicOpEnable: false.into(),
        SrcBlend: Direct3D12::D3D12_BLEND_ONE,
        DestBlend: Direct3D12::D3D12_BLEND_ZERO,
        BlendOp: Direct3D12::D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: Direct3D12::D3D12_BLEND_ONE,
        DestBlendAlpha: Direct3D12::D3D12_BLEND_ZERO,
        BlendOpAlpha: Direct3D12::D3D12_BLEND_OP_ADD,
        LogicOp: Direct3D12::D3D12_LOGIC_OP_NOOP,
        RenderTargetWriteMask: target.write_mask.bits(),
    };
    let Some(blend) = target.blend else {
        return opaque;
    };
    let factors = |component: crate::types::BlendComponent, alpha: bool| {
        if matches!(component.op, BlendOp::Min | BlendOp::Max) {
            (Direct3D12::D3D12_BLEND_ONE, Direct3D12::D3D12_BLEND_ONE)
        } else {
            (
                blend_factor_to_d3d12(component.src_factor, alpha),
                blend_factor_to_d3d12(component.dst_factor, alpha),
            )
        }
    };
    let (src_color, dst_color) = factors(blend.color, false);
    let (src_alpha, dst_alpha) = factors(blend.alpha, true);
    Direct3D12::D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: true.into(),
        SrcBlend: src_color,
        DestBlend: dst_color,
        BlendOp: blend_op_to_d3d12(blend.color.op),
        SrcBlendAlpha: src_alpha,
        DestBlendAlpha: dst_alpha,
        BlendOpAlpha: blend_op_to_d3d12(blend.alpha.op),
        ..opaque
    }
}

/// Independent blend is enabled for more than one target.
pub fn blend_desc_for_targets(targets: &[ColorTargetState]) -> Direct3D12::D3D12_BLEND_DESC {
    let mut render_target: [Direct3D12::D3D12_RENDER_TARGET_BLEND_DESC; 8] = Default::default();
    for (slot, target) in render_target.iter_mut().zip(targets) {
        *slot = render_target_blend_desc(*target);
    }
    Direct3D12::D3D12_BLEND_DESC {
        AlphaToCoverageEnable: false.into(),
        IndependentBlendEnable: (targets.len() > 1).into(),
        RenderTarget: render_target,
    }
}

pub fn rtv_formats_for_targets(
    targets: &[ColorTargetState],
) -> ([Dxgi::Common::DXGI_FORMAT; 8], u32) {
    let mut formats = [Dxgi::Common::DXGI_FORMAT_UNKNOWN; 8];
    for (slot, target) in formats.iter_mut().zip(targets) {
        *slot = format_to_dxgi(target.format);
    }
    (formats, u32::try_from(targets.len().min(8)).unwrap_or(8))
}

pub const fn compare_to_d3d12(compare: CompareFunction) -> Direct3D12::D3D12_COMPARISON_FUNC {
    match compare {
        CompareFunction::Never => Direct3D12::D3D12_COMPARISON_FUNC_NEVER,
        CompareFunction::Less => Direct3D12::D3D12_COMPARISON_FUNC_LESS,
        CompareFunction::Equal => Direct3D12::D3D12_COMPARISON_FUNC_EQUAL,
        CompareFunction::LessEqual => Direct3D12::D3D12_COMPARISON_FUNC_LESS_EQUAL,
        CompareFunction::Greater => Direct3D12::D3D12_COMPARISON_FUNC_GREATER,
        CompareFunction::NotEqual => Direct3D12::D3D12_COMPARISON_FUNC_NOT_EQUAL,
        CompareFunction::GreaterEqual => Direct3D12::D3D12_COMPARISON_FUNC_GREATER_EQUAL,
        CompareFunction::Always => Direct3D12::D3D12_COMPARISON_FUNC_ALWAYS,
    }
}

pub const fn filter_to_d3d12(
    min: FilterMode,
    mag: FilterMode,
    mip: FilterMode,
) -> Direct3D12::D3D12_FILTER {
    match (min, mag, mip) {
        (FilterMode::Nearest, FilterMode::Nearest, FilterMode::Nearest) => {
            Direct3D12::D3D12_FILTER_MIN_MAG_MIP_POINT
        }
        (FilterMode::Nearest, FilterMode::Nearest, FilterMode::Linear) => {
            Direct3D12::D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR
        }
        (FilterMode::Nearest, FilterMode::Linear, FilterMode::Nearest) => {
            Direct3D12::D3D12_FILTER_MIN_POINT_MAG_LINEAR_MIP_POINT
        }
        (FilterMode::Nearest, FilterMode::Linear, FilterMode::Linear) => {
            Direct3D12::D3D12_FILTER_MIN_POINT_MAG_MIP_LINEAR
        }
        (FilterMode::Linear, FilterMode::Nearest, FilterMode::Nearest) => {
            Direct3D12::D3D12_FILTER_MIN_LINEAR_MAG_MIP_POINT
        }
        (FilterMode::Linear, FilterMode::Nearest, FilterMode::Linear) => {
            Direct3D12::D3D12_FILTER_MIN_LINEAR_MAG_POINT_MIP_LINEAR
        }
        (FilterMode::Linear, FilterMode::Linear, FilterMode::Nearest) => {
            Direct3D12::D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT
        }
        (FilterMode::Linear, FilterMode::Linear, FilterMode::Linear) => {
            Direct3D12::D3D12_FILTER_MIN_MAG_MIP_LINEAR
        }
    }
}

pub const fn address_mode_to_d3d12(mode: AddressMode) -> Direct3D12::D3D12_TEXTURE_ADDRESS_MODE {
    match mode {
        AddressMode::ClampToEdge => Direct3D12::D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressMode::Repeat => Direct3D12::D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        AddressMode::MirrorRepeat => Direct3D12::D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
    }
}

/// Reserves the timeline value inside [`LogicalDevice::queue_lock`] so
/// `(value, execute, signal)` is atomic against other queue submits.
pub(super) fn execute_command_lists_and_signal_device(
    logical_device: &LogicalDevice,
    command_lists: &[Option<ID3D12CommandList>],
) -> Result<u64> {
    execute_with_waits_and_signal_device(logical_device, &[], command_lists)
}

/// Waits, execute, and signal under one [`LogicalDevice::queue_lock`] hold; the
/// `Wait` orders the present copy after the context submission.
pub(super) fn execute_with_waits_and_signal_device(
    logical_device: &LogicalDevice,
    waits: &[(ID3D12Fence, u64)],
    command_lists: &[Option<ID3D12CommandList>],
) -> Result<u64> {
    let queue_lock = Arc::clone(&logical_device.queue_lock);
    let _guard = queue_lock.lock_unpoisoned();
    let api_log_on = super::api_log::enabled();
    let queue_id = if api_log_on {
        super::api_log::com_identity(&logical_device.command_queue)
    } else {
        0
    };
    for (producer_fence, value) in waits {
        if api_log_on {
            super::api_log::log_queue_wait(
                queue_id,
                super::api_log::com_identity(producer_fence),
                *value,
            );
        }
        unsafe { logical_device.command_queue.Wait(producer_fence, *value) }
            .context("device queue Wait before present copy")?;
    }
    let fence_value = logical_device.timeline_next.fetch_add(1, Ordering::Relaxed);
    if api_log_on {
        super::api_log::log_execute_command_lists(queue_id, command_lists.len());
    }
    super::compute::stage_marker(|| {
        format!(
            "execute device queue lists={} fence={fence_value}",
            command_lists.len()
        )
    });
    unsafe {
        logical_device
            .command_queue
            .ExecuteCommandLists(command_lists);
    }
    super::compute::dump_info_queue(&logical_device.device, "execute (device queue)");
    unsafe {
        logical_device
            .command_queue
            .Signal(&logical_device.fence, fence_value)
    }
    .context("Failed to signal device fence")?;
    logical_device
        .device_last_submitted_seq
        .store(fence_value, Ordering::Relaxed);
    if api_log_on {
        super::api_log::log_queue_signal(
            queue_id,
            super::api_log::com_identity(&logical_device.fence),
            fence_value,
        );
    }
    Ok(fence_value)
}

/// Caller must pre-allocate `tv` via `allocate_timeline_value`.
pub(super) fn execute_preallocated_context_submit(
    logical_device: &LogicalDevice,
    queue: &ID3D12CommandQueue,
    queue_lock: &Arc<Mutex<()>>,
    ctx_fence: &ID3D12Fence,
    command_lists: &[Option<ID3D12CommandList>],
    queue_waits: &[(ID3D12Fence, u64)],
    tv: u64,
) -> Result<()> {
    let _guard = queue_lock.lock_unpoisoned();
    if !queue_waits.is_empty() {
        let _tz = crate::tracy_zone!("ngpu.submit_worker.dx12.queue_wait");
        for (fence, value) in queue_waits {
            unsafe {
                queue
                    .Wait(fence, *value)
                    .context("cross-submit GPU queue Wait")?;
            };
        }
    }
    {
        let _tz = crate::tracy_zone!("ngpu.submit_worker.dx12.execute_and_signal");
        super::compute::stage_marker(|| {
            format!(
                "execute context queue lists={} fence={tv}",
                command_lists.len()
            )
        });
        unsafe {
            queue.ExecuteCommandLists(command_lists);
        }
        super::compute::dump_info_queue(&logical_device.device, "execute (context queue)");
        unsafe {
            queue
                .Signal(ctx_fence, tv)
                .context("Failed to signal context fence")?;
        };
    }
    Ok(())
}

/// Runs `f` under [`LogicalDevice::queue_lock`] (queue is externally synchronized).
pub(super) fn with_queue_lock<R>(logical_device: &LogicalDevice, f: impl FnOnce() -> R) -> R {
    let queue_lock = Arc::clone(&logical_device.queue_lock);
    let _guard = queue_lock.lock_unpoisoned();
    f()
}

pub(super) fn wait_for_fence(fence: &ID3D12Fence, value: u64) -> Result<()> {
    wait_for_fence_on_device(fence, value, None)
}

pub(super) fn wait_for_fence_on_device(
    fence: &ID3D12Fence,
    value: u64,
    ld: Option<&super::types::LogicalDevice>,
) -> Result<()> {
    let completed = unsafe { fence.GetCompletedValue() };
    if completed == u64::MAX {
        if let Some(ld) = ld {
            super::compute::dump_info_queue(&ld.device, "fence wait (device removed)");
            super::diagnostic::first_touch_device_removed(
                &ld.device,
                &ld.device_removed,
                "dx12::utils::wait_for_fence_on_device",
                value,
                completed,
            );
        }
        anyhow::bail!("GPU device removed while waiting for fence value {value}");
    }
    if completed < value {
        let event =
            unsafe { CreateEventA(None, false, false, None) }.context("Failed to create event")?;

        unsafe { fence.SetEventOnCompletion(value, event) }
            .context("Failed to set event on completion")?;

        unsafe { WaitForSingleObject(event, INFINITE) };
        unsafe { CloseHandle(event) }.ok();
    }
    let completed_after = unsafe { fence.GetCompletedValue() };
    if completed_after == u64::MAX {
        if let Some(ld) = ld {
            super::compute::dump_info_queue(&ld.device, "fence wait (device removed)");
            super::diagnostic::first_touch_device_removed(
                &ld.device,
                &ld.device_removed,
                "dx12::utils::wait_for_fence_on_device",
                value,
                completed_after,
            );
        }
        anyhow::bail!("GPU device removed after waiting for fence value {value}");
    }
    // GPU-execution (GBV) messages only exist once the work has run, so the
    // post-execute drain can miss them; this is the first point they are
    // guaranteed visible before a readback result is judged.
    if let Some(ld) = ld {
        super::compute::dump_info_queue(&ld.device, &format!("fence wait {value}"));
    }
    Ok(())
}

pub(super) fn wait_for_fence_timeout(
    fence: &ID3D12Fence,
    value: u64,
    timeout_ms: u32,
) -> Result<bool> {
    if unsafe { fence.GetCompletedValue() } >= value {
        return Ok(true);
    }
    let event =
        unsafe { CreateEventA(None, false, false, None) }.context("Failed to create event")?;

    unsafe { fence.SetEventOnCompletion(value, event) }
        .context("Failed to set event on completion")?;

    let result = unsafe { WaitForSingleObject(event, timeout_ms) };
    unsafe { CloseHandle(event) }.ok();

    Ok(result == WAIT_OBJECT_0)
}

pub fn depth_stencil_state(
    depth_stencil: Option<&crate::types::DepthStencilState>,
) -> (
    Direct3D12::D3D12_DEPTH_STENCIL_DESC,
    Dxgi::Common::DXGI_FORMAT,
) {
    depth_stencil.map_or_else(
        || {
            (
                Direct3D12::D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: false.into(),
                    ..Default::default()
                },
                Dxgi::Common::DXGI_FORMAT_UNKNOWN,
            )
        },
        |ds| {
            let desc = Direct3D12::D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: if ds.depth_write_enabled {
                    Direct3D12::D3D12_DEPTH_WRITE_MASK_ALL
                } else {
                    Direct3D12::D3D12_DEPTH_WRITE_MASK_ZERO
                },
                DepthFunc: compare_to_d3d12(ds.depth_compare),
                StencilEnable: false.into(),
                ..Default::default()
            };
            (desc, depth_format_to_dxgi(ds.format))
        },
    )
}
