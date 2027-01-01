use crate::types::{
    AddressMode, BlendFactor, BlendOp, ColorTargetState, CompareFunction, DepthFormat, FilterMode,
    IndexFormat, PrimitiveTopology, TextureFormat, VertexFormat,
};
use windows::Win32::Graphics::{Direct3D, Direct3D12, Dxgi};

pub(in crate::backend::dx12) const fn format_to_dxgi(
    format: TextureFormat,
) -> Dxgi::Common::DXGI_FORMAT {
    match format {
        TextureFormat::R8Unorm => Dxgi::Common::DXGI_FORMAT_R8_UNORM,
        TextureFormat::Rg8Unorm => Dxgi::Common::DXGI_FORMAT_R8G8_UNORM,
        TextureFormat::Rgba8UnormSrgb => Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        TextureFormat::Rgba8Unorm => Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
        TextureFormat::Bgra8UnormSrgb => Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        TextureFormat::Bgra8Unorm => Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM,
        TextureFormat::Rgba16Float => Dxgi::Common::DXGI_FORMAT_R16G16B16A16_FLOAT,
        TextureFormat::Rgba32Float => Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT,
        TextureFormat::R32Float => Dxgi::Common::DXGI_FORMAT_R32_FLOAT,
        TextureFormat::R16Unorm => Dxgi::Common::DXGI_FORMAT_R16_UNORM,
        TextureFormat::Rg16Unorm => Dxgi::Common::DXGI_FORMAT_R16G16_UNORM,
    }
}

pub(in crate::backend::dx12) const fn dxgi_to_format(
    format: Dxgi::Common::DXGI_FORMAT,
) -> Option<TextureFormat> {
    match format {
        Dxgi::Common::DXGI_FORMAT_R8_UNORM => Some(TextureFormat::R8Unorm),
        Dxgi::Common::DXGI_FORMAT_R8G8_UNORM => Some(TextureFormat::Rg8Unorm),
        Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => Some(TextureFormat::Rgba8UnormSrgb),
        Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM => Some(TextureFormat::Rgba8Unorm),
        Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => Some(TextureFormat::Bgra8UnormSrgb),
        Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM => Some(TextureFormat::Bgra8Unorm),
        Dxgi::Common::DXGI_FORMAT_R16G16B16A16_FLOAT => Some(TextureFormat::Rgba16Float),
        Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT => Some(TextureFormat::Rgba32Float),
        Dxgi::Common::DXGI_FORMAT_R32_FLOAT => Some(TextureFormat::R32Float),
        Dxgi::Common::DXGI_FORMAT_R16_UNORM => Some(TextureFormat::R16Unorm),
        Dxgi::Common::DXGI_FORMAT_R16G16_UNORM => Some(TextureFormat::Rg16Unorm),
        _ => None,
    }
}

pub(in crate::backend::dx12) const fn vertex_format_to_dxgi(
    format: VertexFormat,
) -> Dxgi::Common::DXGI_FORMAT {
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

pub(in crate::backend::dx12) const fn topology_to_d3d12(
    topology: PrimitiveTopology,
) -> Direct3D::D3D_PRIMITIVE_TOPOLOGY {
    match topology {
        PrimitiveTopology::PointList => Direct3D::D3D_PRIMITIVE_TOPOLOGY_POINTLIST,
        PrimitiveTopology::LineList => Direct3D::D3D_PRIMITIVE_TOPOLOGY_LINELIST,
        PrimitiveTopology::LineStrip => Direct3D::D3D_PRIMITIVE_TOPOLOGY_LINESTRIP,
        PrimitiveTopology::TriangleList => Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        PrimitiveTopology::TriangleStrip => Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
    }
}

pub(in crate::backend::dx12) const fn topology_type_to_d3d12(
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

pub(in crate::backend::dx12) const fn index_format_to_dxgi(
    format: IndexFormat,
) -> Dxgi::Common::DXGI_FORMAT {
    match format {
        IndexFormat::Uint16 => Dxgi::Common::DXGI_FORMAT_R16_UINT,
        IndexFormat::Uint32 => Dxgi::Common::DXGI_FORMAT_R32_UINT,
    }
}

pub(in crate::backend::dx12) const fn vendor_name(vendor_id: u32) -> &'static str {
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

pub(in crate::backend::dx12) const fn device_type_from_flags(
    flags: Dxgi::DXGI_ADAPTER_FLAG,
) -> crate::types::DeviceType {
    if flags.contains(Dxgi::DXGI_ADAPTER_FLAG_SOFTWARE) {
        crate::types::DeviceType::Cpu
    } else {
        crate::types::DeviceType::DiscreteGpu
    }
}

pub(in crate::backend::dx12) const fn depth_format_to_dxgi(
    format: DepthFormat,
) -> Dxgi::Common::DXGI_FORMAT {
    match format {
        DepthFormat::Depth16Unorm => Dxgi::Common::DXGI_FORMAT_D16_UNORM,
        DepthFormat::Depth24PlusStencil8 => Dxgi::Common::DXGI_FORMAT_D24_UNORM_S8_UINT,
        DepthFormat::Depth24Plus | DepthFormat::Depth32Float => Dxgi::Common::DXGI_FORMAT_D32_FLOAT,
        DepthFormat::Depth32FloatStencil8 => Dxgi::Common::DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
    }
}

/// D3D12 rejects color factors on alpha; `alpha` maps them to alpha counterparts.
pub(in crate::backend::dx12) const fn blend_factor_to_d3d12(
    factor: BlendFactor,
    alpha: bool,
) -> Direct3D12::D3D12_BLEND {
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

pub(in crate::backend::dx12) const fn blend_op_to_d3d12(op: BlendOp) -> Direct3D12::D3D12_BLEND_OP {
    match op {
        BlendOp::Add => Direct3D12::D3D12_BLEND_OP_ADD,
        BlendOp::Subtract => Direct3D12::D3D12_BLEND_OP_SUBTRACT,
        BlendOp::ReverseSubtract => Direct3D12::D3D12_BLEND_OP_REV_SUBTRACT,
        BlendOp::Min => Direct3D12::D3D12_BLEND_OP_MIN,
        BlendOp::Max => Direct3D12::D3D12_BLEND_OP_MAX,
    }
}

/// `Blend::Replace` writes output unmodified; `Min`/`Max` require `ONE` factors in D3D12.
pub(super) fn render_target_blend_desc(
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
    let Some(blend) = target.blend.state() else {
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
pub(in crate::backend::dx12) fn blend_desc_for_targets(
    targets: &[ColorTargetState],
) -> Direct3D12::D3D12_BLEND_DESC {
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

pub(in crate::backend::dx12) fn rtv_formats_for_targets(
    targets: &[ColorTargetState],
) -> ([Dxgi::Common::DXGI_FORMAT; 8], u32) {
    let mut formats = [Dxgi::Common::DXGI_FORMAT_UNKNOWN; 8];
    for (slot, target) in formats.iter_mut().zip(targets) {
        *slot = format_to_dxgi(target.format.get());
    }
    (formats, u32::try_from(targets.len().min(8)).unwrap_or(8))
}

pub(in crate::backend::dx12) const fn compare_to_d3d12(
    compare: CompareFunction,
) -> Direct3D12::D3D12_COMPARISON_FUNC {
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

/// Comparison and anisotropic filtering are filter variants in D3D12, not
/// separate toggles: a compare sampler without the `COMPARISON_` variant
/// samples unfiltered depth, and `MaxAnisotropy` is ignored without the
/// `ANISOTROPIC` variant. Anisotropy implies linear min/mag/mip in D3D12.
pub(in crate::backend::dx12) const fn filter_to_d3d12(
    min: FilterMode,
    mag: FilterMode,
    mip: FilterMode,
    compare: bool,
    anisotropic: bool,
) -> Direct3D12::D3D12_FILTER {
    use Direct3D12::{
        D3D12_FILTER_ANISOTROPIC, D3D12_FILTER_COMPARISON_ANISOTROPIC,
        D3D12_FILTER_COMPARISON_MIN_LINEAR_MAG_MIP_POINT,
        D3D12_FILTER_COMPARISON_MIN_LINEAR_MAG_POINT_MIP_LINEAR,
        D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT,
        D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR, D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT,
        D3D12_FILTER_COMPARISON_MIN_MAG_POINT_MIP_LINEAR,
        D3D12_FILTER_COMPARISON_MIN_POINT_MAG_LINEAR_MIP_POINT,
        D3D12_FILTER_COMPARISON_MIN_POINT_MAG_MIP_LINEAR, D3D12_FILTER_MIN_LINEAR_MAG_MIP_POINT,
        D3D12_FILTER_MIN_LINEAR_MAG_POINT_MIP_LINEAR, D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT,
        D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_FILTER_MIN_MAG_MIP_POINT,
        D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR, D3D12_FILTER_MIN_POINT_MAG_LINEAR_MIP_POINT,
        D3D12_FILTER_MIN_POINT_MAG_MIP_LINEAR,
    };
    if anisotropic {
        return if compare {
            D3D12_FILTER_COMPARISON_ANISOTROPIC
        } else {
            D3D12_FILTER_ANISOTROPIC
        };
    }
    match (compare, min, mag, mip) {
        (false, FilterMode::Nearest, FilterMode::Nearest, FilterMode::Nearest) => {
            D3D12_FILTER_MIN_MAG_MIP_POINT
        }
        (false, FilterMode::Nearest, FilterMode::Nearest, FilterMode::Linear) => {
            D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR
        }
        (false, FilterMode::Nearest, FilterMode::Linear, FilterMode::Nearest) => {
            D3D12_FILTER_MIN_POINT_MAG_LINEAR_MIP_POINT
        }
        (false, FilterMode::Nearest, FilterMode::Linear, FilterMode::Linear) => {
            D3D12_FILTER_MIN_POINT_MAG_MIP_LINEAR
        }
        (false, FilterMode::Linear, FilterMode::Nearest, FilterMode::Nearest) => {
            D3D12_FILTER_MIN_LINEAR_MAG_MIP_POINT
        }
        (false, FilterMode::Linear, FilterMode::Nearest, FilterMode::Linear) => {
            D3D12_FILTER_MIN_LINEAR_MAG_POINT_MIP_LINEAR
        }
        (false, FilterMode::Linear, FilterMode::Linear, FilterMode::Nearest) => {
            D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT
        }
        (false, FilterMode::Linear, FilterMode::Linear, FilterMode::Linear) => {
            D3D12_FILTER_MIN_MAG_MIP_LINEAR
        }
        (true, FilterMode::Nearest, FilterMode::Nearest, FilterMode::Nearest) => {
            D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT
        }
        (true, FilterMode::Nearest, FilterMode::Nearest, FilterMode::Linear) => {
            D3D12_FILTER_COMPARISON_MIN_MAG_POINT_MIP_LINEAR
        }
        (true, FilterMode::Nearest, FilterMode::Linear, FilterMode::Nearest) => {
            D3D12_FILTER_COMPARISON_MIN_POINT_MAG_LINEAR_MIP_POINT
        }
        (true, FilterMode::Nearest, FilterMode::Linear, FilterMode::Linear) => {
            D3D12_FILTER_COMPARISON_MIN_POINT_MAG_MIP_LINEAR
        }
        (true, FilterMode::Linear, FilterMode::Nearest, FilterMode::Nearest) => {
            D3D12_FILTER_COMPARISON_MIN_LINEAR_MAG_MIP_POINT
        }
        (true, FilterMode::Linear, FilterMode::Nearest, FilterMode::Linear) => {
            D3D12_FILTER_COMPARISON_MIN_LINEAR_MAG_POINT_MIP_LINEAR
        }
        (true, FilterMode::Linear, FilterMode::Linear, FilterMode::Nearest) => {
            D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT
        }
        (true, FilterMode::Linear, FilterMode::Linear, FilterMode::Linear) => {
            D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR
        }
    }
}

pub(in crate::backend::dx12) const fn address_mode_to_d3d12(
    mode: AddressMode,
) -> Direct3D12::D3D12_TEXTURE_ADDRESS_MODE {
    match mode {
        AddressMode::ClampToEdge => Direct3D12::D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressMode::Repeat => Direct3D12::D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        AddressMode::MirrorRepeat => Direct3D12::D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
    }
}

pub(in crate::backend::dx12) fn depth_stencil_state(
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
                DepthWriteMask: if ds.depth_write.enabled() {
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
