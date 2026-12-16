//! Vulkan utility functions.
//!
//! Format conversions and memory helpers.

use crate::types::{
    AddressMode, BlendFactor, BlendOp, CompareFunction, DepthFormat, FilterMode, IndexFormat,
    PrimitiveTopology, TextureFormat, VertexFormat,
};
use ash::vk;

/// Convert Ngpu `TextureFormat` to Vulkan format.
pub const fn format_to_vk(format: TextureFormat) -> vk::Format {
    match format {
        TextureFormat::R8Unorm => vk::Format::R8_UNORM,
        TextureFormat::Rg8Unorm => vk::Format::R8G8_UNORM,
        TextureFormat::Rgba8UnormSrgb => vk::Format::R8G8B8A8_SRGB,
        TextureFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        TextureFormat::Bgra8UnormSrgb => vk::Format::B8G8R8A8_SRGB,
        TextureFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        TextureFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        TextureFormat::Rgba32Float => vk::Format::R32G32B32A32_SFLOAT,
    }
}

/// Convert Ngpu `VertexFormat` to Vulkan format.
pub const fn vertex_format_to_vk(format: VertexFormat) -> vk::Format {
    match format {
        VertexFormat::Float32 => vk::Format::R32_SFLOAT,
        VertexFormat::Float32x2 => vk::Format::R32G32_SFLOAT,
        VertexFormat::Float32x3 => vk::Format::R32G32B32_SFLOAT,
        VertexFormat::Float32x4 => vk::Format::R32G32B32A32_SFLOAT,
        VertexFormat::Uint32 => vk::Format::R32_UINT,
        VertexFormat::Sint32 => vk::Format::R32_SINT,
        VertexFormat::Uint8x4 => vk::Format::R8G8B8A8_UINT,
        VertexFormat::Unorm8x4 => vk::Format::R8G8B8A8_UNORM,
    }
}

/// Convert Ngpu `PrimitiveTopology` to Vulkan topology.
pub const fn topology_to_vk(topology: PrimitiveTopology) -> vk::PrimitiveTopology {
    match topology {
        PrimitiveTopology::PointList => vk::PrimitiveTopology::POINT_LIST,
        PrimitiveTopology::LineList => vk::PrimitiveTopology::LINE_LIST,
        PrimitiveTopology::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
        PrimitiveTopology::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
        PrimitiveTopology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
    }
}

/// Convert Ngpu `IndexFormat` to Vulkan index type.
pub const fn index_format_to_vk(format: IndexFormat) -> vk::IndexType {
    match format {
        IndexFormat::Uint16 => vk::IndexType::UINT16,
        IndexFormat::Uint32 => vk::IndexType::UINT32,
    }
}

/// Convert Vulkan format to Ngpu `TextureFormat`.
/// Returns None for unsupported formats.
pub const fn vk_to_format(format: vk::Format) -> Option<TextureFormat> {
    match format {
        vk::Format::R8_UNORM => Some(TextureFormat::R8Unorm),
        vk::Format::R8G8_UNORM => Some(TextureFormat::Rg8Unorm),
        vk::Format::R8G8B8A8_SRGB => Some(TextureFormat::Rgba8UnormSrgb),
        vk::Format::R8G8B8A8_UNORM => Some(TextureFormat::Rgba8Unorm),
        vk::Format::B8G8R8A8_SRGB => Some(TextureFormat::Bgra8UnormSrgb),
        vk::Format::B8G8R8A8_UNORM => Some(TextureFormat::Bgra8Unorm),
        vk::Format::R16G16B16A16_SFLOAT => Some(TextureFormat::Rgba16Float),
        vk::Format::R32G32B32A32_SFLOAT => Some(TextureFormat::Rgba32Float),
        _ => None,
    }
}

/// Apply buffer sharing mode for resources that may be used from both the
/// graphics/present queue and a dedicated compute-family context queue.
///
/// When `families` is `Some([graphics, compute])`, uses [`vk::SharingMode::CONCURRENT`]
/// so timeline waits alone are sufficient (no queue-family ownership transfers).
/// When `None` (same family), keeps [`vk::SharingMode::EXCLUSIVE`].
pub fn with_buffer_sharing<'a>(
    info: vk::BufferCreateInfo<'a>,
    families: Option<&'a [u32; 2]>,
) -> vk::BufferCreateInfo<'a> {
    families.map_or_else(
        || info.sharing_mode(vk::SharingMode::EXCLUSIVE),
        |f| {
            info.sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(f)
        },
    )
}

/// Like [`with_buffer_sharing`] for images.
pub fn with_image_sharing<'a>(
    info: vk::ImageCreateInfo<'a>,
    families: Option<&'a [u32; 2]>,
) -> vk::ImageCreateInfo<'a> {
    families.map_or_else(
        || info.sharing_mode(vk::SharingMode::EXCLUSIVE),
        |f| {
            info.sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(f)
        },
    )
}

/// Find a suitable memory type for allocation.
pub fn find_memory_type(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    type_filter: u32,
    properties: vk::MemoryPropertyFlags,
) -> Option<u32> {
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };

    (0..mem_props.memory_type_count).find(|&i| {
        (type_filter & (1 << i)) != 0
            && mem_props
                .memory_types
                .get(i as usize)
                .is_some_and(|t| t.property_flags.contains(properties))
    })
}

/// Convert Ngpu `DepthFormat` to Vulkan format.
pub const fn depth_format_to_vk(format: DepthFormat) -> vk::Format {
    match format {
        DepthFormat::Depth16Unorm => vk::Format::D16_UNORM,
        DepthFormat::Depth24Plus | DepthFormat::Depth32Float => vk::Format::D32_SFLOAT,
        DepthFormat::Depth24PlusStencil8 => vk::Format::D24_UNORM_S8_UINT,
        DepthFormat::Depth32FloatStencil8 => vk::Format::D32_SFLOAT_S8_UINT,
    }
}

/// Get the aspect mask for a depth format.
pub fn depth_aspect_mask(format: DepthFormat) -> vk::ImageAspectFlags {
    if format.has_stencil() {
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
    } else {
        vk::ImageAspectFlags::DEPTH
    }
}

/// Convert ngpu `BlendFactor` to Vulkan blend factor.
pub const fn blend_factor_to_vk(factor: BlendFactor) -> vk::BlendFactor {
    match factor {
        BlendFactor::Zero => vk::BlendFactor::ZERO,
        BlendFactor::One => vk::BlendFactor::ONE,
        BlendFactor::SrcColor => vk::BlendFactor::SRC_COLOR,
        BlendFactor::OneMinusSrcColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        BlendFactor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstColor => vk::BlendFactor::DST_COLOR,
        BlendFactor::OneMinusDstColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        BlendFactor::DstAlpha => vk::BlendFactor::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        BlendFactor::SrcAlphaSaturated => vk::BlendFactor::SRC_ALPHA_SATURATE,
    }
}

/// Convert ngpu `BlendOp` to Vulkan blend op.
pub const fn blend_op_to_vk(op: BlendOp) -> vk::BlendOp {
    match op {
        BlendOp::Add => vk::BlendOp::ADD,
        BlendOp::Subtract => vk::BlendOp::SUBTRACT,
        BlendOp::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Min => vk::BlendOp::MIN,
        BlendOp::Max => vk::BlendOp::MAX,
    }
}

/// Convert Ngpu `CompareFunction` to Vulkan compare op.
pub const fn compare_to_vk(compare: CompareFunction) -> vk::CompareOp {
    match compare {
        CompareFunction::Never => vk::CompareOp::NEVER,
        CompareFunction::Less => vk::CompareOp::LESS,
        CompareFunction::Equal => vk::CompareOp::EQUAL,
        CompareFunction::LessEqual => vk::CompareOp::LESS_OR_EQUAL,
        CompareFunction::Greater => vk::CompareOp::GREATER,
        CompareFunction::NotEqual => vk::CompareOp::NOT_EQUAL,
        CompareFunction::GreaterEqual => vk::CompareOp::GREATER_OR_EQUAL,
        CompareFunction::Always => vk::CompareOp::ALWAYS,
    }
}

/// Convert Ngpu `AddressMode` to Vulkan sampler address mode.
pub const fn address_mode_to_vk(mode: AddressMode) -> vk::SamplerAddressMode {
    match mode {
        AddressMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        AddressMode::Repeat => vk::SamplerAddressMode::REPEAT,
        AddressMode::MirrorRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
    }
}

/// Convert Ngpu `FilterMode` to Vulkan filter.
pub const fn filter_to_vk(mode: FilterMode) -> vk::Filter {
    match mode {
        FilterMode::Nearest => vk::Filter::NEAREST,
        FilterMode::Linear => vk::Filter::LINEAR,
    }
}

/// Convert Ngpu `FilterMode` to Vulkan sampler mipmap mode.
pub const fn mipmap_mode_to_vk(mode: FilterMode) -> vk::SamplerMipmapMode {
    match mode {
        FilterMode::Nearest => vk::SamplerMipmapMode::NEAREST,
        FilterMode::Linear => vk::SamplerMipmapMode::LINEAR,
    }
}

/// 単一ミップ・単一レイヤの 2D 画像ビューを生成する。`label` はエラー文言用。
pub(super) fn create_view_2d(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
    aspect_mask: vk::ImageAspectFlags,
    label: &str,
) -> anyhow::Result<vk::ImageView> {
    create_view_2d_mips(device, image, format, aspect_mask, (0, 1), label)
}

/// 2D ビューを生成する。`(base_mip_level, level_count)` が覆うミップ範囲。
pub(super) fn create_view_2d_mips(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
    aspect_mask: vk::ImageAspectFlags,
    (base_mip_level, level_count): (u32, u32),
    label: &str,
) -> anyhow::Result<vk::ImageView> {
    use anyhow::Context as _;
    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask,
            base_mip_level,
            level_count,
            base_array_layer: 0,
            layer_count: 1,
        });
    unsafe { device.create_image_view(&view_info, None) }
        .with_context(|| format!("Failed to create {label} view"))
}

pub(super) const fn samples_to_vk(samples: crate::types::SampleCount) -> vk::SampleCountFlags {
    match samples {
        crate::types::SampleCount::X1 => vk::SampleCountFlags::TYPE_1,
        crate::types::SampleCount::X2 => vk::SampleCountFlags::TYPE_2,
        crate::types::SampleCount::X4 => vk::SampleCountFlags::TYPE_4,
        crate::types::SampleCount::X8 => vk::SampleCountFlags::TYPE_8,
    }
}
