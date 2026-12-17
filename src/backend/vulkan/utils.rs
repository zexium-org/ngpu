//! Vulkan utility functions.
//!
//! Format conversions and memory helpers.

use crate::backend::vulkan::sys;
use crate::types::{
    AddressMode, BlendFactor, BlendOp, CompareFunction, DepthFormat, FilterMode, IndexFormat,
    PrimitiveTopology, TextureFormat, VertexFormat,
};

/// Convert Ngpu `TextureFormat` to Vulkan format.
pub const fn format_to_vk(format: TextureFormat) -> sys::VkFormat {
    match format {
        TextureFormat::R8Unorm => sys::VkFormat::FORMAT_R8_UNORM,
        TextureFormat::Rg8Unorm => sys::VkFormat::FORMAT_R8G8_UNORM,
        TextureFormat::Rgba8UnormSrgb => sys::VkFormat::FORMAT_R8G8B8A8_SRGB,
        TextureFormat::Rgba8Unorm => sys::VkFormat::FORMAT_R8G8B8A8_UNORM,
        TextureFormat::Bgra8UnormSrgb => sys::VkFormat::FORMAT_B8G8R8A8_SRGB,
        TextureFormat::Bgra8Unorm => sys::VkFormat::FORMAT_B8G8R8A8_UNORM,
        TextureFormat::Rgba16Float => sys::VkFormat::FORMAT_R16G16B16A16_SFLOAT,
        TextureFormat::Rgba32Float => sys::VkFormat::FORMAT_R32G32B32A32_SFLOAT,
    }
}

/// Convert Ngpu `VertexFormat` to Vulkan format.
pub const fn vertex_format_to_vk(format: VertexFormat) -> sys::VkFormat {
    match format {
        VertexFormat::Float32 => sys::VkFormat::FORMAT_R32_SFLOAT,
        VertexFormat::Float32x2 => sys::VkFormat::FORMAT_R32G32_SFLOAT,
        VertexFormat::Float32x3 => sys::VkFormat::FORMAT_R32G32B32_SFLOAT,
        VertexFormat::Float32x4 => sys::VkFormat::FORMAT_R32G32B32A32_SFLOAT,
        VertexFormat::Uint32 => sys::VkFormat::FORMAT_R32_UINT,
        VertexFormat::Sint32 => sys::VkFormat::FORMAT_R32_SINT,
        VertexFormat::Uint8x4 => sys::VkFormat::FORMAT_R8G8B8A8_UINT,
        VertexFormat::Unorm8x4 => sys::VkFormat::FORMAT_R8G8B8A8_UNORM,
    }
}

/// Convert Ngpu `PrimitiveTopology` to Vulkan topology.
pub const fn topology_to_vk(topology: PrimitiveTopology) -> sys::VkPrimitiveTopology {
    match topology {
        PrimitiveTopology::PointList => sys::VkPrimitiveTopology::PRIMITIVE_TOPOLOGY_POINT_LIST,
        PrimitiveTopology::LineList => sys::VkPrimitiveTopology::PRIMITIVE_TOPOLOGY_LINE_LIST,
        PrimitiveTopology::LineStrip => sys::VkPrimitiveTopology::PRIMITIVE_TOPOLOGY_LINE_STRIP,
        PrimitiveTopology::TriangleList => {
            sys::VkPrimitiveTopology::PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
        }
        PrimitiveTopology::TriangleStrip => {
            sys::VkPrimitiveTopology::PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
        }
    }
}

/// Convert Ngpu `IndexFormat` to Vulkan index type.
pub const fn index_format_to_vk(format: IndexFormat) -> sys::VkIndexType {
    match format {
        IndexFormat::Uint16 => sys::VkIndexType::INDEX_TYPE_UINT16,
        IndexFormat::Uint32 => sys::VkIndexType::INDEX_TYPE_UINT32,
    }
}

/// Convert Vulkan format to Ngpu `TextureFormat`.
/// Returns None for unsupported formats.
pub const fn vk_to_format(format: sys::VkFormat) -> Option<TextureFormat> {
    match format {
        sys::VkFormat::FORMAT_R8_UNORM => Some(TextureFormat::R8Unorm),
        sys::VkFormat::FORMAT_R8G8_UNORM => Some(TextureFormat::Rg8Unorm),
        sys::VkFormat::FORMAT_R8G8B8A8_SRGB => Some(TextureFormat::Rgba8UnormSrgb),
        sys::VkFormat::FORMAT_R8G8B8A8_UNORM => Some(TextureFormat::Rgba8Unorm),
        sys::VkFormat::FORMAT_B8G8R8A8_SRGB => Some(TextureFormat::Bgra8UnormSrgb),
        sys::VkFormat::FORMAT_B8G8R8A8_UNORM => Some(TextureFormat::Bgra8Unorm),
        sys::VkFormat::FORMAT_R16G16B16A16_SFLOAT => Some(TextureFormat::Rgba16Float),
        sys::VkFormat::FORMAT_R32G32B32A32_SFLOAT => Some(TextureFormat::Rgba32Float),
        _ => None,
    }
}

/// Apply buffer sharing mode for resources that may be used from both the
/// graphics/present queue and a dedicated compute-family context queue.
///
/// When `families` is `Some([graphics, compute])`, uses `VK_SHARING_MODE_CONCURRENT`
/// so timeline waits alone are sufficient (no queue-family ownership transfers).
/// When `None` (same family), keeps `VK_SHARING_MODE_EXCLUSIVE`.
///
/// Lifetime: the result stores a raw pointer to `families`; the referent must outlive
/// the `vkCreateBuffer` call that consumes the result.
pub fn with_buffer_sharing(
    mut info: sys::VkBufferCreateInfo,
    families: Option<&[u32; 2]>,
) -> sys::VkBufferCreateInfo {
    match families {
        None => info.sharingMode = sys::VkSharingMode::SHARING_MODE_EXCLUSIVE,
        Some(f) => {
            info.sharingMode = sys::VkSharingMode::SHARING_MODE_CONCURRENT;
            info.queueFamilyIndexCount = sys::slice_len(f);
            info.pQueueFamilyIndices = sys::slice_ptr(f);
        }
    }
    info
}

/// Like [`with_buffer_sharing`] for images; same lifetime contract.
pub fn with_image_sharing(
    mut info: sys::VkImageCreateInfo,
    families: Option<&[u32; 2]>,
) -> sys::VkImageCreateInfo {
    match families {
        None => info.sharingMode = sys::VkSharingMode::SHARING_MODE_EXCLUSIVE,
        Some(f) => {
            info.sharingMode = sys::VkSharingMode::SHARING_MODE_CONCURRENT;
            info.queueFamilyIndexCount = sys::slice_len(f);
            info.pQueueFamilyIndices = sys::slice_ptr(f);
        }
    }
    info
}

/// Find a suitable memory type for allocation.
pub fn find_memory_type(
    instance: &sys::Instance,
    physical_device: sys::PhysicalDevice,
    type_filter: u32,
    properties: sys::MemoryProperty,
) -> Option<u32> {
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };

    (0..mem_props.memoryTypeCount).find(|&i| {
        (type_filter & (1 << i)) != 0
            && mem_props.memoryTypes.get(i as usize).is_some_and(|t| {
                sys::MemoryProperty::from_raw(t.propertyFlags).contains(properties)
            })
    })
}

/// Convert Ngpu `DepthFormat` to Vulkan format.
pub const fn depth_format_to_vk(format: DepthFormat) -> sys::VkFormat {
    match format {
        DepthFormat::Depth16Unorm => sys::VkFormat::FORMAT_D16_UNORM,
        DepthFormat::Depth24Plus | DepthFormat::Depth32Float => sys::VkFormat::FORMAT_D32_SFLOAT,
        DepthFormat::Depth24PlusStencil8 => sys::VkFormat::FORMAT_D24_UNORM_S8_UINT,
        DepthFormat::Depth32FloatStencil8 => sys::VkFormat::FORMAT_D32_SFLOAT_S8_UINT,
    }
}

/// Get the aspect mask for a depth format.
pub fn depth_aspect_mask(format: DepthFormat) -> sys::ImageAspect {
    if format.has_stencil() {
        sys::ImageAspect::DEPTH | sys::ImageAspect::STENCIL
    } else {
        sys::ImageAspect::DEPTH
    }
}

/// Convert ngpu `BlendFactor` to Vulkan blend factor.
pub const fn blend_factor_to_vk(factor: BlendFactor) -> sys::VkBlendFactor {
    match factor {
        BlendFactor::Zero => sys::VkBlendFactor::BLEND_FACTOR_ZERO,
        BlendFactor::One => sys::VkBlendFactor::BLEND_FACTOR_ONE,
        BlendFactor::SrcColor => sys::VkBlendFactor::BLEND_FACTOR_SRC_COLOR,
        BlendFactor::OneMinusSrcColor => sys::VkBlendFactor::BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
        BlendFactor::SrcAlpha => sys::VkBlendFactor::BLEND_FACTOR_SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => sys::VkBlendFactor::BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstColor => sys::VkBlendFactor::BLEND_FACTOR_DST_COLOR,
        BlendFactor::OneMinusDstColor => sys::VkBlendFactor::BLEND_FACTOR_ONE_MINUS_DST_COLOR,
        BlendFactor::DstAlpha => sys::VkBlendFactor::BLEND_FACTOR_DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => sys::VkBlendFactor::BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
        BlendFactor::SrcAlphaSaturated => sys::VkBlendFactor::BLEND_FACTOR_SRC_ALPHA_SATURATE,
    }
}

/// Convert ngpu `BlendOp` to Vulkan blend op.
pub const fn blend_op_to_vk(op: BlendOp) -> sys::VkBlendOp {
    match op {
        BlendOp::Add => sys::VkBlendOp::BLEND_OP_ADD,
        BlendOp::Subtract => sys::VkBlendOp::BLEND_OP_SUBTRACT,
        BlendOp::ReverseSubtract => sys::VkBlendOp::BLEND_OP_REVERSE_SUBTRACT,
        BlendOp::Min => sys::VkBlendOp::BLEND_OP_MIN,
        BlendOp::Max => sys::VkBlendOp::BLEND_OP_MAX,
    }
}

/// Convert Ngpu `CompareFunction` to Vulkan compare op.
pub const fn compare_to_vk(compare: CompareFunction) -> sys::VkCompareOp {
    match compare {
        CompareFunction::Never => sys::VkCompareOp::COMPARE_OP_NEVER,
        CompareFunction::Less => sys::VkCompareOp::COMPARE_OP_LESS,
        CompareFunction::Equal => sys::VkCompareOp::COMPARE_OP_EQUAL,
        CompareFunction::LessEqual => sys::VkCompareOp::COMPARE_OP_LESS_OR_EQUAL,
        CompareFunction::Greater => sys::VkCompareOp::COMPARE_OP_GREATER,
        CompareFunction::NotEqual => sys::VkCompareOp::COMPARE_OP_NOT_EQUAL,
        CompareFunction::GreaterEqual => sys::VkCompareOp::COMPARE_OP_GREATER_OR_EQUAL,
        CompareFunction::Always => sys::VkCompareOp::COMPARE_OP_ALWAYS,
    }
}

/// Convert Ngpu `AddressMode` to Vulkan sampler address mode.
pub const fn address_mode_to_vk(mode: AddressMode) -> sys::VkSamplerAddressMode {
    match mode {
        AddressMode::ClampToEdge => sys::VkSamplerAddressMode::SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        AddressMode::Repeat => sys::VkSamplerAddressMode::SAMPLER_ADDRESS_MODE_REPEAT,
        AddressMode::MirrorRepeat => {
            sys::VkSamplerAddressMode::SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT
        }
    }
}

/// Convert Ngpu `FilterMode` to Vulkan filter.
pub const fn filter_to_vk(mode: FilterMode) -> sys::VkFilter {
    match mode {
        FilterMode::Nearest => sys::VkFilter::FILTER_NEAREST,
        FilterMode::Linear => sys::VkFilter::FILTER_LINEAR,
    }
}

/// Convert Ngpu `FilterMode` to Vulkan sampler mipmap mode.
pub const fn mipmap_mode_to_vk(mode: FilterMode) -> sys::VkSamplerMipmapMode {
    match mode {
        FilterMode::Nearest => sys::VkSamplerMipmapMode::SAMPLER_MIPMAP_MODE_NEAREST,
        FilterMode::Linear => sys::VkSamplerMipmapMode::SAMPLER_MIPMAP_MODE_LINEAR,
    }
}

/// 単一ミップ・単一レイヤの 2D 画像ビューを生成する。`label` はエラー文言用。
pub(super) fn create_view_2d(
    device: &sys::Device,
    image: sys::Image,
    format: sys::VkFormat,
    aspect_mask: sys::ImageAspect,
    label: &str,
) -> anyhow::Result<sys::ImageView> {
    create_view_2d_mips(device, image, format, aspect_mask, (0, 1), label)
}

/// 2D ビューを生成する。`(base_mip_level, level_count)` が覆うミップ範囲。
pub(super) fn create_view_2d_mips(
    device: &sys::Device,
    image: sys::Image,
    format: sys::VkFormat,
    aspect_mask: sys::ImageAspect,
    (base_mip_level, level_count): (u32, u32),
    label: &str,
) -> anyhow::Result<sys::ImageView> {
    use anyhow::Context as _;
    let view_info = sys::vk_struct!(sys::VkImageViewCreateInfo {
        image: image.raw(),
        viewType: sys::VkImageViewType::IMAGE_VIEW_TYPE_2D,
        format: format,
        subresourceRange: sys::VkImageSubresourceRange {
            aspectMask: aspect_mask.bits(),
            baseMipLevel: base_mip_level,
            levelCount: level_count,
            baseArrayLayer: 0,
            layerCount: 1
        }
    });
    unsafe { device.create_image_view(&view_info) }
        .with_context(|| format!("Failed to create {label} view"))
}

pub(super) const fn samples_to_vk(samples: crate::types::SampleCount) -> sys::SampleCount {
    match samples {
        crate::types::SampleCount::X1 => sys::SampleCount::TYPE_1,
        crate::types::SampleCount::X2 => sys::SampleCount::TYPE_2,
        crate::types::SampleCount::X4 => sys::SampleCount::TYPE_4,
        crate::types::SampleCount::X8 => sys::SampleCount::TYPE_8,
    }
}

/// Logs a failed Vulkan command from a recording path that cannot propagate errors.
pub fn log_failed<T>(result: sys::Result<T>, command: &'static str) {
    if let Err(error) = result {
        tracing::error!(?error, command, "Vulkan command failed");
    }
}
