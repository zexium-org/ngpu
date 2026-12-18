//! Metal backend utility functions.
//!
//! Format conversion and helper functions for Metal types.

use crate::types::{
    AddressMode, BlendFactor, BlendOp, CompareFunction, DepthFormat, FilterMode, IndexFormat,
    PrimitiveTopology, TextureFormat, VertexFormat,
};
use ::metal as mtl;
use mtl::{
    MTLBlendFactor, MTLBlendOperation, MTLCompareFunction, MTLIndexType, MTLPixelFormat,
    MTLPrimitiveType, MTLSamplerAddressMode, MTLSamplerMinMagFilter, MTLVertexFormat,
};

/// Convert ngpu `TextureFormat` to Metal `MTLPixelFormat`.
pub const fn format_to_mtl(format: TextureFormat) -> MTLPixelFormat {
    match format {
        TextureFormat::R8Unorm => MTLPixelFormat::R8Unorm,
        TextureFormat::Rg8Unorm => MTLPixelFormat::RG8Unorm,
        TextureFormat::Rgba8UnormSrgb => MTLPixelFormat::RGBA8Unorm_sRGB,
        TextureFormat::Rgba8Unorm => MTLPixelFormat::RGBA8Unorm,
        TextureFormat::Bgra8UnormSrgb => MTLPixelFormat::BGRA8Unorm_sRGB,
        TextureFormat::Bgra8Unorm => MTLPixelFormat::BGRA8Unorm,
        TextureFormat::Rgba16Float => MTLPixelFormat::RGBA16Float,
        TextureFormat::Rgba32Float => MTLPixelFormat::RGBA32Float,
    }
}

/// Convert ngpu `DepthFormat` to Metal `MTLPixelFormat`.
pub const fn depth_format_to_mtl(format: DepthFormat) -> MTLPixelFormat {
    match format {
        DepthFormat::Depth16Unorm => MTLPixelFormat::Depth16Unorm,
        DepthFormat::Depth24Plus => MTLPixelFormat::Depth32Float,
        DepthFormat::Depth24PlusStencil8 => MTLPixelFormat::Depth32Float_Stencil8,
        DepthFormat::Depth32Float => MTLPixelFormat::Depth32Float,
        DepthFormat::Depth32FloatStencil8 => MTLPixelFormat::Depth32Float_Stencil8,
    }
}

/// Convert ngpu `VertexFormat` to Metal `MTLVertexFormat`.
pub const fn vertex_format_to_mtl(format: VertexFormat) -> MTLVertexFormat {
    match format {
        VertexFormat::Float32 => MTLVertexFormat::Float,
        VertexFormat::Float32x2 => MTLVertexFormat::Float2,
        VertexFormat::Float32x3 => MTLVertexFormat::Float3,
        VertexFormat::Float32x4 => MTLVertexFormat::Float4,
        VertexFormat::Uint32 => MTLVertexFormat::UInt,
        VertexFormat::Sint32 => MTLVertexFormat::Int,
        VertexFormat::Uint8x4 => MTLVertexFormat::UChar4,
        VertexFormat::Unorm8x4 => MTLVertexFormat::UChar4Normalized,
    }
}

/// Convert ngpu `PrimitiveTopology` to Metal `MTLPrimitiveType`.
pub const fn topology_to_mtl(topology: PrimitiveTopology) -> MTLPrimitiveType {
    match topology {
        PrimitiveTopology::PointList => MTLPrimitiveType::Point,
        PrimitiveTopology::LineList => MTLPrimitiveType::Line,
        PrimitiveTopology::LineStrip => MTLPrimitiveType::LineStrip,
        PrimitiveTopology::TriangleList => MTLPrimitiveType::Triangle,
        PrimitiveTopology::TriangleStrip => MTLPrimitiveType::TriangleStrip,
    }
}

/// Convert ngpu `IndexFormat` to Metal `MTLIndexType`.
pub const fn index_format_to_mtl(format: IndexFormat) -> MTLIndexType {
    match format {
        IndexFormat::Uint16 => MTLIndexType::UInt16,
        IndexFormat::Uint32 => MTLIndexType::UInt32,
    }
}

/// Convert ngpu `BlendFactor` to Metal `MTLBlendFactor`.
pub const fn blend_factor_to_mtl(factor: BlendFactor) -> MTLBlendFactor {
    match factor {
        BlendFactor::Zero => MTLBlendFactor::Zero,
        BlendFactor::One => MTLBlendFactor::One,
        BlendFactor::SrcColor => MTLBlendFactor::SourceColor,
        BlendFactor::OneMinusSrcColor => MTLBlendFactor::OneMinusSourceColor,
        BlendFactor::SrcAlpha => MTLBlendFactor::SourceAlpha,
        BlendFactor::OneMinusSrcAlpha => MTLBlendFactor::OneMinusSourceAlpha,
        BlendFactor::DstColor => MTLBlendFactor::DestinationColor,
        BlendFactor::OneMinusDstColor => MTLBlendFactor::OneMinusDestinationColor,
        BlendFactor::DstAlpha => MTLBlendFactor::DestinationAlpha,
        BlendFactor::OneMinusDstAlpha => MTLBlendFactor::OneMinusDestinationAlpha,
        BlendFactor::SrcAlphaSaturated => MTLBlendFactor::SourceAlphaSaturated,
    }
}

/// Convert ngpu `BlendOp` to Metal `MTLBlendOperation`.
pub const fn blend_op_to_mtl(op: BlendOp) -> MTLBlendOperation {
    match op {
        BlendOp::Add => MTLBlendOperation::Add,
        BlendOp::Subtract => MTLBlendOperation::Subtract,
        BlendOp::ReverseSubtract => MTLBlendOperation::ReverseSubtract,
        BlendOp::Min => MTLBlendOperation::Min,
        BlendOp::Max => MTLBlendOperation::Max,
    }
}

/// Convert ngpu `CompareFunction` to Metal `MTLCompareFunction`.
pub const fn compare_to_mtl(compare: CompareFunction) -> MTLCompareFunction {
    match compare {
        CompareFunction::Never => MTLCompareFunction::Never,
        CompareFunction::Less => MTLCompareFunction::Less,
        CompareFunction::Equal => MTLCompareFunction::Equal,
        CompareFunction::LessEqual => MTLCompareFunction::LessEqual,
        CompareFunction::Greater => MTLCompareFunction::Greater,
        CompareFunction::NotEqual => MTLCompareFunction::NotEqual,
        CompareFunction::GreaterEqual => MTLCompareFunction::GreaterEqual,
        CompareFunction::Always => MTLCompareFunction::Always,
    }
}

/// Convert ngpu `AddressMode` to Metal `MTLSamplerAddressMode`.
pub const fn address_mode_to_mtl(mode: AddressMode) -> MTLSamplerAddressMode {
    match mode {
        AddressMode::ClampToEdge => MTLSamplerAddressMode::ClampToEdge,
        AddressMode::Repeat => MTLSamplerAddressMode::Repeat,
        AddressMode::MirrorRepeat => MTLSamplerAddressMode::MirrorRepeat,
    }
}

/// Convert ngpu `FilterMode` to Metal `MTLSamplerMinMagFilter`.
pub const fn filter_to_mtl(mode: FilterMode) -> MTLSamplerMinMagFilter {
    match mode {
        FilterMode::Nearest => MTLSamplerMinMagFilter::Nearest,
        FilterMode::Linear => MTLSamplerMinMagFilter::Linear,
    }
}

/// Convert ngpu `FilterMode` to Metal mipmap filter.
pub const fn mipmap_mode_to_mtl(mode: FilterMode) -> mtl::MTLSamplerMipFilter {
    match mode {
        FilterMode::Nearest => mtl::MTLSamplerMipFilter::Nearest,
        FilterMode::Linear => mtl::MTLSamplerMipFilter::Linear,
    }
}
