use bytemuck::{Pod, Zeroable};

use crate::checked::sat_u32;

use super::Color;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// Vertex attribute element format: component count and scalar type as read by the shader.
pub enum VertexFormat {
    /// One 32-bit float.
    Float32,
    /// Two 32-bit floats.
    Float32x2,
    /// Three 32-bit floats.
    Float32x3,
    /// Four 32-bit floats.
    Float32x4,
    /// One 32-bit unsigned integer.
    Uint32,
    /// One 32-bit signed integer.
    Sint32,
    /// Four 8-bit unsigned integers, delivered as integers.
    Uint8x4,
    /// Four 8-bit unsigned-normalized values, delivered as floats in `0.0..=1.0`.
    Unorm8x4,
}

impl VertexFormat {
    #[must_use]
    /// Bytes one attribute of this format occupies in the vertex.
    pub const fn size(&self) -> u32 {
        match self {
            Self::Float32x2 => 8,
            Self::Float32x3 => 12,
            Self::Float32x4 => 16,
            Self::Float32 | Self::Uint32 | Self::Sint32 | Self::Uint8x4 | Self::Unorm8x4 => 4,
        }
    }
}

#[derive(Debug, Clone)]
/// One vertex attribute: shader location, format, and offset within the vertex stride.
pub struct VertexAttribute {
    /// Shader location.
    pub location: u32,
    /// Element format read from the buffer.
    pub format: VertexFormat,
    /// Byte offset in the vertex.
    pub offset: u32,
}

#[derive(Debug, Clone)]
/// Vertex buffer layout: stride plus the attributes fetched per vertex.
pub struct VertexBufferLayout {
    /// Vertex stride in bytes.
    pub stride: u32,
    /// Attributes in fetch order; locations must match the shader inputs.
    pub attributes: Vec<VertexAttribute>,
}

impl VertexBufferLayout {
    /// Empty layout for `SV_VertexID`-only shaders.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            stride: 0,
            attributes: Vec::new(),
        }
    }

    /// Layout from formats; sequential locations, stride `size_of::<T>()`.
    ///
    /// # Panics
    /// Format sizes do not sum to `size_of::<T>()`.
    #[must_use]
    pub fn from_formats<T>(formats: &[VertexFormat]) -> Self {
        let mut offset = 0u32;
        let attributes: Vec<VertexAttribute> = formats
            .iter()
            .enumerate()
            .map(|(i, fmt)| {
                let attr = VertexAttribute {
                    location: sat_u32(i),
                    offset,
                    format: *fmt,
                };
                offset += fmt.size();
                attr
            })
            .collect();
        let expected_stride = sat_u32(std::mem::size_of::<T>());
        assert_eq!(
            offset,
            expected_stride,
            "VertexBufferLayout::from_formats: sum of format sizes ({offset}) != \
             size_of::<{}>() ({expected_stride}). Check field order and padding.",
            std::any::type_name::<T>(),
        );
        Self {
            stride: expected_stride,
            attributes,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
/// How vertices assemble into primitives.
pub enum PrimitiveTopology {
    /// Each vertex is a point.
    PointList,
    /// Every pair of vertices is a separate line segment.
    LineList,
    /// Consecutive vertices form a connected line strip.
    LineStrip,
    #[default]
    /// Every three vertices form a separate triangle.
    TriangleList,
    /// Consecutive vertex triples form a connected triangle strip.
    TriangleStrip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
/// Index buffer element width.
pub enum IndexFormat {
    #[default]
    /// 16-bit indices; at most 65,536 addressable vertices.
    Uint16,
    /// 32-bit indices.
    Uint32,
}

impl IndexFormat {
    #[must_use]
    /// Bytes per index (`2` or `4`).
    pub const fn size(&self) -> u32 {
        match self {
            Self::Uint16 => 2,
            Self::Uint32 => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
/// 2D position + RGBA color vertex, matching the built-in 2D shader inputs.
pub struct Vertex2D {
    /// Position in clip space (`x`, `y`).
    pub position: [f32; 2],
    /// RGBA color, components nominally `0.0..=1.0`.
    pub color: [f32; 4],
}

impl Vertex2D {
    #[must_use]
    /// Vertex at (`x`, `y`) with `color`.
    pub const fn new(x: f32, y: f32, color: Color) -> Self {
        Self {
            position: [x, y],
            color: [color.r, color.g, color.b, color.a],
        }
    }

    #[must_use]
    /// Buffer layout matching this struct's fields in order.
    pub fn layout() -> VertexBufferLayout {
        VertexBufferLayout::from_formats::<Self>(&[
            VertexFormat::Float32x2,
            VertexFormat::Float32x4,
        ])
    }
}

/// 2D position+UV vertex.
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct Vertex2DUv {
    /// Position in clip space (`x`, `y`).
    pub position: [f32; 2],
    /// Texture coordinates (`u`, `v`).
    pub uv: [f32; 2],
}

impl Vertex2DUv {
    #[must_use]
    /// Vertex at (`x`, `y`) sampling at (`u`, `v`).
    pub const fn new(x: f32, y: f32, u: f32, v: f32) -> Self {
        Self {
            position: [x, y],
            uv: [u, v],
        }
    }

    #[must_use]
    /// Buffer layout matching this struct's fields in order.
    pub fn layout() -> VertexBufferLayout {
        VertexBufferLayout::from_formats::<Self>(&[
            VertexFormat::Float32x2,
            VertexFormat::Float32x2,
        ])
    }
}

use crate::buffer::StructuredBufferElement;
// SAFETY: repr(C) vertex layouts matching their Slang structs.
unsafe impl StructuredBufferElement for Vertex2D {}
// SAFETY: repr(C) vertex layouts matching their Slang structs.
unsafe impl StructuredBufferElement for Vertex2DUv {}
