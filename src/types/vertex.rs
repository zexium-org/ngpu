use bytemuck::{Pod, Zeroable};

use crate::checked::sat_u32;

use super::Color;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VertexFormat {
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Uint32,
    Sint32,
    Uint8x4,
    Unorm8x4,
}

impl VertexFormat {
    #[must_use]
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
pub struct VertexAttribute {
    /// Shader location.
    pub location: u32,
    pub format: VertexFormat,
    /// Byte offset in the vertex.
    pub offset: u32,
}

#[derive(Debug, Clone)]
pub struct VertexBufferLayout {
    /// Vertex stride in bytes.
    pub stride: u32,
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
pub enum PrimitiveTopology {
    PointList,
    LineList,
    LineStrip,
    #[default]
    TriangleList,
    TriangleStrip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum IndexFormat {
    #[default]
    Uint16,
    Uint32,
}

impl IndexFormat {
    #[must_use]
    pub const fn size(&self) -> u32 {
        match self {
            Self::Uint16 => 2,
            Self::Uint32 => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceType {
    DiscreteGpu,
    IntegratedGpu,
    Cpu,
    Other,
}

/// Slang optimization level; `None` works around driver bugs.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OptimizationLevel {
    /// No optimization; loads/barriers preserved.
    None,
    #[default]
    Default,
    High,
    /// Maximum optimization; slow to compile.
    Maximal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendType {
    Vulkan,
    Metal,
    Dx12,
}

/// 2D position+color vertex.
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct Vertex2D {
    pub position: [f32; 2],
    pub color: [f32; 4],
}

impl Vertex2D {
    #[must_use]
    pub const fn new(x: f32, y: f32, color: Color) -> Self {
        Self {
            position: [x, y],
            color: [color.r, color.g, color.b, color.a],
        }
    }

    #[must_use]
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
    pub position: [f32; 2],
    pub uv: [f32; 2],
}

impl Vertex2DUv {
    #[must_use]
    pub const fn new(x: f32, y: f32, u: f32, v: f32) -> Self {
        Self {
            position: [x, y],
            uv: [u, v],
        }
    }

    #[must_use]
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
