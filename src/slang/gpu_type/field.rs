use crate::error::Result;
use crate::types::VertexFormat;

/// Portable field types supported by [`GpuType`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuFieldType {
    /// `float`
    F32,
    /// `uint`
    U32,
    /// `int`
    I32,
    /// `float2`
    F32x2,
    /// `float3`
    F32x3,
    /// `float4`
    F32x4,
    /// `uint2`
    U32x2,
    /// `uint3`
    U32x3,
    /// `uint4`
    U32x4,
    /// `int2`
    I32x2,
    /// `int3`
    I32x3,
    /// `int4`
    I32x4,
    /// `float2x2`
    F32x2x2,
    /// `float3x3`
    F32x3x3,
    /// `float4x4`
    F32x4x4,
}

impl GpuFieldType {
    #[must_use]
    /// Slang type name of this field type.
    pub const fn slang_name(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::U32 => "uint",
            Self::I32 => "int",
            Self::F32x2 => "float2",
            Self::F32x3 => "float3",
            Self::F32x4 => "float4",
            Self::U32x2 => "uint2",
            Self::U32x3 => "uint3",
            Self::U32x4 => "uint4",
            Self::I32x2 => "int2",
            Self::I32x3 => "int3",
            Self::I32x4 => "int4",
            Self::F32x2x2 => "float2x2",
            Self::F32x3x3 => "float3x3",
            Self::F32x4x4 => "float4x4",
        }
    }

    #[must_use]
    /// Size in bytes.
    pub const fn size(self) -> usize {
        match self {
            Self::F32 | Self::U32 | Self::I32 => 4,
            Self::F32x2 | Self::U32x2 | Self::I32x2 => 8,
            Self::F32x3 | Self::U32x3 | Self::I32x3 => 12,
            Self::F32x4 | Self::U32x4 | Self::I32x4 | Self::F32x2x2 => 16,
            Self::F32x3x3 => 36,
            Self::F32x4x4 => 64,
        }
    }

    /// Structured-buffer member alignment for this type (std430 / MSL / HLSL).
    #[must_use]
    pub const fn align(self) -> usize {
        match self {
            Self::F32 | Self::U32 | Self::I32 | Self::F32x3 | Self::U32x3 | Self::I32x3 => 4,
            Self::F32x2 | Self::U32x2 | Self::I32x2 => 8,
            Self::F32x4
            | Self::U32x4
            | Self::I32x4
            | Self::F32x2x2
            | Self::F32x3x3
            | Self::F32x4x4 => 16,
        }
    }

    pub(super) const fn vec3_scalar_slang_name(self) -> Option<&'static str> {
        match self {
            Self::F32x3 => Some("float"),
            Self::U32x3 => Some("uint"),
            Self::I32x3 => Some("int"),
            _ => None,
        }
    }

    pub(super) fn vertex_format(self) -> Result<VertexFormat> {
        Ok(match self {
            Self::F32 => VertexFormat::Float32,
            Self::F32x2 => VertexFormat::Float32x2,
            Self::F32x3 => VertexFormat::Float32x3,
            Self::F32x4 => VertexFormat::Float32x4,
            Self::U32 => VertexFormat::Uint32,
            Self::I32 => VertexFormat::Sint32,
            _ => {
                return Err(crate::error::NgpuError::Validation(format!(
                    "GpuType field type `{}` cannot be used as a raster vertex attribute",
                    self.slang_name()
                )));
            }
        })
    }
}

/// One logical field in a Rust-authored GPU struct (`offset` is the host `offset_of`).
#[derive(Debug, Clone, Copy)]
pub struct GpuField<'a> {
    /// Field name.
    pub name: &'a str,
    /// Byte offset in the struct.
    pub offset: usize,
    /// Field size in bytes.
    pub size: usize,
    /// Field type.
    pub ty: GpuFieldType,
}

/// Host type metadata. Storage offsets are computed by [`GpuType::packed`].
#[derive(Debug, Clone, Copy)]
pub struct GpuType<'a> {
    /// Slang type name.
    pub type_name: &'a str,
    /// Rust struct size in bytes.
    pub rust_size: usize,
    /// Fields in declaration order.
    pub fields: &'a [GpuField<'a>],
}

/// One logical field after structured-buffer packing.
#[derive(Debug, Clone, Copy)]
pub struct PackedGpuField {
    /// Byte offset in the host struct.
    pub host_offset: usize,
    /// Byte offset in GPU storage layout.
    pub storage_offset: usize,
    /// Field size in bytes.
    pub size: usize,
}

/// Structured-buffer ABI for a [`GpuType`].
#[derive(Debug, Clone)]
pub struct PackedGpuLayout {
    /// Array stride in bytes.
    pub stride: usize,
    /// Packed fields in declaration order.
    pub fields: Vec<PackedGpuField>,
}

/// Generated declaration and matching reflection check.
#[derive(Debug)]
pub struct GeneratedGpuType {
    pub source: String,
    pub check: super::super::OwnedLayoutCheck,
}
