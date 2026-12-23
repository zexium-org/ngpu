//! Rust-authored GPU types lowered to generated Slang structs.
//!
//! Host `#[repr(C)]` structs keep logical fields only. Ngpu packs them into the
//! Slang structured-buffer ABI (16-byte no-straddle) at upload and when emitting
//! `__ngpu_padN` fields.
//!
//! Three-component vectors are emitted as three scalars plus a Slang `property`
//! (`v.pos` still type-checks as `float3`). A native `float3` field is 16 bytes
//! in Metal structured buffers, which would desync the packer from reflection.

use crate::checked::{CheckedSpan, sat_u32};
use crate::error::Result;
use crate::types::{VertexAttribute, VertexBufferLayout, VertexFormat};
use std::fmt::Write as _;

/// Portable field types supported by [`GpuType`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuFieldType {
    F32,
    U32,
    I32,
    F32x2,
    F32x3,
    F32x4,
    U32x2,
    U32x3,
    U32x4,
    I32x2,
    I32x3,
    I32x4,
    F32x2x2,
    F32x3x3,
    F32x4x4,
}

impl GpuFieldType {
    #[must_use]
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

    const fn vec3_scalar_slang_name(self) -> Option<&'static str> {
        match self {
            Self::F32x3 => Some("float"),
            Self::U32x3 => Some("uint"),
            Self::I32x3 => Some("int"),
            _ => None,
        }
    }

    fn vertex_format(self) -> Result<VertexFormat> {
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
    pub name: &'a str,
    pub offset: usize,
    pub size: usize,
    pub ty: GpuFieldType,
}

/// Host type metadata. Storage offsets are computed by [`GpuType::packed`].
#[derive(Debug, Clone, Copy)]
pub struct GpuType<'a> {
    pub type_name: &'a str,
    pub rust_size: usize,
    pub fields: &'a [GpuField<'a>],
}

/// One logical field after structured-buffer packing.
#[derive(Debug, Clone, Copy)]
pub struct PackedGpuField {
    pub host_offset: usize,
    pub storage_offset: usize,
    pub size: usize,
}

/// Structured-buffer ABI for a [`GpuType`].
#[derive(Debug, Clone)]
pub struct PackedGpuLayout {
    pub stride: usize,
    pub fields: Vec<PackedGpuField>,
}

/// Generated declaration and matching reflection check.
#[derive(Debug)]
pub struct GeneratedGpuType {
    pub source: String,
    pub check: super::OwnedLayoutCheck,
}

const fn align_up(value: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (value + align - 1) & !(align - 1)
}

const fn place_storage_field(cursor: usize, size: usize, align: usize) -> usize {
    let mut offset = align_up(cursor, align);
    if size > 0 && size <= 16 && offset / 16 != (offset + size - 1) / 16 {
        offset = align_up(offset, 16);
    }
    offset
}

impl GpuType<'_> {
    /// Slang structured-buffer layout for this type (independent of host padding).
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn packed(&self) -> Result<PackedGpuLayout> {
        if self.type_name.is_empty() {
            return Err(crate::error::NgpuError::Validation(
                "GpuType name cannot be empty".to_string(),
            ));
        }
        let mut fields = Vec::with_capacity(self.fields.len());
        let mut cursor = 0usize;
        let mut struct_align = 4usize;
        for field in self.fields {
            if field.name.starts_with("__ngpu_pad") {
                return Err(crate::error::NgpuError::Validation(format!(
                    "GpuType `{}` field `{}` uses reserved prefix `__ngpu_pad`",
                    self.type_name, field.name
                )));
            }
            let expected = field.ty.size();
            if field.size != expected {
                return Err(crate::error::NgpuError::Validation(format!(
                    "GpuType `{}` field `{}` is {} bytes but `{}` requires {}",
                    self.type_name,
                    field.name,
                    field.size,
                    field.ty.slang_name(),
                    expected
                )));
            }
            if field.offset + field.size > self.rust_size {
                return Err(crate::error::NgpuError::Validation(format!(
                    "GpuType `{}` field `{}` extends past host size {}",
                    self.type_name, field.name, self.rust_size
                )));
            }
            let storage_offset = place_storage_field(cursor, field.size, field.ty.align());
            // Struct alignment is the maximum member alignment, and the array
            // stride rounds up to it: a float2 member (align 8) makes
            // `float2 + uint * 5` stride 32, not the 28-byte field extent.
            // std430 SPIR-V ArrayStride and MSL struct layout both require
            // this; the generated tail padding then forces the same stride
            // on DX12, so one host stride serves every backend.
            struct_align = struct_align.max(field.ty.align());
            // SPIR-V structured buffers give 3-vectors 16-byte *struct* alignment, so
            // ArrayStride is rounded to 16 even when the last field ends at 4-byte granularity
            // (e.g. float3+…+uint at 60 → 64). Vulkan SSBOs use that ArrayStride; DX12 SRVs
            // that follow `gpu_element_stride` must match.
            if matches!(
                field.ty,
                GpuFieldType::F32x3 | GpuFieldType::U32x3 | GpuFieldType::I32x3
            ) {
                struct_align = struct_align.max(16);
            }
            fields.push(PackedGpuField {
                host_offset: field.offset,
                storage_offset,
                size: field.size,
            });
            cursor = storage_offset + field.size;
        }
        Ok(PackedGpuLayout {
            stride: align_up(cursor, struct_align),
            fields,
        })
    }

    /// Byte stride of one element in a structured buffer / vertex buffer.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn storage_stride(&self) -> Result<usize> {
        Ok(self.packed()?.stride)
    }

    /// True when host `repr(C)` already matches the storage ABI (no pack copy needed).
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn storage_matches_host(&self) -> Result<bool> {
        let packed = self.packed()?;
        if packed.stride != self.rust_size {
            return Ok(false);
        }
        Ok(self
            .fields
            .iter()
            .zip(packed.fields.iter())
            .all(|(field, packed_field)| field.offset == packed_field.storage_offset))
    }

    /// Pack host bytes (`n * rust_size`) into storage (`n * storage_stride`).
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn encode_bytes(&self, host_bytes: &[u8]) -> Result<Vec<u8>> {
        if !host_bytes.len().is_multiple_of(self.rust_size) {
            return Err(crate::error::NgpuError::Validation(format!(
                "GpuType `{}` host blob length {} is not a multiple of {}",
                self.type_name,
                host_bytes.len(),
                self.rust_size
            )));
        }
        let packed = self.packed()?;
        let count = host_bytes.len().checked_div(self.rust_size).unwrap_or(0);
        let mut out = vec![0u8; count * packed.stride];
        for i in 0..count {
            let src = host_bytes
                .span(i * self.rust_size..)
                .map_err(crate::error::NgpuError::from_backend)?;
            let dst_base = i * packed.stride;
            for field in &packed.fields {
                let src_range = field.host_offset..field.host_offset + field.size;
                let dst_range =
                    dst_base + field.storage_offset..dst_base + field.storage_offset + field.size;
                out.span_mut(dst_range)
                    .map_err(crate::error::NgpuError::from_backend)?
                    .copy_from_slice(
                        src.span(src_range)
                            .map_err(crate::error::NgpuError::from_backend)?,
                    );
            }
        }
        Ok(out)
    }

    /// Pack a typed host slice into storage bytes.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn encode_pod_slice<T: bytemuck::Pod>(&self, items: &[T]) -> Result<Vec<u8>> {
        if std::mem::size_of::<T>() != self.rust_size {
            return Err(crate::error::NgpuError::Validation(format!(
                "GpuType `{}` host size {} does not match `size_of` {}",
                self.type_name,
                self.rust_size,
                std::mem::size_of::<T>()
            )));
        }
        if self.storage_matches_host()? {
            return Ok(bytemuck::cast_slice(items).to_vec());
        }
        self.encode_bytes(bytemuck::cast_slice(items))
    }

    /// Raster IA layout using storage offsets (padding never consumes a semantic slot).
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn vertex_buffer_layout(&self) -> Result<VertexBufferLayout> {
        let packed = self.packed()?;
        let mut attributes = Vec::with_capacity(self.fields.len());
        for (index, (field, packed_field)) in
            self.fields.iter().zip(packed.fields.iter()).enumerate()
        {
            attributes.push(VertexAttribute {
                location: sat_u32(index),
                format: field.ty.vertex_format()?,
                offset: sat_u32(packed_field.storage_offset),
            });
        }
        Ok(VertexBufferLayout {
            stride: sat_u32(packed.stride),
            attributes,
        })
    }

    /// Slang `struct` declaration for this type, including synthetic padding fields.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn to_slang_source(&self) -> Result<String> {
        Ok(self.generate()?.source)
    }

    /// Emit a Slang struct whose explicit padding reproduces the storage ABI.
    pub(crate) fn generate(&self) -> Result<GeneratedGpuType> {
        let packed = self.packed()?;
        let mut source = format!(
            "// generated by ngpu from Rust `{}`\nstruct {} {{\n",
            self.type_name, self.type_name
        );
        let mut properties = String::new();
        let mut reflected_fields = Vec::new();
        let mut cursor = 0usize;
        let mut pad_index = 0usize;

        for (field, packed_field) in self.fields.iter().zip(packed.fields.iter()) {
            emit_padding(
                &mut source,
                &mut reflected_fields,
                cursor,
                packed_field.storage_offset - cursor,
                &mut pad_index,
                self.type_name,
            )?;
            if let Some(scalar) = field.ty.vec3_scalar_slang_name() {
                let bx = format!("__ngpu_c3_{}_x", field.name);
                let by = format!("__ngpu_c3_{}_y", field.name);
                let bz = format!("__ngpu_c3_{}_z", field.name);
                let _ = writeln!(source, "    {scalar} {bx};");
                let _ = writeln!(source, "    {scalar} {by};");
                let _ = writeln!(source, "    {scalar} {bz};");
                reflected_fields.push((bx.clone(), packed_field.storage_offset, 4));
                reflected_fields.push((by.clone(), packed_field.storage_offset + 4, 4));
                reflected_fields.push((bz.clone(), packed_field.storage_offset + 8, 4));
                let vec_ty = field.ty.slang_name();
                let _ = write!(
                    properties,
                    "    property {name} : {vec_ty} {{\n\
                         get {{ return {vec_ty}({bx}, {by}, {bz}); }}\n\
                         set(newValue) {{ {bx} = newValue.x; {by} = newValue.y; {bz} = newValue.z; }}\n\
                     }}\n",
                    name = field.name
                );
            } else {
                let _ = writeln!(source, "    {} {};", field.ty.slang_name(), field.name);
                reflected_fields.push((
                    field.name.to_string(),
                    packed_field.storage_offset,
                    packed_field.size,
                ));
            }
            cursor = packed_field.storage_offset + packed_field.size;
        }
        emit_padding(
            &mut source,
            &mut reflected_fields,
            cursor,
            packed.stride - cursor,
            &mut pad_index,
            self.type_name,
        )?;
        source.push_str(&properties);
        source.push_str("};\n");

        Ok(GeneratedGpuType {
            source,
            check: super::OwnedLayoutCheck {
                type_name: self.type_name.to_string(),
                rust_size: packed.stride,
                rust_fields: reflected_fields,
            },
        })
    }
}

fn emit_padding(
    source: &mut String,
    reflected_fields: &mut Vec<(String, usize, usize)>,
    start: usize,
    byte_count: usize,
    pad_index: &mut usize,
    type_name: &str,
) -> Result<()> {
    if byte_count == 0 {
        return Ok(());
    }
    if !byte_count.is_multiple_of(4) {
        return Err(crate::error::NgpuError::Validation(format!(
            "GpuType `{type_name}` has an unrepresentable {byte_count}-byte padding gap at offset {start}; \
             generated Slang padding currently requires 4-byte granularity"
        )));
    }
    for word in 0..(byte_count / 4) {
        let name = format!("__ngpu_pad{}", *pad_index);
        let offset = start + word * 4;
        let _ = writeln!(source, "    uint {name};");
        reflected_fields.push((name, offset, 4));
        *pad_index += 1;
    }
    Ok(())
}

/// Host field type with a portable GPU representation.
///
/// Implemented for `f32`, `u32`, `i32`, `[T; 2..=4]` of those, and square `[[f32; N]; N]`.
pub trait GpuFieldKind: bytemuck::Pod {
    /// Matching [`GpuFieldType`].
    const FIELD_TYPE: GpuFieldType;
}

macro_rules! impl_gpu_field_kind {
    ($($ty:ty => $variant:ident),+ $(,)?) => {
        $(impl GpuFieldKind for $ty {
            const FIELD_TYPE: GpuFieldType = GpuFieldType::$variant;
        })+
    };
}

impl_gpu_field_kind!(
    f32 => F32, u32 => U32, i32 => I32,
    [f32; 2] => F32x2, [f32; 3] => F32x3, [f32; 4] => F32x4,
    [u32; 2] => U32x2, [u32; 3] => U32x3, [u32; 4] => U32x4,
    [i32; 2] => I32x2, [i32; 3] => I32x3, [i32; 4] => I32x4,
    [[f32; 2]; 2] => F32x2x2, [[f32; 3]; 3] => F32x3x3, [[f32; 4]; 4] => F32x4x4,
);

/// Whether `name` uses the prefix reserved for generated Slang padding.
#[doc(hidden)]
#[must_use]
pub const fn has_reserved_field_prefix(name: &str) -> bool {
    const PREFIX: &[u8] = b"__ngpu_pad";
    let (mut bytes, mut prefix) = (name.as_bytes(), PREFIX);
    while let [expected, prefix_tail @ ..] = prefix {
        match bytes {
            [byte, bytes_tail @ ..] if *byte == *expected => {
                bytes = bytes_tail;
                prefix = prefix_tail;
            }
            _ => return false,
        }
    }
    true
}

/// Declare a `#[repr(C)]` host struct with GPU metadata.
///
/// Supplies `repr(C)`, `Clone`, `Copy`, `Pod`, `Zeroable`, `Self::GPU_TYPE`, and
/// [`StructuredBufferElement`](crate::api::StructuredBufferElement). Fields use the types of
/// [`GpuFieldKind`]; the host layout must have no padding.
///
/// ```rust,ignore
/// ngpu::gpu_struct! {
///     struct Uniforms {
///         width: u32,
///         height: u32,
///         time: f32,
///     }
/// }
/// ```
#[macro_export]
macro_rules! gpu_struct {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $($(#[$fmeta:meta])* $fvis:vis $field:ident : $ty:ty),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[repr(C)]
        #[derive(Clone, Copy)]
        $vis struct $name {
            $($(#[$fmeta])* $fvis $field: $ty),*
        }

        const _: () = {
            ::core::assert!(
                ::core::mem::size_of::<$name>() == 0 $(+ ::core::mem::size_of::<$ty>())*,
                "gpu_struct host layout has padding; use only 4-byte-aligned fields"
            );
            $(::core::assert!(
                !$crate::api::slang::has_reserved_field_prefix(::core::stringify!($field)),
                "field names beginning with `__ngpu_pad` are reserved"
            );)*
        };

        unsafe impl $crate::__private::Zeroable for $name {}
        unsafe impl $crate::__private::Pod for $name {}

        impl $name {
            /// Rust-authored GPU type descriptor used to generate the matching Slang struct.
            pub const GPU_TYPE: $crate::api::GpuType<'static> = $crate::api::GpuType {
                type_name: ::core::stringify!($name),
                rust_size: ::core::mem::size_of::<$name>(),
                fields: &[$($crate::api::GpuField {
                    name: ::core::stringify!($field),
                    offset: ::core::mem::offset_of!($name, $field),
                    size: ::core::mem::size_of::<$ty>(),
                    ty: <$ty as $crate::api::GpuFieldKind>::FIELD_TYPE,
                }),*],
            };
        }

        impl $crate::api::StructuredBufferElement for $name {
            fn gpu_element_stride() -> usize {
                $name::GPU_TYPE.storage_stride().expect("GpuType storage stride")
            }

            fn gpu_encode_slice(items: &[Self]) -> ::std::borrow::Cow<'_, [u8]> {
                if items.is_empty() {
                    return ::std::borrow::Cow::Borrowed(&[]);
                }
                match $name::GPU_TYPE.encode_pod_slice(items) {
                    Ok(bytes) => ::std::borrow::Cow::Owned(bytes),
                    Err(err) => panic!("{err}"),
                }
            }
        }
    };
}

/// Define `Self::LAYOUT_CHECK` for an existing `#[repr(C)]` struct.
///
/// ```rust,ignore
/// ngpu::layout_check!(SceneUniforms { projection: [[f32; 4]; 4], time: f32 });
/// ```
#[macro_export]
macro_rules! layout_check {
    ($name:ident { $($field:ident : $ty:ty),* $(,)? }) => {
        impl $name {
            /// Struct layout descriptor for Slang reflection validation.
            pub const LAYOUT_CHECK: $crate::api::LayoutCheck<'static> = $crate::api::LayoutCheck {
                type_name: ::core::stringify!($name),
                rust_size: ::core::mem::size_of::<$name>(),
                rust_fields: &[$((
                    ::core::stringify!($field),
                    ::core::mem::offset_of!($name, $field),
                    ::core::mem::size_of::<$ty>(),
                )),*],
            };
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packer_inserts_float3_then_float2_gap() {
        let fields = [
            GpuField {
                name: "position",
                offset: 0,
                size: 12,
                ty: GpuFieldType::F32x3,
            },
            GpuField {
                name: "uv",
                offset: 12,
                size: 8,
                ty: GpuFieldType::F32x2,
            },
        ];
        let packed = GpuType {
            type_name: "Vertex",
            rust_size: 20,
            fields: &fields,
        }
        .packed()
        .unwrap();
        assert_eq!(packed.fields[1].storage_offset, 16);
        assert_eq!(packed.stride, 32);
    }

    #[test]
    fn generated_struct_inserts_internal_and_tail_padding() {
        let fields = [
            GpuField {
                name: "position",
                offset: 0,
                size: 12,
                ty: GpuFieldType::F32x3,
            },
            GpuField {
                name: "uv",
                offset: 12,
                size: 8,
                ty: GpuFieldType::F32x2,
            },
        ];
        let generated = GpuType {
            type_name: "Vertex",
            rust_size: 20,
            fields: &fields,
        }
        .generate()
        .unwrap();

        assert!(generated.source.contains("__ngpu_c3_position_x;"));
        assert!(generated.source.contains("property position : float3"));
        assert!(generated.source.contains("uint __ngpu_pad0;"));
        assert!(generated.source.contains("float2 uv;"));
        assert_eq!(
            generated.check.rust_fields,
            vec![
                ("__ngpu_c3_position_x".into(), 0, 4),
                ("__ngpu_c3_position_y".into(), 4, 4),
                ("__ngpu_c3_position_z".into(), 8, 4),
                ("__ngpu_pad0".into(), 12, 4),
                ("uv".into(), 16, 8),
                ("__ngpu_pad1".into(), 24, 4),
                ("__ngpu_pad2".into(), 28, 4),
            ]
        );
        assert_eq!(generated.check.rust_size, 32);
    }

    #[test]
    fn generated_struct_rejects_reserved_field_names() {
        let fields = [GpuField {
            name: "__ngpu_pad7",
            offset: 0,
            size: 4,
            ty: GpuFieldType::U32,
        }];
        let err = GpuType {
            type_name: "Bad",
            rust_size: 4,
            fields: &fields,
        }
        .generate()
        .unwrap_err()
        .to_string();
        assert!(err.contains("reserved prefix"), "{err}");
    }

    #[test]
    fn scalar_triple_needs_no_author_padding() {
        crate::gpu_struct! {
                    struct Uniforms {
                    width: u32,
                    height: u32,
                    time: f32,
        }
                }

        assert_eq!(std::mem::size_of::<Uniforms>(), 12);
        assert_eq!(Uniforms::GPU_TYPE.storage_stride().unwrap(), 12);
        assert!(Uniforms::GPU_TYPE.storage_matches_host().unwrap());
        let generated = Uniforms::GPU_TYPE.generate().unwrap();
        assert!(
            !generated.source.contains("__ngpu_pad"),
            "scalar triple must not inject pad fields:\n{}",
            generated.source
        );
        assert!(
            !generated.source.contains("_padding"),
            "author padding must not appear:\n{}",
            generated.source
        );
        let host = Uniforms {
            width: 8,
            height: 4,
            time: 1.5,
        };
        let bytes = Uniforms::GPU_TYPE.encode_pod_slice(&[host]).unwrap();
        assert_eq!(bytes.len(), 12);
        assert_eq!(&bytes[..], bytemuck::bytes_of(&host));
    }

    #[test]
    fn gpu_attr_supplies_pod_without_direct_bytemuck_derive() {
        crate::gpu_struct! {
            struct Uniforms {
                width: u32,
                height: u32,
                time: f32,
            }
        }

        fn assert_pod<T: crate::__private::Pod>() {}
        assert_pod::<Uniforms>();
        assert_eq!(std::mem::size_of::<Uniforms>(), 12);
        assert_eq!(Uniforms::GPU_TYPE.storage_stride().unwrap(), 12);
        let host = Uniforms {
            width: 8,
            height: 4,
            time: 1.5,
        };
        let bytes = Uniforms::GPU_TYPE.encode_pod_slice(&[host]).unwrap();
        assert_eq!(bytes.len(), 12);
        assert_eq!(&bytes[..], bytemuck::bytes_of(&host));
    }

    #[test]
    fn encode_copies_logical_fields_into_storage_gaps() {
        crate::gpu_struct! {
                    struct TightVertex {
                    position: [f32; 3],
                    uv: [f32; 2],
        }
                }

        let host = TightVertex {
            position: [1.0, 2.0, 3.0],
            uv: [4.0, 5.0],
        };
        let bytes = TightVertex::GPU_TYPE.encode_pod_slice(&[host]).unwrap();
        assert_eq!(bytes.len(), 32);
        let pos: [f32; 3] = bytemuck::pod_read_unaligned(&bytes[0..12]);
        let uv: [f32; 2] = bytemuck::pod_read_unaligned(&bytes[16..24]);
        assert_eq!(pos, [1.0, 2.0, 3.0]);
        assert_eq!(uv, [4.0, 5.0]);
        assert_eq!(&bytes[12..16], &[0, 0, 0, 0]);
        assert_eq!(&bytes[24..32], &[0, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn tight_float3_then_float2_matches_structured_buffer_stride() {
        use crate::slang::{ShaderTarget, SlangCompiler, SlangStage};
        use crate::types::OptimizationLevel;

        crate::gpu_struct! {
                    struct TightVertex {
                    position: [f32; 3],
                    uv: [f32; 2],
                    light: u32,
        }
                }

        let generated = TightVertex::GPU_TYPE.generate().unwrap();
        assert!(
            generated.source.contains("uint __ngpu_pad0;"),
            "packer must insert reserved padding:\n{}",
            generated.source
        );
        let source = format!(
            "{}\nimport ngpu_std;\n\
             [ngpu_compute]\n[numthreads(1, 1, 1)]\n\
             void cs_main(BufRO<TightVertex> input, Scattered<uint> output, ThreadId id) {{\n\
                 TightVertex v = input[id.x];\n\
                 output[id.x] = asuint(v.position.x + v.uv.x) + v.light;\n\
             }}",
            generated.source
        );
        let compiler = SlangCompiler::new().expect("Slang compiler");
        let shader_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("shaders")
            .to_string_lossy()
            .into_owned();

        let result = compiler
            .compile_with_reflection(
                &source,
                ShaderTarget::Spirv,
                &[("cs_main", SlangStage::Compute)],
                &[&shader_path],
                &[("__SPIRV__", "1")],
                &[generated.check],
                OptimizationLevel::None,
            )
            .expect("generated struct must compile and reflect");
        assert_eq!(result.reflection.binding_element_strides[0], Some(32));

        let generated = TightVertex::GPU_TYPE.generate().unwrap();
        let result = compiler
            .compile_with_reflection(
                &source,
                ShaderTarget::Metal,
                &[("cs_main", SlangStage::Compute)],
                &[&shader_path],
                &[("__METAL__", "1")],
                &[generated.check],
                OptimizationLevel::None,
            )
            .expect("generated struct must compile and reflect for Metal");
        assert_eq!(result.reflection.binding_element_strides[0], Some(32));

        #[cfg(windows)]
        {
            let generated = TightVertex::GPU_TYPE.generate().unwrap();
            let result = compiler
                .compile_with_reflection(
                    &source,
                    ShaderTarget::Dxil,
                    &[("cs_main", SlangStage::Compute)],
                    &[&shader_path],
                    &[("__DX12__", "1")],
                    &[generated.check],
                    OptimizationLevel::None,
                )
                .expect("generated struct must compile and reflect for DXIL");
            assert_eq!(result.reflection.binding_element_strides[0], Some(32));
        }
    }

    #[test]
    fn matrix_after_float3_gets_storage_padding() {
        crate::gpu_struct! {
                    struct Camera {
                    origin: [f32; 3],
                    transform: [[f32; 4]; 4],
        }
                }

        let packed = Camera::GPU_TYPE.packed().unwrap();
        assert_eq!(packed.fields[0].storage_offset, 0);
        assert_eq!(packed.fields[1].storage_offset, 16);
        assert_eq!(packed.stride, 80);
        let generated = Camera::GPU_TYPE.generate().unwrap();
        assert!(generated.source.contains("uint __ngpu_pad0;"));
    }

    #[test]
    fn vertex_buffer_layout_uses_storage_offsets_not_host() {
        use crate::buffer::StructuredBufferElement;

        crate::gpu_struct! {
                    struct MeshVertex {
                    pos: [f32; 3],
                    uv: [f32; 2],
                    extra: u32,
        }
                }

        assert_eq!(std::mem::size_of::<MeshVertex>(), 24);
        assert_eq!(MeshVertex::GPU_TYPE.fields[1].offset, 12);
        assert_eq!(MeshVertex::gpu_element_stride(), 32);

        let packed = MeshVertex::GPU_TYPE.packed().unwrap();
        assert_eq!(packed.stride, 32);
        assert_eq!(packed.fields[1].storage_offset, 16);

        let layout = MeshVertex::GPU_TYPE.vertex_buffer_layout().unwrap();
        assert_eq!(layout.stride, 32);
        assert_eq!(
            layout
                .attributes
                .iter()
                .map(|attribute| (attribute.location, attribute.offset))
                .collect::<Vec<_>>(),
            vec![(0, 0), (1, 16), (2, 24)]
        );
    }

    #[test]
    fn doom_static_vertex_spirv_bufro_stride_matches_array_stride() {
        use crate::slang::{ShaderTarget, SlangCompiler, SlangStage};
        use crate::types::OptimizationLevel;

        crate::gpu_struct! {
                    struct StaticVertex {
                    pos: [f32; 3],
                    atlas_uv: [f32; 2],
                    tile_uv: [f32; 2],
                    tile_size: [f32; 2],
                    scroll_rate: f32,
                    row_height: f32,
                    num_frames: u32,
                    light: u32,
                    use_flat_atlas: u32,
        }
                }

        assert_eq!(StaticVertex::GPU_TYPE.storage_stride().unwrap(), 64);
        let generated = StaticVertex::GPU_TYPE.generate().unwrap();
        let source = format!(
            "{}\nimport ngpu_std;\n\
             [ngpu_compute]\n[numthreads(1, 1, 1)]\n\
             void cs_main(BufRO<StaticVertex> verts, Scattered<uint> output, ThreadId id) {{\n\
                 StaticVertex v = verts[id.x];\n\
                 output[id.x] = asuint(v.atlas_uv.x) + v.use_flat_atlas;\n\
             }}",
            generated.source
        );
        let compiler = SlangCompiler::new().expect("Slang compiler");
        let shader_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("shaders")
            .to_string_lossy()
            .into_owned();
        let result = compiler
            .compile_with_reflection(
                &source,
                ShaderTarget::Spirv,
                &[("cs_main", SlangStage::Compute)],
                &[&shader_path],
                &[("__SPIRV__", "1")],
                &[generated.check],
                OptimizationLevel::None,
            )
            .expect("StaticVertex BufRO SPIR-V");
        assert_eq!(
            result.reflection.binding_element_strides[0],
            Some(64),
            "Slang reflection BufRO<StaticVertex> stride"
        );
        let generated = StaticVertex::GPU_TYPE.generate().unwrap();
        compiler
            .compile_with_reflection(
                &source,
                ShaderTarget::Metal,
                &[("cs_main", SlangStage::Compute)],
                &[&shader_path],
                &[("__METAL__", "1")],
                &[generated.check],
                OptimizationLevel::None,
            )
            .expect("StaticVertex BufRO Metal");
        let spirv_strides = spirv_array_strides(&result.shader.data);
        assert!(
            spirv_strides.contains(&64),
            "SPIR-V ArrayStride must include packed 64, got {spirv_strides:?}"
        );
    }

    #[test]
    fn float2_member_rounds_storage_stride_to_eight() {
        // Regression: contixion's GlyphRaw (float2 + uint * 5, 28 host bytes).
        // std430 rounds the SPIR-V ArrayStride of a struct containing a
        // float2 up to a multiple of 8, so the storage stride is 32; the
        // packer used to report 28 and every glyph after the first shifted.
        crate::gpu_struct! {
            struct GlyphRaw {
                origin: [f32; 2],
                a: u32,
                b: u32,
                c: u32,
                d: u32,
                e: u32,
            }
        }

        assert_eq!(std::mem::size_of::<GlyphRaw>(), 28);
        assert_eq!(GlyphRaw::GPU_TYPE.storage_stride().unwrap(), 32);
        assert!(!GlyphRaw::GPU_TYPE.storage_matches_host().unwrap());

        let generated = GlyphRaw::GPU_TYPE.generate().unwrap();
        assert!(
            generated.source.contains("uint __ngpu_pad0;"),
            "tail padding must force the 32-byte stride on every backend:\n{}",
            generated.source
        );
        assert_eq!(generated.check.rust_size, 32);
        assert_eq!(
            generated.check.rust_fields.last().unwrap(),
            &("__ngpu_pad0".to_string(), 28, 4)
        );

        let glyphs = [
            GlyphRaw {
                origin: [1.0, 2.0],
                a: 3,
                b: 4,
                c: 5,
                d: 6,
                e: 7,
            },
            GlyphRaw {
                origin: [8.0, 9.0],
                a: 10,
                b: 11,
                c: 12,
                d: 13,
                e: 14,
            },
        ];
        let bytes = GlyphRaw::GPU_TYPE.encode_pod_slice(&glyphs).unwrap();
        assert_eq!(bytes.len(), 64);
        assert_eq!(&bytes[28..32], &[0, 0, 0, 0]);
        let second_origin: [f32; 2] = bytemuck::pod_read_unaligned(&bytes[32..40]);
        assert_eq!(second_origin, [8.0, 9.0]);
        let second_e: u32 = bytemuck::pod_read_unaligned(&bytes[56..60]);
        assert_eq!(second_e, 14);
    }

    #[test]
    fn storage_stride_rounds_to_max_member_alignment() {
        use GpuFieldType::{F32, F32x2, F32x2x2, F32x3, F32x4, I32x2, U32, U32x2};

        // (field types, expected storage offsets, expected stride)
        let cases: &[(&[GpuFieldType], &[usize], usize)] = &[
            // Align-8 members round the stride up to a multiple of 8.
            (&[F32x2, U32], &[0, 8], 16),
            (&[U32x2, U32, U32, U32], &[0, 8, 12, 16], 24),
            (&[I32x2, F32x2, U32], &[0, 8, 16], 24),
            // Align-8 member placement inside the struct is unchanged.
            (&[U32, F32x2], &[0, 8], 16),
            // Scalar-only structs keep 4-byte granularity.
            (&[F32, U32, F32], &[0, 4, 8], 12),
            // Align-16 members (and the float3 struct-alignment rule) still
            // round the stride up to a multiple of 16.
            (&[F32x4, U32], &[0, 16], 32),
            (&[F32x2x2, U32], &[0, 16], 32),
            (&[F32x3, U32, U32], &[0, 12, 16], 32),
        ];
        for (types, expected_offsets, expected_stride) in cases {
            let mut host_offset = 0usize;
            let fields: Vec<GpuField<'_>> = types
                .iter()
                .map(|ty| {
                    let field = GpuField {
                        name: "f",
                        offset: host_offset,
                        size: ty.size(),
                        ty: *ty,
                    };
                    host_offset += ty.size();
                    field
                })
                .collect();
            let packed = GpuType {
                type_name: "Case",
                rust_size: host_offset,
                fields: &fields,
            }
            .packed()
            .unwrap();
            let offsets: Vec<usize> = packed
                .fields
                .iter()
                .map(|field| field.storage_offset)
                .collect();
            assert_eq!(&offsets, expected_offsets, "offsets for {types:?}");
            assert_eq!(packed.stride, *expected_stride, "stride for {types:?}");
        }
    }

    #[test]
    fn float2_glyph_stride_matches_backend_array_stride() {
        use crate::slang::{ShaderTarget, SlangCompiler, SlangStage};
        use crate::types::OptimizationLevel;

        crate::gpu_struct! {
            struct GlyphRaw {
                origin: [f32; 2],
                a: u32,
                b: u32,
                c: u32,
                d: u32,
                e: u32,
            }
        }

        assert_eq!(GlyphRaw::GPU_TYPE.storage_stride().unwrap(), 32);
        let generated = GlyphRaw::GPU_TYPE.generate().unwrap();
        let source = format!(
            "{}\nimport ngpu_std;\n\
             [ngpu_compute]\n[numthreads(1, 1, 1)]\n\
             void cs_main(BufRO<GlyphRaw> glyphs, Scattered<uint> output, ThreadId id) {{\n\
                 GlyphRaw g = glyphs[id.x];\n\
                 output[id.x] = asuint(g.origin.x) + g.e;\n\
             }}",
            generated.source
        );
        let compiler = SlangCompiler::new().expect("Slang compiler");
        let shader_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("shaders")
            .to_string_lossy()
            .into_owned();

        let result = compiler
            .compile_with_reflection(
                &source,
                ShaderTarget::Spirv,
                &[("cs_main", SlangStage::Compute)],
                &[&shader_path],
                &[("__SPIRV__", "1")],
                &[generated.check],
                OptimizationLevel::None,
            )
            .expect("GlyphRaw BufRO SPIR-V");
        assert_eq!(result.reflection.binding_element_strides[0], Some(32));
        let spirv_strides = spirv_array_strides(&result.shader.data);
        assert!(
            spirv_strides.contains(&32),
            "SPIR-V ArrayStride must be the packed 32, got {spirv_strides:?}"
        );

        let generated = GlyphRaw::GPU_TYPE.generate().unwrap();
        let result = compiler
            .compile_with_reflection(
                &source,
                ShaderTarget::Metal,
                &[("cs_main", SlangStage::Compute)],
                &[&shader_path],
                &[("__METAL__", "1")],
                &[generated.check],
                OptimizationLevel::None,
            )
            .expect("GlyphRaw BufRO Metal");
        assert_eq!(result.reflection.binding_element_strides[0], Some(32));

        #[cfg(windows)]
        {
            let generated = GlyphRaw::GPU_TYPE.generate().unwrap();
            let result = compiler
                .compile_with_reflection(
                    &source,
                    ShaderTarget::Dxil,
                    &[("cs_main", SlangStage::Compute)],
                    &[&shader_path],
                    &[("__DX12__", "1")],
                    &[generated.check],
                    OptimizationLevel::None,
                )
                .expect("GlyphRaw BufRO DXIL");
            assert_eq!(result.reflection.binding_element_strides[0], Some(32));
        }
    }

    fn spirv_array_strides(spirv: &[u8]) -> Vec<u32> {
        let words: Vec<u32> = spirv
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        if words.first().copied() != Some(0x0723_0203) {
            return Vec::new();
        }
        let mut strides = Vec::new();
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xffff;
            if wc == 0 {
                break;
            }
            // OpDecorate = 71, Decoration ArrayStride = 6
            if op == 71 && wc >= 4 && words.get(i + 2) == Some(&6) {
                strides.push(words[i + 3]);
            }
            i += wc;
        }
        strides
    }
}
