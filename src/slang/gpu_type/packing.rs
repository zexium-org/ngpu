use super::field::{GpuFieldType, GpuType, PackedGpuField, PackedGpuLayout};
use crate::checked::{CheckedSpan, sat_u32};
use crate::error::Result;
use crate::types::{VertexAttribute, VertexBufferLayout};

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
}
