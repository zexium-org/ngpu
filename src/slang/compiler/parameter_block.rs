use super::{
    CStr, FieldLayout, ParameterBlockLayout, ResourceKind, SlangBindingType, SlangCompiler,
    SlangParameterCategory, SlangReflectionParameter, SlangReflectionTypeLayout, SlangTypeKind,
};

impl SlangCompiler {
    /// Extract layout information for a `ParameterBlock`.
    pub(super) fn extract_parameter_block_layout(
        &self,
        param: *mut SlangReflectionParameter,
        type_layout: *mut SlangReflectionTypeLayout,
        name: &str,
    ) -> ParameterBlockLayout {
        // Get size, alignment, and fields from the element type
        // Note: Slang returns slot counts, not byte sizes. Each slot = 8 bytes.
        const SLOT_SIZE_BYTES: usize = 8;
        // Get binding information
        let binding_slot =
            unsafe { (self.library.reflection_parameter_get_binding_index)(param) }.cast_unsigned();
        let binding_space =
            unsafe { (self.library.reflection_parameter_get_binding_space)(param) }.cast_unsigned();

        // Get the element type layout (the T in ParameterBlock<T>)
        let element_type_layout =
            unsafe { (self.library.reflection_type_layout_get_element_type_layout)(type_layout) };

        let (mut size, alignment, fields) = if element_type_layout.is_null() {
            // Fallback: use the type_layout directly
            let size = unsafe {
                (self.library.reflection_type_layout_get_size)(
                    type_layout,
                    SlangParameterCategory::Uniform as i32,
                )
            };
            let alignment = unsafe {
                (self.library.reflection_type_layout_get_alignment)(
                    type_layout,
                    SlangParameterCategory::Uniform as i32,
                )
            };
            (size, alignment, Vec::new())
        } else {
            // Try MetalArgumentBufferElement first (for argument buffers with resources)
            let size_slots = unsafe {
                (self.library.reflection_type_layout_get_size)(
                    element_type_layout,
                    SlangParameterCategory::MetalArgumentBufferElement as i32,
                )
            };
            let alignment = unsafe {
                (self.library.reflection_type_layout_get_alignment)(
                    element_type_layout,
                    SlangParameterCategory::MetalArgumentBufferElement as i32,
                )
            };
            let fields = self.extract_struct_fields(element_type_layout);
            // Convert slots to bytes
            let size = size_slots * SLOT_SIZE_BYTES;
            (size, alignment, fields)
        };

        // If size is still 0, calculate from fields (each resource pointer is 8 bytes)
        if size == 0 && !fields.is_empty() {
            size = fields.iter().map(|f| f.offset + f.size).max().unwrap_or(0);
        }

        // Alignment from Slang reflection is also in slots, convert to bytes
        // For Metal argument buffers, minimum alignment is 8 bytes (pointer size)
        let alignment_bytes = if alignment > 0 {
            alignment * SLOT_SIZE_BYTES
        } else {
            SLOT_SIZE_BYTES // Default to 8-byte alignment
        };

        ParameterBlockLayout {
            name: name.to_string(),
            binding_slot,
            binding_space,
            size,
            alignment: alignment_bytes,
            fields,
        }
    }

    /// Extract field layouts from a struct type (used for `ParameterBlock` element types).
    pub(super) fn extract_struct_fields(
        &self,
        type_layout: *mut SlangReflectionTypeLayout,
    ) -> Vec<FieldLayout> {
        let mut fields = Vec::new();

        let field_count =
            unsafe { (self.library.reflection_type_layout_get_field_count)(type_layout) };

        for i in 0..field_count {
            // Convert slot counts to byte offsets/sizes (each slot = 8 bytes = GPU pointer)
            const SLOT_SIZE_BYTES: usize = 8;
            let field_var =
                unsafe { (self.library.reflection_type_layout_get_field_by_index)(type_layout, i) };
            if field_var.is_null() {
                continue;
            }

            // Get field name (variable layout -> variable -> name)
            let variable =
                unsafe { (self.library.reflection_variable_layout_get_variable)(field_var) };
            let name = if variable.is_null() {
                format!("field_{i}")
            } else {
                let name_ptr = unsafe { (self.library.reflection_variable_get_name)(variable) };
                if name_ptr.is_null() {
                    format!("field_{i}")
                } else {
                    unsafe { CStr::from_ptr(name_ptr) }
                        .to_string_lossy()
                        .into_owned()
                }
            };

            // Get field type layout
            let field_type_layout =
                unsafe { (self.library.reflection_variable_layout_get_type_layout)(field_var) };
            if field_type_layout.is_null() {
                continue;
            }

            // Get type name
            let field_type =
                unsafe { (self.library.reflection_type_layout_get_type)(field_type_layout) };
            let type_name = if field_type.is_null() {
                String::new()
            } else {
                let type_name_ptr = unsafe { (self.library.reflection_type_get_name)(field_type) };
                if type_name_ptr.is_null() {
                    String::new()
                } else {
                    unsafe { CStr::from_ptr(type_name_ptr) }
                        .to_string_lossy()
                        .into_owned()
                }
            };

            let resource_kind = self.determine_resource_kind(field_type_layout, &type_name);

            // For Metal argument buffers (ParameterBlock context), try MetalArgumentBufferElement
            // category first. This handles buffers, textures, and other resources correctly.
            // Slang returns SLOT indices, not byte offsets. Each slot is 8 bytes (GPU pointer size).
            let offset_slots = unsafe {
                (self.library.reflection_variable_layout_get_offset)(
                    field_var,
                    SlangParameterCategory::MetalArgumentBufferElement as i32,
                )
            };
            let size_slots = unsafe {
                (self.library.reflection_type_layout_get_size)(
                    field_type_layout,
                    SlangParameterCategory::MetalArgumentBufferElement as i32,
                )
            };

            let offset = offset_slots * SLOT_SIZE_BYTES;
            let size = if size_slots > 0 {
                size_slots * SLOT_SIZE_BYTES
            } else {
                SLOT_SIZE_BYTES
            };

            tracing::trace!(
                "Field {} (index {}): offset_slots={}, size_slots={} -> offset={}, size={}, resource_kind={:?}",
                name,
                i,
                offset_slots,
                size_slots,
                offset,
                size,
                resource_kind
            );

            fields.push(FieldLayout {
                name,
                offset,
                size,
                resource_kind,
                type_name,
            });
        }

        fields
    }

    /// Determine the resource kind from a type layout.
    pub(super) fn determine_resource_kind(
        &self,
        type_layout: *mut SlangReflectionTypeLayout,
        type_name: &str,
    ) -> ResourceKind {
        let type_ptr = unsafe { (self.library.reflection_type_layout_get_type)(type_layout) };
        if type_ptr.is_null() {
            return ResourceKind::Other;
        }

        let type_kind = unsafe { (self.library.reflection_type_get_kind)(type_ptr) };
        let binding_type =
            unsafe { (self.library.reflection_type_layout_get_binding_type)(type_layout) };

        tracing::trace!(
            "determine_resource_kind: type_kind={}, binding_type={}, type_name={}",
            type_kind,
            binding_type,
            type_name
        );

        let kind = match type_kind {
            k if k == SlangTypeKind::SamplerState as i32 => ResourceKind::Sampler,
            k if k == SlangTypeKind::ConstantBuffer as i32 => ResourceKind::ConstantBuffer,
            k if k == SlangTypeKind::ParameterBlock as i32 => ResourceKind::ParameterBlock,
            k if k == SlangTypeKind::Resource as i32 => match binding_type {
                b if b == SlangBindingType::Texture as i32 => ResourceKind::Texture,
                b if b == SlangBindingType::MutableTexture as i32 => ResourceKind::MutableTexture,
                b if b == SlangBindingType::TypedBuffer as i32 => ResourceKind::Buffer,
                b if b == SlangBindingType::MutableTypedBuffer as i32 => {
                    ResourceKind::MutableBuffer
                }
                b if b == SlangBindingType::RawBuffer as i32 => ResourceKind::Buffer,
                b if b == SlangBindingType::MutableRawBuffer as i32 => ResourceKind::MutableBuffer,
                b if b == SlangBindingType::RayTracingAccelerationStructure as i32 => {
                    ResourceKind::AccelerationStructure
                }
                _ => ResourceKind::Other,
            },
            k if k == SlangTypeKind::ShaderStorageBuffer as i32 => ResourceKind::MutableBuffer,
            _ => match binding_type {
                b if b == SlangBindingType::TypedBuffer as i32 => ResourceKind::Buffer,
                b if b == SlangBindingType::MutableTypedBuffer as i32 => {
                    ResourceKind::MutableBuffer
                }
                b if b == SlangBindingType::RawBuffer as i32 => ResourceKind::Buffer,
                b if b == SlangBindingType::MutableRawBuffer as i32 => ResourceKind::MutableBuffer,
                b if b == SlangBindingType::Texture as i32 => ResourceKind::Texture,
                b if b == SlangBindingType::MutableTexture as i32 => ResourceKind::MutableTexture,
                b if b == SlangBindingType::Sampler as i32 => ResourceKind::Sampler,
                b if b == SlangBindingType::ConstantBuffer as i32 => ResourceKind::ConstantBuffer,
                b if b == SlangBindingType::RayTracingAccelerationStructure as i32 => {
                    ResourceKind::AccelerationStructure
                }
                _ => ResourceKind::Other,
            },
        };
        if kind == ResourceKind::Other && type_name.contains("AccelerationStructure<'static>") {
            ResourceKind::AccelerationStructure
        } else {
            kind
        }
    }
}
