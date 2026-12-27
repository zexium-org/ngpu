use super::session_desc::{io_type_shape, is_graphics_payload_field, slang_stage_name};
use super::{
    CStr, ShaderReflection, SlangCompileRequest, SlangCompiler, SlangReflection, SlangTypeKind,
    c_char, ngpu_event, ngpu_span, sat_u32,
};

impl SlangCompiler {
    /// Extract reflection data from a compiled request.
    pub(super) fn extract_reflection(&self, request: *mut SlangCompileRequest) -> ShaderReflection {
        let _span = ngpu_span!("slang.reflection.extract").entered();

        let reflection_ptr = unsafe { (self.library.get_reflection)(request) };
        if reflection_ptr.is_null() {
            return ShaderReflection::default();
        }

        let mut parameter_blocks = Vec::new();

        // Get parameter count
        let param_count = unsafe { (self.library.reflection_get_parameter_count)(reflection_ptr) };

        for i in 0..param_count {
            let param =
                unsafe { (self.library.reflection_get_parameter_by_index)(reflection_ptr, i) };
            if param.is_null() {
                continue;
            }

            // Get parameter name (parameter -> variable -> name)
            let variable = unsafe { (self.library.reflection_variable_layout_get_variable)(param) };
            let name = if variable.is_null() {
                format!("param_{i}")
            } else {
                let name_ptr = unsafe { (self.library.reflection_variable_get_name)(variable) };
                if name_ptr.is_null() {
                    format!("param_{i}")
                } else {
                    unsafe { CStr::from_ptr(name_ptr) }
                        .to_string_lossy()
                        .into_owned()
                }
            };

            // Get type layout
            let type_layout = unsafe { (self.library.reflection_parameter_get_type_layout)(param) };
            if type_layout.is_null() {
                continue;
            }

            // Get the type to check if it's a ParameterBlock
            let type_ptr = unsafe { (self.library.reflection_type_layout_get_type)(type_layout) };
            if type_ptr.is_null() {
                continue;
            }

            let type_kind = unsafe { (self.library.reflection_type_get_kind)(type_ptr) };

            // Check if this is a ParameterBlock
            if type_kind == SlangTypeKind::ParameterBlock as i32 {
                let block_layout = self.extract_parameter_block_layout(param, type_layout, &name);
                parameter_blocks.push(block_layout);
            }
        }

        ngpu_event!(
            "slang.reflection.extract",
            parameter_blocks = parameter_blocks.len(),
            total_fields = parameter_blocks
                .iter()
                .map(|pb| pb.fields.len())
                .sum::<usize>()
        );

        ShaderReflection {
            parameter_blocks,
            push_constant_categories: Vec::new(),
            #[cfg(all(feature = "dx12", target_os = "windows"))]
            push_constant_slot_kinds: Vec::new(),
            binding_element_strides: Vec::new(),
            stage_interfaces: self.extract_stage_interfaces(reflection_ptr),
        }
    }

    pub(super) fn extract_stage_interfaces(
        &self,
        reflection_ptr: *mut SlangReflection,
    ) -> Vec<crate::slang::graphics_link::StageInterface> {
        use crate::slang::ffi::{SlangParameterCategory, SlangTypeKind};
        use crate::slang::graphics_link::StageInterface;

        let mut out = Vec::new();
        let ep_count = unsafe { (self.library.reflection_get_entry_point_count)(reflection_ptr) };
        for i in 0..ep_count {
            let ep =
                unsafe { (self.library.reflection_get_entry_point_by_index)(reflection_ptr, i) };
            if ep.is_null() {
                continue;
            }
            let name = unsafe {
                let ptr = (self.library.reflection_entry_point_get_name)(ep);
                if ptr.is_null() {
                    format!("entry_{i}")
                } else {
                    CStr::from_ptr(ptr).to_string_lossy().into_owned()
                }
            };
            let stage_id = unsafe { (self.library.reflection_entry_point_get_stage)(ep) };
            let stage_name = slang_stage_name(stage_id);

            let mut iface = StageInterface {
                stage: stage_name.to_string(),
                entry_name: name,
                vertex_inputs: Vec::new(),
                payload_inputs: Vec::new(),
                payload_outputs: Vec::new(),
                fragment_outputs: Vec::new(),
            };

            let result = unsafe { (self.library.reflection_entry_point_get_result_var_layout)(ep) };
            if !result.is_null() {
                let mut fields = Vec::new();
                self.collect_io_fields(result, "", &mut fields);
                fields.retain(is_graphics_payload_field);
                if stage_name == "fragment" {
                    iface.fragment_outputs = fields;
                } else {
                    iface.payload_outputs = fields;
                }
            }

            let param_count =
                unsafe { (self.library.reflection_entry_point_get_parameter_count)(ep) };
            for p in 0..param_count {
                let param =
                    unsafe { (self.library.reflection_entry_point_get_parameter_by_index)(ep, p) };
                if param.is_null() {
                    continue;
                }
                let type_layout =
                    unsafe { (self.library.reflection_variable_layout_get_type_layout)(param) };
                if type_layout.is_null() {
                    continue;
                }
                let category =
                    unsafe { (self.library.reflection_type_layout_get_category)(type_layout) };
                if category == SlangParameterCategory::Uniform as i32
                    || category == SlangParameterCategory::PushConstantBuffer as i32
                    || category == SlangParameterCategory::ConstantBuffer as i32
                {
                    continue;
                }
                let is_varying = category == SlangParameterCategory::VaryingInput as i32
                    || category == SlangParameterCategory::VaryingOutput as i32
                    || category == SlangParameterCategory::Mixed as i32
                    || category == SlangParameterCategory::MetalPayload as i32;
                let is_meshish = stage_name == "mesh" || stage_name == "amplification";
                if !is_varying && !is_meshish {
                    continue;
                }
                let mut fields = Vec::new();
                self.collect_io_fields(param, "", &mut fields);
                fields.retain(is_graphics_payload_field);
                if fields.is_empty() {
                    continue;
                }
                if category == SlangParameterCategory::VaryingOutput as i32
                    || category == SlangParameterCategory::MetalPayload as i32
                    || (is_meshish && stage_name == "mesh")
                {
                    iface.payload_outputs.extend(fields);
                } else if stage_name == "vertex" {
                    iface.vertex_inputs.extend(fields);
                } else {
                    iface.payload_inputs.extend(fields);
                }
            }

            let _ = SlangTypeKind::None;
            out.push(iface);
        }
        out
    }

    /// Visits every field of `layout`, naming each after `parent_struct`.
    ///
    /// Returns whether `layout` has any field.
    pub(super) fn collect_layout_fields(
        &self,
        layout: *mut super::super::ffi::SlangReflectionTypeLayout,
        parent_struct: &str,
        out: &mut Vec<crate::slang::graphics_link::StageIoField>,
    ) -> bool {
        let field_count = unsafe { (self.library.reflection_type_layout_get_field_count)(layout) };
        for i in 0..field_count {
            let field =
                unsafe { (self.library.reflection_type_layout_get_field_by_index)(layout, i) };
            if !field.is_null() {
                self.collect_io_fields(field, parent_struct, out);
            }
        }
        field_count > 0
    }

    /// Flattens an array of structs into the element's fields.
    ///
    /// Returns `false` when the layout is not an array of structs; nothing is collected then.
    pub(super) fn collect_struct_array_io_fields(
        &self,
        type_layout: *mut super::super::ffi::SlangReflectionTypeLayout,
        field_name: &str,
        out: &mut Vec<crate::slang::graphics_link::StageIoField>,
    ) -> bool {
        use crate::slang::ffi::SlangTypeKind;

        let elem_layout =
            unsafe { (self.library.reflection_type_layout_get_element_type_layout)(type_layout) };
        if elem_layout.is_null() {
            return false;
        }
        let elem_ty = unsafe { (self.library.reflection_type_layout_get_type)(elem_layout) };
        if elem_ty.is_null() {
            return false;
        }
        let elem_kind = unsafe { (self.library.reflection_type_get_kind)(elem_ty) };
        if elem_kind != SlangTypeKind::Struct as i32 {
            return false;
        }
        let elem_name =
            unsafe { optional_lossy_string((self.library.reflection_type_get_name)(elem_ty)) }
                .unwrap_or_else(|| field_name.to_owned());
        self.collect_layout_fields(elem_layout, &elem_name, out);
        true
    }

    pub(super) fn collect_io_fields(
        &self,
        var_layout: *mut super::super::ffi::SlangReflectionVariableLayout,
        parent_struct: &str,
        out: &mut Vec<crate::slang::graphics_link::StageIoField>,
    ) {
        use crate::slang::ffi::{SlangScalarType, SlangTypeKind};
        use crate::slang::graphics_link::{InterpolationMode, StageIoField, parse_semantic};

        let variable =
            unsafe { (self.library.reflection_variable_layout_get_variable)(var_layout) };
        let field_name = if variable.is_null() {
            String::new()
        } else {
            unsafe { optional_lossy_string((self.library.reflection_variable_get_name)(variable)) }
                .unwrap_or_default()
        };

        let type_layout =
            unsafe { (self.library.reflection_variable_layout_get_type_layout)(var_layout) };
        if type_layout.is_null() {
            return;
        }
        let type_ptr = unsafe { (self.library.reflection_type_layout_get_type)(type_layout) };
        if type_ptr.is_null() {
            return;
        }
        let kind = unsafe { (self.library.reflection_type_get_kind)(type_ptr) };
        let type_name =
            unsafe { optional_lossy_string((self.library.reflection_type_get_name)(type_ptr)) }
                .unwrap_or_default();

        if kind == SlangTypeKind::Struct as i32 {
            let struct_name = if type_name.is_empty() {
                &field_name
            } else {
                &type_name
            };
            if self.collect_layout_fields(type_layout, struct_name, out) {
                return;
            }
        }
        if kind == SlangTypeKind::Array as i32
            && self.collect_struct_array_io_fields(type_layout, &field_name, out)
        {
            return;
        }

        let semantic_raw = unsafe {
            optional_lossy_string((self.library.reflection_variable_layout_get_semantic_name)(
                var_layout,
            ))
        }
        .unwrap_or_default();
        if semantic_raw.is_empty() && kind == SlangTypeKind::Struct as i32 {
            return;
        }
        let semantic_index = sat_u32(unsafe {
            (self.library.reflection_variable_layout_get_semantic_index)(var_layout)
        });
        let (semantic, parsed_index) = if semantic_raw.is_empty() {
            (field_name.to_ascii_uppercase(), 0)
        } else {
            parse_semantic(&semantic_raw)
        };
        let semantic_index = if parsed_index != 0 {
            parsed_index
        } else {
            semantic_index
        };

        let (scalar_type, vector_size) = io_type_shape(&self.library, type_ptr, kind, &type_name);
        let _ = SlangScalarType::None;
        out.push(StageIoField {
            field_name,
            struct_name: if parent_struct.is_empty() {
                type_name
            } else {
                parent_struct.to_string()
            },
            semantic,
            semantic_index,
            scalar_type,
            vector_size,
            interpolation: InterpolationMode::Perspective,
        });
    }
}

/// Copies a NUL-terminated reflection string; `None` for a null pointer.
///
/// # Safety
/// `ptr` must be null or point to a NUL-terminated string that stays valid for the duration of the call.
pub(super) unsafe fn optional_lossy_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `ptr` is non-null and NUL-terminated per the function contract.
    Some(
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned(),
    )
}
