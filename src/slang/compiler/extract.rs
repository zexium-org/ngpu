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
            ray_payload_size: self.extract_ray_payload_size(reflection_ptr),
        }
    }

    /// Ray payload struct size from the miss / closest-hit entry
    /// point's `inout` payload parameter (category `RayPayload`).
    /// The raygen payload is a local and never appears as a parameter;
    /// `TraceRay` requires the same payload type in every stage, so
    /// the miss/hit declaration determines the size. `None` when no
    /// entry point declares a payload.
    pub(super) fn extract_ray_payload_size(
        &self,
        reflection_ptr: *mut SlangReflection,
    ) -> Option<u32> {
        use crate::slang::ffi::SlangParameterCategory;

        let mut payload_size: Option<u32> = None;
        let ep_count = unsafe { (self.library.reflection_get_entry_point_count)(reflection_ptr) };
        for i in 0..ep_count {
            let ep =
                unsafe { (self.library.reflection_get_entry_point_by_index)(reflection_ptr, i) };
            if ep.is_null() {
                continue;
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
                if category != SlangParameterCategory::RayPayload as i32 {
                    continue;
                }
                let ty = unsafe { (self.library.reflection_type_layout_get_type)(type_layout) };
                if ty.is_null() {
                    continue;
                }
                // The RayPayload category counts payload locations
                // (one per leaf field), not bytes: `uint` and
                // `float4` both report 1. Re-layout the payload type
                // under default rules and measure its uniform extent
                // in bytes instead.
                let default_layout = unsafe {
                    (self.library.reflection_get_type_layout)(
                        reflection_ptr,
                        ty,
                        crate::slang::ffi::SlangLayoutRules::Default,
                    )
                };
                if default_layout.is_null() {
                    continue;
                }
                let size = self.ray_payload_layout_size(default_layout);
                if size > 0 {
                    payload_size = Some(payload_size.map_or(size, |held| held.max(size)));
                }
            }
        }
        payload_size
    }

    /// Uniform-layout extent in bytes: the largest field
    /// offset + size. The whole-struct size is not used because
    /// default layout rounds it up (a lone `uint` reports 16);
    /// the extent is exact for the common payload shapes and an
    /// upper bound under constant-buffer packing otherwise, which
    /// DX12 accepts for `MaxPayloadSizeInBytes`.
    fn ray_payload_layout_size(
        &self,
        type_layout: *mut super::super::ffi::SlangReflectionTypeLayout,
    ) -> u32 {
        use crate::slang::ffi::SlangParameterCategory;

        let category = SlangParameterCategory::Uniform as i32;
        let field_count =
            unsafe { (self.library.reflection_type_layout_get_field_count)(type_layout) };
        let mut extent = 0u32;
        for i in 0..field_count {
            let field =
                unsafe { (self.library.reflection_type_layout_get_field_by_index)(type_layout, i) };
            if field.is_null() {
                continue;
            }
            let field_layout =
                unsafe { (self.library.reflection_variable_layout_get_type_layout)(field) };
            if field_layout.is_null() {
                continue;
            }
            let offset = sat_u32(unsafe {
                (self.library.reflection_variable_layout_get_offset)(field, category)
            });
            let field_size = self.ray_payload_layout_size(field_layout);
            extent = extent.max(offset.saturating_add(field_size));
        }
        if extent > 0 {
            return extent;
        }
        // No fields (scalar payload): the uniform size is exact.
        sat_u32(unsafe { (self.library.reflection_type_layout_get_size)(type_layout, category) })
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

    /// Element layout/name when `type_layout` is an array of structs.
    fn struct_array_elem(
        &self,
        type_layout: *mut super::super::ffi::SlangReflectionTypeLayout,
        field_name: &str,
    ) -> Option<(*mut super::super::ffi::SlangReflectionTypeLayout, String)> {
        use crate::slang::ffi::SlangTypeKind;

        let elem_layout =
            unsafe { (self.library.reflection_type_layout_get_element_type_layout)(type_layout) };
        if elem_layout.is_null() {
            return None;
        }
        let elem_ty = unsafe { (self.library.reflection_type_layout_get_type)(elem_layout) };
        if elem_ty.is_null() {
            return None;
        }
        let elem_kind = unsafe { (self.library.reflection_type_get_kind)(elem_ty) };
        if elem_kind != SlangTypeKind::Struct as i32 {
            return None;
        }
        let elem_name =
            unsafe { optional_lossy_string((self.library.reflection_type_get_name)(elem_ty)) }
                .unwrap_or_else(|| field_name.to_owned());
        Some((elem_layout, elem_name))
    }

    pub(super) fn collect_io_fields(
        &self,
        var_layout: *mut super::super::ffi::SlangReflectionVariableLayout,
        parent_struct: &str,
        out: &mut Vec<crate::slang::graphics_link::StageIoField>,
    ) {
        self.collect_stack(
            vec![CollectWork::Io(var_layout, parent_struct.to_owned())],
            out,
        );
    }

    /// Explicit-stack field walk: children are pushed in reverse so
    /// fields collect in the same depth-first order recursion gave,
    /// without a call-stack depth limit on nested structs. The
    /// struct/array fallthrough decisions are known before
    /// descending (field count / element kind), so no return-value
    /// continuation is needed.
    fn collect_stack(
        &self,
        mut stack: Vec<CollectWork>,
        out: &mut Vec<crate::slang::graphics_link::StageIoField>,
    ) {
        use crate::slang::ffi::SlangTypeKind;

        while let Some(work) = stack.pop() {
            let (var_layout, parent_struct) = match work {
                CollectWork::Layout(layout, parent_struct) => {
                    let field_count =
                        unsafe { (self.library.reflection_type_layout_get_field_count)(layout) };
                    for i in (0..field_count).rev() {
                        let field = unsafe {
                            (self.library.reflection_type_layout_get_field_by_index)(layout, i)
                        };
                        if !field.is_null() {
                            stack.push(CollectWork::Io(field, parent_struct.clone()));
                        }
                    }
                    continue;
                }
                CollectWork::Io(var_layout, parent_struct) => (var_layout, parent_struct),
            };

            let variable =
                unsafe { (self.library.reflection_variable_layout_get_variable)(var_layout) };
            let field_name = if variable.is_null() {
                String::new()
            } else {
                unsafe {
                    optional_lossy_string((self.library.reflection_variable_get_name)(variable))
                }
                .unwrap_or_default()
            };

            let type_layout =
                unsafe { (self.library.reflection_variable_layout_get_type_layout)(var_layout) };
            if type_layout.is_null() {
                continue;
            }
            let type_ptr = unsafe { (self.library.reflection_type_layout_get_type)(type_layout) };
            if type_ptr.is_null() {
                continue;
            }
            let kind = unsafe { (self.library.reflection_type_get_kind)(type_ptr) };
            let type_name =
                unsafe { optional_lossy_string((self.library.reflection_type_get_name)(type_ptr)) }
                    .unwrap_or_default();

            if kind == SlangTypeKind::Struct as i32 {
                let struct_name = if type_name.is_empty() {
                    field_name.clone()
                } else {
                    type_name.clone()
                };
                let field_count =
                    unsafe { (self.library.reflection_type_layout_get_field_count)(type_layout) };
                if field_count > 0 {
                    stack.push(CollectWork::Layout(type_layout, struct_name));
                    continue;
                }
            }
            if kind == SlangTypeKind::Array as i32
                && let Some((elem_layout, elem_name)) =
                    self.struct_array_elem(type_layout, &field_name)
            {
                stack.push(CollectWork::Layout(elem_layout, elem_name));
                continue;
            }

            self.push_io_leaf(
                var_layout,
                field_name,
                parent_struct,
                type_ptr,
                kind,
                type_name,
                out,
            );
        }
    }

    /// Append one leaf field (non-struct, non-array-of-struct) with
    /// its semantic; struct leaves without a semantic are skipped.
    #[expect(
        clippy::too_many_arguments,
        reason = "leaf identity is exactly these reflection facts"
    )]
    fn push_io_leaf(
        &self,
        var_layout: *mut super::super::ffi::SlangReflectionVariableLayout,
        field_name: String,
        parent_struct: String,
        type_ptr: *mut super::super::ffi::SlangReflectionType,
        kind: i32,
        type_name: String,
        out: &mut Vec<crate::slang::graphics_link::StageIoField>,
    ) {
        use crate::slang::ffi::SlangTypeKind;
        use crate::slang::graphics_link::{InterpolationMode, StageIoField, parse_semantic};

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
        out.push(StageIoField {
            field_name,
            struct_name: if parent_struct.is_empty() {
                type_name
            } else {
                parent_struct
            },
            semantic,
            semantic_index,
            scalar_type,
            vector_size,
            interpolation: InterpolationMode::Perspective,
        });
    }
}

/// One unit of the explicit-stack field walk in
/// `SlangCompiler::collect_stack`.
enum CollectWork {
    Io(
        *mut super::super::ffi::SlangReflectionVariableLayout,
        String,
    ),
    Layout(*mut super::super::ffi::SlangReflectionTypeLayout, String),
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
