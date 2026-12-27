use super::types::{align_up_u32, is_interlocked_type_name, natural_field_align};
use super::{
    CStr, CString, Context, ResourceCategory, Result, SlangCompileRequest, SlangCompiler,
    SlangLayoutRules, SlangParameterCategory, SlangReflectionType, SlangReflectionTypeLayout,
    StructFieldLayout, StructLayout, builtin_type_stride, sat_u32,
};

impl SlangCompiler {
    pub(super) fn reflect_named_struct_from_request(
        &self,
        request: *mut SlangCompileRequest,
        type_name: &str,
    ) -> Result<StructLayout> {
        let reflection_ptr = unsafe { (self.library.get_reflection)(request) };
        if reflection_ptr.is_null() {
            return Err(crate::error::NgpuError::from_backend(anyhow::anyhow!(
                "No Slang reflection available after compile"
            )));
        }

        let name_cstr = CString::new(type_name)
            .context("type_name contains null bytes")
            .map_err(crate::error::NgpuError::from_backend)?;
        let ty = unsafe {
            (self.library.reflection_find_type_by_name)(reflection_ptr, name_cstr.as_ptr())
        };
        if ty.is_null() {
            return Err(crate::error::NgpuError::from_backend(anyhow::anyhow!(
                "Slang reflection: type `{type_name}` not found"
            )));
        }

        let layout_ptr = unsafe {
            (self.library.reflection_get_type_layout)(reflection_ptr, ty, SlangLayoutRules::Default)
        };
        if layout_ptr.is_null() {
            return Err(crate::error::NgpuError::from_backend(anyhow::anyhow!(
                "Slang reflection: failed to get layout for `{type_name}`"
            )));
        }

        Ok(self.extract_struct_layout_uniform(layout_ptr, type_name))
    }

    /// Query the per-element byte stride for a bindless slot's element type.
    ///
    /// Broadcast uniforms use std140-style `Uniform` layout. Storage-buffer element
    /// types (`Scattered<T>`, `BufRO<T>`, etc.) use `ShaderResource` layout so
    /// simple structs like `{ uint a; uint b; }` report 8 bytes, not the 16-byte
    /// uniform round-up that would mismatch GPU structured-buffer indexing.
    pub(super) fn reflect_binding_element_stride(
        &self,
        request: *mut SlangCompileRequest,
        type_name: &str,
        category: Option<ResourceCategory>,
    ) -> Option<u32> {
        // Broadcast (constant-buffer) params: use struct_storage_stride which sums
        // field extents without std140 tail-padding.  reflect_type_size_with_category
        // with Uniform returns the cbuffer-padded whole-struct size (e.g. 16 for a
        // single-float struct), which does not match the buffer's element_stride set
        // at allocation time.
        let layout_cat = match category {
            Some(ResourceCategory::Broadcast) => {
                return self.reflect_struct_storage_stride(
                    request,
                    type_name,
                    SlangParameterCategory::Uniform,
                );
            }
            Some(ResourceCategory::StorageImage) => SlangParameterCategory::UnorderedAccess,
            Some(
                ResourceCategory::Scattered
                | ResourceCategory::Texture
                | ResourceCategory::Sampler
                | ResourceCategory::Accel,
            )
            | None => SlangParameterCategory::ShaderResource,
        };

        // Default Slang type layout is uniform/cbuffer. Nested `Interlocked<T>`
        // wrappers then report ~16B per cell (e.g. AtomicPathBbox 60, BumpAllocators
        // 116) while GPU structured buffers and host `repr(C)` use 4-byte cells.
        if matches!(
            category,
            Some(ResourceCategory::Scattered | ResourceCategory::StorageImage) | None
        ) && let Some(ty) = self.reflect_type_ptr(request, type_name)
            && let Some((size, true)) = self.type_natural_storage_stride(ty)
        {
            return Some(size);
        }

        self.reflect_type_size_with_category(request, type_name, layout_cat)
            .or_else(|| {
                if matches!(
                    category,
                    Some(
                        ResourceCategory::Scattered
                            | ResourceCategory::StorageImage
                            | ResourceCategory::Texture,
                    ) | None
                ) {
                    self.reflect_struct_storage_stride(request, type_name, layout_cat)
                } else {
                    None
                }
            })
    }

    pub(super) fn reflect_type_ptr(
        &self,
        request: *mut SlangCompileRequest,
        type_name: &str,
    ) -> Option<*mut SlangReflectionType> {
        let reflection_ptr = unsafe { (self.library.get_reflection)(request) };
        if reflection_ptr.is_null() {
            return None;
        }

        let mut candidates = vec![type_name.to_string()];
        if !type_name.contains('.') {
            candidates.push(format!("shader.{type_name}"));
        }

        for candidate in &candidates {
            let name_cstr = CString::new(candidate.as_str()).ok()?;
            let ty = unsafe {
                (self.library.reflection_find_type_by_name)(reflection_ptr, name_cstr.as_ptr())
            };
            if !ty.is_null() {
                return Some(ty);
            }
        }
        None
    }

    /// Structured-buffer size of `ty` under C packing, with `Interlocked<T>` = sizeof(T).
    ///
    /// The `bool` is true when an `Interlocked` wrapper was found (callers should then
    /// prefer this size over Slang Default/uniform layout).
    pub(super) fn type_natural_storage_stride(
        &self,
        ty: *mut SlangReflectionType,
    ) -> Option<(u32, bool)> {
        self.type_natural_storage_info(ty, 0)
    }

    pub(super) fn type_natural_storage_info(
        &self,
        ty: *mut SlangReflectionType,
        depth: u32,
    ) -> Option<(u32, bool)> {
        use super::super::ffi::SlangTypeKind;
        if ty.is_null() || depth > 24 {
            return None;
        }

        let name = unsafe {
            let ptr = (self.library.reflection_type_get_name)(ty);
            if ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        let field_count = unsafe { (self.library.reflection_type_get_field_count)(ty) };
        if is_interlocked_type_name(&name) || self.is_interlocked_cell(ty, field_count) {
            if field_count > 0 {
                let field = unsafe { (self.library.reflection_type_get_field_by_index)(ty, 0) };
                if !field.is_null() {
                    let inner = unsafe { (self.library.reflection_variable_get_type)(field) };
                    if let Some((size, _)) = self.type_natural_storage_info(inner, depth + 1) {
                        return Some((size, true));
                    }
                }
            }
            let inner = unsafe { (self.library.reflection_type_get_element_type)(ty) };
            if let Some((size, _)) = self.type_natural_storage_info(inner, depth + 1) {
                return Some((size, true));
            }
            return Some((4, true));
        }

        if let Some(size) = builtin_type_stride(&name) {
            return Some((size, false));
        }

        let kind = unsafe { (self.library.reflection_type_get_kind)(ty) };
        if kind == SlangTypeKind::Scalar as i32 {
            return Some((4, false));
        }
        if kind == SlangTypeKind::Vector as i32 {
            let cols = unsafe { (self.library.reflection_type_get_column_count)(ty) }.max(1);
            return Some((cols.saturating_mul(4), false));
        }

        if field_count == 0 {
            let inner = unsafe { (self.library.reflection_type_get_element_type)(ty) };
            if !inner.is_null() && inner != ty {
                return self.type_natural_storage_info(inner, depth + 1);
            }
            return None;
        }

        let mut cursor = 0u32;
        let mut max_align = 1u32;
        let mut has_interlocked = false;
        for i in 0..field_count {
            let field = unsafe { (self.library.reflection_type_get_field_by_index)(ty, i) };
            if field.is_null() {
                continue;
            }
            let field_ty = unsafe { (self.library.reflection_variable_get_type)(field) };
            let (size, nested_interlocked) = self.type_natural_storage_info(field_ty, depth + 1)?;
            has_interlocked |= nested_interlocked;
            let align = if nested_interlocked {
                4
            } else {
                natural_field_align(size)
            };
            max_align = max_align.max(align);
            cursor = align_up_u32(cursor, align).saturating_add(size);
        }
        Some((align_up_u32(cursor, max_align.max(1)), has_interlocked))
    }

    pub(super) fn is_interlocked_cell(
        &self,
        ty: *mut SlangReflectionType,
        field_count: u32,
    ) -> bool {
        if field_count != 1 {
            return false;
        }
        let field = unsafe { (self.library.reflection_type_get_field_by_index)(ty, 0) };
        if field.is_null() {
            return false;
        }
        let name_ptr = unsafe { (self.library.reflection_variable_get_name)(field) };
        if name_ptr.is_null() {
            return false;
        }
        let name = unsafe { CStr::from_ptr(name_ptr) }.to_string_lossy();
        name == "_v"
    }

    pub(super) fn reflect_type_size_with_category(
        &self,
        request: *mut SlangCompileRequest,
        type_name: &str,
        layout_cat: SlangParameterCategory,
    ) -> Option<u32> {
        let layout_ptr = self.reflect_type_layout_ptr(request, type_name)?;
        let size = sat_u32(unsafe {
            (self.library.reflection_type_layout_get_size)(layout_ptr, layout_cat as i32)
        });
        if size > 0 { Some(size) } else { None }
    }

    /// Structured-buffer element size from per-field offsets (natural struct extent).
    ///
    /// Whole-type `Uniform` layout includes std140 tail padding (e.g. 8-byte struct → 16),
    /// which does not match GPU structured-buffer indexing. Field extents under `Uniform`
    /// omit that padding and match storage-buffer element sizes.
    pub(super) fn reflect_struct_storage_stride(
        &self,
        request: *mut SlangCompileRequest,
        type_name: &str,
        _layout_cat: SlangParameterCategory,
    ) -> Option<u32> {
        let layout_ptr = self.reflect_type_layout_ptr(request, type_name)?;
        let field_count =
            unsafe { (self.library.reflection_type_layout_get_field_count)(layout_ptr) };
        if field_count == 0 {
            return None;
        }

        let field_cat = SlangParameterCategory::Uniform as i32;
        let mut extent = 0u32;
        for i in 0..field_count {
            let field_var =
                unsafe { (self.library.reflection_type_layout_get_field_by_index)(layout_ptr, i) };
            if field_var.is_null() {
                continue;
            }
            let field_type_layout =
                unsafe { (self.library.reflection_variable_layout_get_type_layout)(field_var) };
            if field_type_layout.is_null() {
                continue;
            }
            let offset = sat_u32(unsafe {
                (self.library.reflection_variable_layout_get_offset)(field_var, field_cat)
            });
            let field_size = sat_u32(unsafe {
                (self.library.reflection_type_layout_get_size)(field_type_layout, field_cat)
            });
            let field_extent = offset.saturating_add(field_size.max(1));
            extent = extent.max(field_extent);
        }

        if extent > 0 { Some(extent) } else { None }
    }

    pub(super) fn reflect_type_layout_ptr(
        &self,
        request: *mut SlangCompileRequest,
        type_name: &str,
    ) -> Option<*mut SlangReflectionTypeLayout> {
        let reflection_ptr = unsafe { (self.library.get_reflection)(request) };
        if reflection_ptr.is_null() {
            return None;
        }

        let mut candidates = vec![type_name.to_string()];
        if !type_name.contains('.') {
            candidates.push(format!("shader.{type_name}"));
        }

        for candidate in &candidates {
            let name_cstr = CString::new(candidate.as_str()).ok()?;
            let ty = unsafe {
                (self.library.reflection_find_type_by_name)(reflection_ptr, name_cstr.as_ptr())
            };
            if ty.is_null() {
                continue;
            }
            let layout_ptr = unsafe {
                (self.library.reflection_get_type_layout)(
                    reflection_ptr,
                    ty,
                    SlangLayoutRules::Default,
                )
            };
            if !layout_ptr.is_null() {
                return Some(layout_ptr);
            }
        }
        None
    }

    pub(super) fn extract_struct_layout_uniform(
        &self,
        type_layout: *mut SlangReflectionTypeLayout,
        struct_name: &str,
    ) -> StructLayout {
        let cat = SlangParameterCategory::Uniform as i32;
        let size = unsafe { (self.library.reflection_type_layout_get_size)(type_layout, cat) };
        let alignment =
            unsafe { (self.library.reflection_type_layout_get_alignment)(type_layout, cat) };

        let field_count =
            unsafe { (self.library.reflection_type_layout_get_field_count)(type_layout) };

        let mut fields = Vec::new();
        for i in 0..field_count {
            let field_var =
                unsafe { (self.library.reflection_type_layout_get_field_by_index)(type_layout, i) };
            if field_var.is_null() {
                continue;
            }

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

            let field_type_layout =
                unsafe { (self.library.reflection_variable_layout_get_type_layout)(field_var) };
            if field_type_layout.is_null() {
                continue;
            }

            let offset =
                unsafe { (self.library.reflection_variable_layout_get_offset)(field_var, cat) };
            let fsize =
                unsafe { (self.library.reflection_type_layout_get_size)(field_type_layout, cat) };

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

            fields.push(StructFieldLayout {
                name,
                offset,
                size: fsize,
                type_name,
            });
        }

        StructLayout {
            name: struct_name.to_string(),
            size,
            alignment,
            fields,
        }
    }
}
