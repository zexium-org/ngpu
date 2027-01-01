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
        self.type_natural_storage_info(ty)
    }

    /// Explicit-stack post-order walk (no depth cap: deeply nested
    /// structs are legitimate). A type pointer already on the
    /// current path is a cycle and yields `None` for that branch;
    /// sibling fields sharing a subtype are not a cycle, since
    /// `visiting` holds only the current path (`Exit` removes it).
    pub(super) fn type_natural_storage_info(
        &self,
        ty: *mut SlangReflectionType,
    ) -> Option<(u32, bool)> {
        use super::super::ffi::SlangTypeKind;

        enum Task {
            Eval(*mut SlangReflectionType),
            /// Field-inner result is on the results stack.
            InterlockedField(*mut SlangReflectionType),
            InterlockedElement,
            /// `usize` non-null field results are on the stack.
            Struct(usize),
            Exit(*mut SlangReflectionType),
        }

        let mut visiting = std::collections::HashSet::new();
        let mut tasks = vec![Task::Eval(ty)];
        let mut results: Vec<Option<(u32, bool)>> = Vec::new();

        while let Some(task) = tasks.pop() {
            match task {
                Task::Exit(done) => {
                    visiting.remove(&(done as usize));
                }
                Task::InterlockedField(owner) => {
                    if let Some((size, _)) = results.pop().flatten() {
                        results.push(Some((size, true)));
                    } else {
                        let inner =
                            unsafe { (self.library.reflection_type_get_element_type)(owner) };
                        tasks.push(Task::InterlockedElement);
                        tasks.push(Task::Eval(inner));
                    }
                }
                Task::InterlockedElement => match results.pop().flatten() {
                    Some((size, _)) => results.push(Some((size, true))),
                    None => results.push(Some((4, true))),
                },
                Task::Struct(field_results) => {
                    // Children ran in field order; split_off keeps it.
                    let fields = results.split_off(results.len() - field_results);
                    results.push(combine_struct_fields(fields));
                }
                Task::Eval(eval_ty) => {
                    if eval_ty.is_null() || visiting.contains(&(eval_ty as usize)) {
                        results.push(None);
                        continue;
                    }
                    let name = self.type_name(eval_ty);
                    let field_count =
                        unsafe { (self.library.reflection_type_get_field_count)(eval_ty) };
                    if is_interlocked_type_name(&name)
                        || self.is_interlocked_cell(eval_ty, field_count)
                    {
                        visiting.insert(eval_ty as usize);
                        tasks.push(Task::Exit(eval_ty));
                        let field = if field_count > 0 {
                            unsafe { (self.library.reflection_type_get_field_by_index)(eval_ty, 0) }
                        } else {
                            std::ptr::null_mut()
                        };
                        if field.is_null() {
                            let inner =
                                unsafe { (self.library.reflection_type_get_element_type)(eval_ty) };
                            tasks.push(Task::InterlockedElement);
                            tasks.push(Task::Eval(inner));
                        } else {
                            let inner =
                                unsafe { (self.library.reflection_variable_get_type)(field) };
                            tasks.push(Task::InterlockedField(eval_ty));
                            tasks.push(Task::Eval(inner));
                        }
                    } else if let Some(size) = builtin_type_stride(&name) {
                        results.push(Some((size, false)));
                    } else {
                        let kind = unsafe { (self.library.reflection_type_get_kind)(eval_ty) };
                        if kind == SlangTypeKind::Scalar as i32 {
                            results.push(Some((4, false)));
                        } else if kind == SlangTypeKind::Vector as i32 {
                            let cols =
                                unsafe { (self.library.reflection_type_get_column_count)(eval_ty) }
                                    .max(1);
                            results.push(Some((cols.saturating_mul(4), false)));
                        } else if field_count == 0 {
                            let inner =
                                unsafe { (self.library.reflection_type_get_element_type)(eval_ty) };
                            if inner.is_null() || inner == eval_ty {
                                results.push(None);
                            } else {
                                visiting.insert(eval_ty as usize);
                                tasks.push(Task::Exit(eval_ty));
                                tasks.push(Task::Eval(inner));
                            }
                        } else {
                            visiting.insert(eval_ty as usize);
                            tasks.push(Task::Exit(eval_ty));
                            // Reverse push: children run in field order.
                            let field_tys = self.field_types(eval_ty, field_count);
                            tasks.push(Task::Struct(field_tys.len()));
                            tasks.extend(field_tys.into_iter().rev().map(Task::Eval));
                        }
                    }
                }
            }
        }
        results.pop().flatten()
    }

    fn type_name(&self, ty: *mut SlangReflectionType) -> String {
        let ptr = unsafe { (self.library.reflection_type_get_name)(ty) };
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    /// Non-null field types of `ty`, in declaration order.
    fn field_types(
        &self,
        ty: *mut SlangReflectionType,
        field_count: u32,
    ) -> Vec<*mut SlangReflectionType> {
        let mut field_tys = Vec::new();
        for i in 0..field_count {
            let field = unsafe { (self.library.reflection_type_get_field_by_index)(ty, i) };
            if !field.is_null() {
                field_tys.push(unsafe { (self.library.reflection_variable_get_type)(field) });
            }
        }
        field_tys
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

/// C-packed struct size from per-field `(size, has_interlocked)`
/// results in declaration order; `None` when any field is unsized.
fn combine_struct_fields(fields: Vec<Option<(u32, bool)>>) -> Option<(u32, bool)> {
    let mut cursor = 0u32;
    let mut max_align = 1u32;
    let mut has_interlocked = false;
    for field in fields {
        let (size, nested_interlocked) = field?;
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
