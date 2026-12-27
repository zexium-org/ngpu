use super::{CString, PreprocessorMacroDesc, Result, SessionDesc, c_char};

/// C strings and descriptor arrays backing a [`SessionDesc`].
///
/// The descriptor built by [`Self::session_desc`] points into these buffers, so the value must
/// outlive every use of that descriptor.
pub(super) struct SessionDescInputs {
    _macro_names: Vec<CString>,
    _macro_values: Vec<CString>,
    _search_paths: Vec<CString>,
    pub(super) macros: Vec<PreprocessorMacroDesc>,
    search_path_ptrs: Vec<*const c_char>,
}

impl SessionDescInputs {
    pub(super) fn new(search_paths: &[&str], defines: &[(&str, &str)]) -> Result<Self> {
        let macro_names = defines
            .iter()
            .map(|(k, _)| CString::new(*k))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let macro_values = defines
            .iter()
            .map(|(_, v)| CString::new(*v))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let macros = macro_names
            .iter()
            .zip(macro_values.iter())
            .map(|(name, value)| PreprocessorMacroDesc {
                name: name.as_ptr(),
                value: value.as_ptr(),
            })
            .collect();

        let search_path_cstrings = search_paths
            .iter()
            .map(|p| CString::new(*p))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let search_path_ptrs = search_path_cstrings.iter().map(|s| s.as_ptr()).collect();

        Ok(Self {
            _macro_names: macro_names,
            _macro_values: macro_values,
            _search_paths: search_path_cstrings,
            macros,
            search_path_ptrs,
        })
    }

    /// Descriptor referencing the buffers of `self`.
    ///
    /// The returned pointers are valid while `self` is alive and unmodified: each points into a
    /// heap allocation owned by a `Vec` of `self` that is never resized after construction.
    pub(super) fn session_desc(&self) -> Result<SessionDesc> {
        let mut session_desc = SessionDesc::default();
        if !self.search_path_ptrs.is_empty() {
            session_desc.search_paths = self.search_path_ptrs.as_ptr();
            session_desc.search_path_count = i64::try_from(self.search_path_ptrs.len())?;
        }
        if !self.macros.is_empty() {
            session_desc.preprocessor_macros = self.macros.as_ptr();
            session_desc.preprocessor_macro_count = i64::try_from(self.macros.len())?;
        }
        Ok(session_desc)
    }
}

pub(super) fn is_graphics_payload_field(field: &crate::slang::graphics_link::StageIoField) -> bool {
    if field.field_name.starts_with('_') {
        return false;
    }
    let sem = field.semantic.to_ascii_uppercase();
    if sem.is_empty() {
        return false;
    }
    if sem.starts_with("SV_GROUP")
        || sem.starts_with("SV_DISPATCH")
        || sem == "SV_VERTEXID"
        || sem == "SV_INSTANCEID"
        || sem == "SV_ISFRONTFACE"
        || sem == "SV_PRIMITIVEID"
    {
        return false;
    }
    sem.starts_with("SV_")
        || sem.starts_with("TEXCOORD")
        || sem.starts_with("COLOR")
        || sem.starts_with("NORMAL")
        || sem.starts_with("TANGENT")
        || sem.starts_with("BINORMAL")
        || sem.starts_with("BLEND")
        || sem == "POSITION"
        || sem == "PSIZE"
}

pub(super) const fn slang_stage_name(stage: i32) -> &'static str {
    // Matches SlangStage in ffi.rs / slang.h
    match stage {
        1 => "vertex",
        2 => "hull",
        3 => "domain",
        4 => "geometry",
        5 => "fragment",
        6 => "compute",
        7 => "raygen",
        8 => "intersection",
        9 => "anyhit",
        10 => "closesthit",
        11 => "miss",
        12 => "callable",
        13 => "mesh",
        14 => "amplification",
        _ => "unknown",
    }
}

pub(super) fn io_type_shape(
    library: &super::super::loader::SlangLibrary,
    type_ptr: *mut super::super::ffi::SlangReflectionType,
    kind: i32,
    type_name: &str,
) -> (String, u32) {
    use crate::slang::ffi::{SlangScalarType, SlangTypeKind};
    use crate::slang::graphics_link::parse_value_shape;

    if kind == SlangTypeKind::Vector as i32 {
        let cols = unsafe { (library.reflection_type_get_column_count)(type_ptr) }.max(1);
        let elem = unsafe { (library.reflection_type_get_element_type)(type_ptr) };
        let scalar = if elem.is_null() {
            scalar_type_name(unsafe { (library.reflection_type_get_scalar_type)(type_ptr) })
        } else {
            scalar_type_name(unsafe { (library.reflection_type_get_scalar_type)(elem) })
        };
        return (scalar, cols);
    }
    if kind == SlangTypeKind::Scalar as i32 {
        return (
            scalar_type_name(unsafe { (library.reflection_type_get_scalar_type)(type_ptr) }),
            1,
        );
    }
    let _ = SlangScalarType::None;
    parse_value_shape(type_name)
}

pub(super) fn scalar_type_name(scalar: i32) -> String {
    use crate::slang::ffi::SlangScalarType;
    match scalar {
        x if x == SlangScalarType::Bool as i32 => "bool",
        x if x == SlangScalarType::Int32 as i32 => "int",
        x if x == SlangScalarType::Uint32 as i32 => "uint",
        x if x == SlangScalarType::Float16 as i32 => "half",
        x if x == SlangScalarType::Float32 as i32 => "float",
        x if x == SlangScalarType::Float64 as i32 => "double",
        x if x == SlangScalarType::Int8 as i32 => "int",
        x if x == SlangScalarType::Uint8 as i32 => "uint",
        x if x == SlangScalarType::Int16 as i32 => "int",
        x if x == SlangScalarType::Uint16 as i32 => "uint",
        _ => "float",
    }
    .to_string()
}
