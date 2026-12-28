use crate::error::Result;
use anyhow::Context;
use libloading::Library;

use super::super::ffi::{
    FnSlangCreateGlobalSession2, FnSpAddCodeGenTarget, FnSpAddEntryPoint,
    FnSpAddPreprocessorDefine, FnSpAddSearchPath, FnSpAddTranslationUnit,
    FnSpAddTranslationUnitSourceString, FnSpCompile, FnSpCreateCompileRequest, FnSpCreateSession,
    FnSpDestroyCompileRequest, FnSpDestroySession, FnSpFindProfile, FnSpGetContainerCode,
    FnSpGetDiagnosticOutput, FnSpGetEntryPointCodeBlob, FnSpGetReflection, FnSpGetTargetCodeBlob,
    FnSpProcessCommandLineArguments, FnSpReflectionEntryPointGetName,
    FnSpReflectionEntryPointGetParameterByIndex, FnSpReflectionEntryPointGetParameterCount,
    FnSpReflectionEntryPointGetResultVarLayout, FnSpReflectionEntryPointGetStage,
    FnSpReflectionFindTypeByName, FnSpReflectionGetEntryPointByIndex,
    FnSpReflectionGetEntryPointCount, FnSpReflectionGetParameterByIndex,
    FnSpReflectionGetParameterCount, FnSpReflectionGetTypeLayout,
    FnSpReflectionParameterGetBindingIndex, FnSpReflectionParameterGetBindingSpace,
    FnSpReflectionParameterGetTypeLayout, FnSpReflectionTypeGetColumnCount,
    FnSpReflectionTypeGetElementType, FnSpReflectionTypeGetFieldByIndex,
    FnSpReflectionTypeGetFieldCount, FnSpReflectionTypeGetKind, FnSpReflectionTypeGetName,
    FnSpReflectionTypeGetScalarType, FnSpReflectionTypeLayoutGetAlignment,
    FnSpReflectionTypeLayoutGetBindingType, FnSpReflectionTypeLayoutGetCategory,
    FnSpReflectionTypeLayoutGetElementTypeLayout, FnSpReflectionTypeLayoutGetFieldByIndex,
    FnSpReflectionTypeLayoutGetFieldCount, FnSpReflectionTypeLayoutGetSize,
    FnSpReflectionTypeLayoutGetStride, FnSpReflectionTypeLayoutGetType,
    FnSpReflectionVariableGetName, FnSpReflectionVariableGetType,
    FnSpReflectionVariableLayoutGetOffset, FnSpReflectionVariableLayoutGetSemanticIndex,
    FnSpReflectionVariableLayoutGetSemanticName, FnSpReflectionVariableLayoutGetTypeLayout,
    FnSpReflectionVariableLayoutGetVariable, FnSpSetOptimizationLevel,
    FnSpSetOutputContainerFormat, FnSpSetTargetFlags, FnSpSetTargetFloatingPointMode,
    FnSpSetTargetProfile,
};

/// Declares [`SlangSymbols`] and its loader from one table that pairs each field with the
/// exported symbol it resolves.
macro_rules! slang_symbols {
    ($($field:ident: $ty:ty = $symbol:literal,)+) => {
        /// Function pointers exported by the Slang shared library.
        ///
        /// Each pointer stays valid only while the [`Library`] it was resolved from remains loaded.
        /// [`SlangLibrary`](super::library::SlangLibrary) owns that library next to this table and exposes the table only by reference.
        pub struct SlangSymbols {
            $(pub $field: $ty,)+
        }

        impl SlangSymbols {
            /// Resolves every Slang entry point from `library`.
            ///
            /// # Safety
            /// `library` must be the Slang shared library, exporting each symbol with the C ABI signature
            /// declared by the matching field type, and must outlive every use of the returned pointers.
            pub(super) unsafe fn load(library: &Library) -> Result<Self> {
                // SAFETY: field types are the `extern "C"` signatures of the symbols named beside them.
                unsafe {
                    Ok(Self {
                        $($field: load_symbol(library, concat!($symbol, "\0").as_bytes())?,)+
                    })
                }
            }
        }
    };
}

slang_symbols! {
    // Core session management (deprecated C API)
    create_session: FnSpCreateSession = "spCreateSession",
    destroy_session: FnSpDestroySession = "spDestroySession",
    // New COM-style API for session-level preprocessor macros
    create_global_session: FnSlangCreateGlobalSession2 = "slang_createGlobalSession2",
    // Compile request management
    create_compile_request: FnSpCreateCompileRequest = "spCreateCompileRequest",
    destroy_compile_request: FnSpDestroyCompileRequest = "spDestroyCompileRequest",
    // Target configuration
    add_code_gen_target: FnSpAddCodeGenTarget = "spAddCodeGenTarget",
    set_target_profile: FnSpSetTargetProfile = "spSetTargetProfile",
    set_target_flags: FnSpSetTargetFlags = "spSetTargetFlags",
    set_target_floating_point_mode: FnSpSetTargetFloatingPointMode = "spSetTargetFloatingPointMode",
    find_profile: FnSpFindProfile = "spFindProfile",
    // Source input
    add_translation_unit: FnSpAddTranslationUnit = "spAddTranslationUnit",
    add_translation_unit_source_string: FnSpAddTranslationUnitSourceString = "spAddTranslationUnitSourceString",
    add_entry_point: FnSpAddEntryPoint = "spAddEntryPoint",
    add_search_path: FnSpAddSearchPath = "spAddSearchPath",
    add_preprocessor_define: FnSpAddPreprocessorDefine = "spAddPreprocessorDefine",
    // Compilation
    set_optimization_level: FnSpSetOptimizationLevel = "spSetOptimizationLevel",
    compile: FnSpCompile = "spCompile",
    get_diagnostic_output: FnSpGetDiagnosticOutput = "spGetDiagnosticOutput",
    // Output
    get_entry_point_code_blob: FnSpGetEntryPointCodeBlob = "spGetEntryPointCodeBlob",
    get_target_code_blob: FnSpGetTargetCodeBlob = "spGetTargetCodeBlob",
    set_output_container_format: FnSpSetOutputContainerFormat = "spSetOutputContainerFormat",
    get_container_code: FnSpGetContainerCode = "spGetContainerCode",
    process_command_line_arguments: FnSpProcessCommandLineArguments = "spProcessCommandLineArguments",
    // Reflection API
    get_reflection: FnSpGetReflection = "spGetReflection",
    reflection_find_type_by_name: FnSpReflectionFindTypeByName = "spReflection_FindTypeByName",
    reflection_get_type_layout: FnSpReflectionGetTypeLayout = "spReflection_GetTypeLayout",
    reflection_get_parameter_count: FnSpReflectionGetParameterCount = "spReflection_GetParameterCount",
    reflection_get_parameter_by_index: FnSpReflectionGetParameterByIndex = "spReflection_GetParameterByIndex",
    reflection_parameter_get_type_layout: FnSpReflectionParameterGetTypeLayout = "spReflectionVariableLayout_GetTypeLayout",
    reflection_variable_layout_get_variable: FnSpReflectionVariableLayoutGetVariable = "spReflectionVariableLayout_GetVariable",
    reflection_variable_get_name: FnSpReflectionVariableGetName = "spReflectionVariable_GetName",
    reflection_parameter_get_binding_index: FnSpReflectionParameterGetBindingIndex = "spReflectionParameter_GetBindingIndex",
    reflection_parameter_get_binding_space: FnSpReflectionParameterGetBindingSpace = "spReflectionParameter_GetBindingSpace",
    reflection_type_layout_get_size: FnSpReflectionTypeLayoutGetSize = "spReflectionTypeLayout_GetSize",
    reflection_type_layout_get_stride: FnSpReflectionTypeLayoutGetStride = "spReflectionTypeLayout_GetStride",
    reflection_type_layout_get_alignment: FnSpReflectionTypeLayoutGetAlignment = "spReflectionTypeLayout_getAlignment",
    reflection_type_layout_get_field_count: FnSpReflectionTypeLayoutGetFieldCount = "spReflectionTypeLayout_GetFieldCount",
    reflection_type_layout_get_field_by_index: FnSpReflectionTypeLayoutGetFieldByIndex = "spReflectionTypeLayout_GetFieldByIndex",
    reflection_type_layout_get_type: FnSpReflectionTypeLayoutGetType = "spReflectionTypeLayout_GetType",
    reflection_type_get_kind: FnSpReflectionTypeGetKind = "spReflectionType_GetKind",
    reflection_type_get_name: FnSpReflectionTypeGetName = "spReflectionType_GetName",
    reflection_type_layout_get_element_type_layout: FnSpReflectionTypeLayoutGetElementTypeLayout = "spReflectionTypeLayout_GetElementTypeLayout",
    reflection_variable_layout_get_type_layout: FnSpReflectionVariableLayoutGetTypeLayout = "spReflectionVariableLayout_GetTypeLayout",
    reflection_variable_layout_get_offset: FnSpReflectionVariableLayoutGetOffset = "spReflectionVariableLayout_GetOffset",
    reflection_type_layout_get_binding_type: FnSpReflectionTypeLayoutGetBindingType = "spReflectionTypeLayout_getDescriptorSetDescriptorRangeType",
    reflection_type_layout_get_category: FnSpReflectionTypeLayoutGetCategory = "spReflectionTypeLayout_GetParameterCategory",
    reflection_get_entry_point_count: FnSpReflectionGetEntryPointCount = "spReflection_getEntryPointCount",
    reflection_get_entry_point_by_index: FnSpReflectionGetEntryPointByIndex = "spReflection_getEntryPointByIndex",
    reflection_entry_point_get_name: FnSpReflectionEntryPointGetName = "spReflectionEntryPoint_getName",
    reflection_entry_point_get_parameter_count: FnSpReflectionEntryPointGetParameterCount = "spReflectionEntryPoint_getParameterCount",
    reflection_entry_point_get_parameter_by_index: FnSpReflectionEntryPointGetParameterByIndex = "spReflectionEntryPoint_getParameterByIndex",
    reflection_entry_point_get_result_var_layout: FnSpReflectionEntryPointGetResultVarLayout = "spReflectionEntryPoint_getResultVarLayout",
    reflection_entry_point_get_stage: FnSpReflectionEntryPointGetStage = "spReflectionEntryPoint_getStage",
    reflection_variable_layout_get_semantic_name: FnSpReflectionVariableLayoutGetSemanticName = "spReflectionVariableLayout_GetSemanticName",
    reflection_variable_layout_get_semantic_index: FnSpReflectionVariableLayoutGetSemanticIndex = "spReflectionVariableLayout_GetSemanticIndex",
    reflection_type_get_element_type: FnSpReflectionTypeGetElementType = "spReflectionType_GetElementType",
    reflection_type_get_column_count: FnSpReflectionTypeGetColumnCount = "spReflectionType_GetColumnCount",
    reflection_type_get_scalar_type: FnSpReflectionTypeGetScalarType = "spReflectionType_GetScalarType",
    reflection_type_get_field_count: FnSpReflectionTypeGetFieldCount = "spReflectionType_GetFieldCount",
    reflection_type_get_field_by_index: FnSpReflectionTypeGetFieldByIndex = "spReflectionType_GetFieldByIndex",
    reflection_variable_get_type: FnSpReflectionVariableGetType = "spReflectionVariable_GetType",
}

/// Resolves the NUL-terminated symbol `name` from `library` as the function pointer type `T`.
///
/// # Safety
/// `T` must be the `extern "C"` function pointer type that matches the exported symbol's signature.
/// The returned pointer is valid only while `library` stays loaded.
unsafe fn load_symbol<T: Copy>(library: &Library, name: &'static [u8]) -> Result<T> {
    // SAFETY: the caller guarantees that `T` matches the symbol's signature.
    let symbol = unsafe { library.get::<T>(name) }
        .with_context(|| {
            format!(
                "Failed to load {}",
                String::from_utf8_lossy(name.strip_suffix(b"\0").unwrap_or(name))
            )
        })
        .map_err(crate::error::NgpuError::from_backend)?;
    Ok(*symbol)
}
