//! Raw FFI bindings to the Slang shader compiler.
//!
//! These are manual bindings to the Slang C API (sp* functions) and COM interfaces.
//! We use dynamic loading via libloading to avoid build-time dependencies.

mod functions;
mod helpers;
mod session;
mod types;

pub use functions::{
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
    FnSpReflectionVariableLayoutGetVariable, FnSpSetCodeGenTarget, FnSpSetOptimizationLevel,
    FnSpSetOutputContainerFormat, FnSpSetTargetFlags, FnSpSetTargetFloatingPointMode,
    FnSpSetTargetProfile, SLANG_CONTAINER_FORMAT_NONE, SLANG_CONTAINER_FORMAT_SLANG_MODULE,
    SlangLayoutRules, SlangReflectionVariable, SlangScalarType,
};
pub use helpers::{
    FnBlobGetBufferPointer, FnBlobGetBufferSize, FnBlobRelease, ISlangBlobVtable, blob_get_data,
    blob_release, global_session_create_session, global_session_find_profile,
    global_session_release, session_create_compile_request, session_release,
};
pub use session::{
    COMPILER_OPTION_DEBUG_INFORMATION, CompilerOptionEntry, CompilerOptionValue, IGlobalSession,
    IGlobalSessionVtable, ISession, ISessionVtable, ISlangBlob, PreprocessorMacroDesc,
    SLANG_API_VERSION, SLANG_MATRIX_LAYOUT_COLUMN_MAJOR, SLANG_MATRIX_LAYOUT_MODE_UNKNOWN,
    SLANG_MATRIX_LAYOUT_ROW_MAJOR, SessionDesc, SlangCompileRequest, SlangGlobalSessionDesc,
    SlangSession, TargetDesc,
};
pub use types::{
    SLANG_DEBUG_INFO_LEVEL_MAXIMAL, SLANG_DEBUG_INFO_LEVEL_MINIMAL, SLANG_DEBUG_INFO_LEVEL_NONE,
    SLANG_DEBUG_INFO_LEVEL_STANDARD, SLANG_FLOATING_POINT_MODE_DEFAULT,
    SLANG_FLOATING_POINT_MODE_FAST, SLANG_FLOATING_POINT_MODE_PRECISE, SLANG_OK,
    SLANG_OPTIMIZATION_LEVEL_DEFAULT, SLANG_OPTIMIZATION_LEVEL_HIGH,
    SLANG_OPTIMIZATION_LEVEL_MAXIMAL, SLANG_OPTIMIZATION_LEVEL_NONE, SlangBindingType,
    SlangCompileTarget, SlangParameterCategory, SlangProfileID, SlangReflection,
    SlangReflectionEntryPoint, SlangReflectionParameter, SlangReflectionType,
    SlangReflectionTypeLayout, SlangReflectionVariableLayout, SlangResult, SlangSourceLanguage,
    SlangStage, SlangTypeKind, slang_succeeded,
};
