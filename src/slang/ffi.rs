//! Raw FFI bindings to the Slang shader compiler.
//!
//! These are manual bindings to the Slang C API (sp* functions) and COM interfaces.
//! We use dynamic loading via libloading to avoid build-time dependencies.

mod functions;
mod helpers;
mod session;
mod types;

pub use functions::{
    FnSlangCreateGlobalSession2, FnSpAddCodeGenTarget, FnSpAddEntryPoint, FnSpAddTranslationUnit,
    FnSpAddTranslationUnitSourceString, FnSpCompile, FnSpDestroyCompileRequest,
    FnSpGetDiagnosticOutput, FnSpGetEntryPointCodeBlob, FnSpGetReflection,
    FnSpReflectionEntryPointGetName, FnSpReflectionEntryPointGetParameterByIndex,
    FnSpReflectionEntryPointGetParameterCount, FnSpReflectionEntryPointGetResultVarLayout,
    FnSpReflectionEntryPointGetStage, FnSpReflectionFindTypeByName,
    FnSpReflectionGetEntryPointByIndex, FnSpReflectionGetEntryPointCount,
    FnSpReflectionGetParameterByIndex, FnSpReflectionGetParameterCount,
    FnSpReflectionGetTypeLayout, FnSpReflectionParameterGetBindingIndex,
    FnSpReflectionParameterGetBindingSpace, FnSpReflectionParameterGetTypeLayout,
    FnSpReflectionTypeGetColumnCount, FnSpReflectionTypeGetElementType,
    FnSpReflectionTypeGetFieldByIndex, FnSpReflectionTypeGetFieldCount, FnSpReflectionTypeGetKind,
    FnSpReflectionTypeGetName, FnSpReflectionTypeGetScalarType,
    FnSpReflectionTypeLayoutGetAlignment, FnSpReflectionTypeLayoutGetBindingType,
    FnSpReflectionTypeLayoutGetCategory, FnSpReflectionTypeLayoutGetElementTypeLayout,
    FnSpReflectionTypeLayoutGetFieldByIndex, FnSpReflectionTypeLayoutGetFieldCount,
    FnSpReflectionTypeLayoutGetSize, FnSpReflectionTypeLayoutGetType,
    FnSpReflectionVariableGetName, FnSpReflectionVariableGetType,
    FnSpReflectionVariableLayoutGetOffset, FnSpReflectionVariableLayoutGetSemanticIndex,
    FnSpReflectionVariableLayoutGetSemanticName, FnSpReflectionVariableLayoutGetTypeLayout,
    FnSpReflectionVariableLayoutGetVariable, FnSpSetOptimizationLevel,
    FnSpSetTargetFloatingPointMode, FnSpSetTargetProfile, SlangLayoutRules, SlangScalarType,
};
pub use helpers::{
    blob_get_data, blob_release, global_session_create_session, global_session_find_profile,
    global_session_release, session_create_compile_request, session_release,
};
pub use session::{
    IGlobalSession, IGlobalSessionVtable, ISession, ISessionVtable, ISlangBlob,
    PreprocessorMacroDesc, SessionDesc, SlangCompileRequest, SlangGlobalSessionDesc,
};
pub use types::{
    SLANG_FLOATING_POINT_MODE_PRECISE, SLANG_OPTIMIZATION_LEVEL_HIGH,
    SLANG_OPTIMIZATION_LEVEL_MAXIMAL, SLANG_OPTIMIZATION_LEVEL_NONE, SlangBindingType,
    SlangCompileTarget, SlangParameterCategory, SlangProfileID, SlangReflection,
    SlangReflectionEntryPoint, SlangReflectionParameter, SlangReflectionType,
    SlangReflectionTypeLayout, SlangReflectionVariableLayout, SlangResult, SlangSourceLanguage,
    SlangStage, SlangTypeKind, slang_succeeded,
};
