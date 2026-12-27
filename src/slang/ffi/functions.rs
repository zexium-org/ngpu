use super::{
    IGlobalSession, ISlangBlob, SlangCompileRequest, SlangGlobalSessionDesc, SlangProfileID,
    SlangReflection, SlangReflectionEntryPoint, SlangReflectionParameter, SlangReflectionType,
    SlangReflectionTypeLayout, SlangReflectionVariableLayout, SlangResult, SlangSession,
};
use std::ffi::c_void;
use std::os::raw::{c_char, c_int};

/// Function pointer types for dynamic loading
pub type FnSpCreateSession = unsafe extern "C" fn(deprecated: *const c_char) -> *mut SlangSession;
pub type FnSpDestroySession = unsafe extern "C" fn(session: *mut SlangSession);
pub type FnSpCreateCompileRequest =
    unsafe extern "C" fn(session: *mut SlangSession) -> *mut SlangCompileRequest;
pub type FnSpDestroyCompileRequest = unsafe extern "C" fn(request: *mut SlangCompileRequest);
pub type FnSpSetCodeGenTarget =
    unsafe extern "C" fn(request: *mut SlangCompileRequest, target: c_int);
pub type FnSpAddCodeGenTarget =
    unsafe extern "C" fn(request: *mut SlangCompileRequest, target: c_int) -> c_int;
pub type FnSpSetTargetProfile =
    unsafe extern "C" fn(request: *mut SlangCompileRequest, target_index: c_int, profile: c_int);
pub type FnSpSetTargetFloatingPointMode =
    unsafe extern "C" fn(request: *mut SlangCompileRequest, target_index: c_int, mode: c_int);
/// Find a profile by name (e.g., "`sm_6_6`") - uses the global session
pub type FnSpFindProfile =
    unsafe extern "C" fn(session: *mut SlangSession, name: *const c_char) -> SlangProfileID;
pub type FnSpAddTranslationUnit = unsafe extern "C" fn(
    request: *mut SlangCompileRequest,
    language: c_int,
    name: *const c_char,
) -> c_int;
pub type FnSpAddTranslationUnitSourceString = unsafe extern "C" fn(
    request: *mut SlangCompileRequest,
    translation_unit_index: c_int,
    path: *const c_char,
    source: *const c_char,
);
pub type FnSpAddSearchPath =
    unsafe extern "C" fn(request: *mut SlangCompileRequest, path: *const c_char);
pub type FnSpAddPreprocessorDefine = unsafe extern "C" fn(
    request: *mut SlangCompileRequest,
    key: *const c_char,
    value: *const c_char,
);
pub type FnSpAddEntryPoint = unsafe extern "C" fn(
    request: *mut SlangCompileRequest,
    translation_unit_index: c_int,
    name: *const c_char,
    stage: c_int,
) -> c_int;
pub type FnSpSetOptimizationLevel =
    unsafe extern "C" fn(request: *mut SlangCompileRequest, level: c_int);
pub type FnSpCompile = unsafe extern "C" fn(request: *mut SlangCompileRequest) -> SlangResult;
pub type FnSpGetDiagnosticOutput =
    unsafe extern "C" fn(request: *mut SlangCompileRequest) -> *const c_char;
pub type FnSpGetEntryPointCodeBlob = unsafe extern "C" fn(
    request: *mut SlangCompileRequest,
    entry_point_index: c_int,
    target_index: c_int,
    out_blob: *mut *mut ISlangBlob,
) -> SlangResult;
pub type FnSpGetTargetCodeBlob = unsafe extern "C" fn(
    request: *mut SlangCompileRequest,
    target_index: c_int,
    out_blob: *mut *mut ISlangBlob,
) -> SlangResult;
/// Container formats for `spSetOutputContainerFormat` (matches `SlangContainerFormat`).
pub const SLANG_CONTAINER_FORMAT_NONE: c_int = 0;
pub const SLANG_CONTAINER_FORMAT_SLANG_MODULE: c_int = 1;
pub type FnSpSetOutputContainerFormat =
    unsafe extern "C" fn(request: *mut SlangCompileRequest, format: c_int);
/// The serialized `.slang-module` container (front-end IR + debug info) after `spCompile`.
pub type FnSpGetContainerCode = unsafe extern "C" fn(
    request: *mut SlangCompileRequest,
    out_blob: *mut *mut ISlangBlob,
) -> SlangResult;
/// Apply `slangc`-style options to a request. Even an empty argument list matters: the
/// option parser's finalization enables IR emission when the request has no code-gen target.
pub type FnSpProcessCommandLineArguments = unsafe extern "C" fn(
    request: *mut SlangCompileRequest,
    args: *const *const c_char,
    arg_count: c_int,
) -> SlangResult;
pub type FnSpSetTargetFlags =
    unsafe extern "C" fn(request: *mut SlangCompileRequest, target_index: c_int, flags: u32);
// New COM-style API function pointers
pub type FnSlangCreateGlobalSession2 = unsafe extern "C" fn(
    desc: *const SlangGlobalSessionDesc,
    out_global_session: *mut *mut IGlobalSession,
) -> SlangResult;

// ============================================================================
// Reflection API function pointer types
// ============================================================================

/// Get reflection data from a compile request (call after spCompile succeeds)
pub type FnSpGetReflection =
    unsafe extern "C" fn(request: *mut SlangCompileRequest) -> *mut SlangReflection;

/// Layout rules for [`FnSpReflectionGetTypeLayout`] (matches `SlangLayoutRules` in slang.h).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlangLayoutRules {
    Default = 0,
    MetalArgumentBufferTier2 = 1,
}

/// Find a named type in the compiled program's reflection.
pub type FnSpReflectionFindTypeByName = unsafe extern "C" fn(
    reflection: *mut SlangReflection,
    name: *const c_char,
) -> *mut SlangReflectionType;

/// Get the memory layout of a type under the given rules.
pub type FnSpReflectionGetTypeLayout = unsafe extern "C" fn(
    reflection: *mut SlangReflection,
    reflection_type: *mut SlangReflectionType,
    rules: SlangLayoutRules,
) -> *mut SlangReflectionTypeLayout;

/// Get the number of parameters in the program
pub type FnSpReflectionGetParameterCount =
    unsafe extern "C" fn(reflection: *mut SlangReflection) -> c_int;

/// Get a parameter by index
pub type FnSpReflectionGetParameterByIndex = unsafe extern "C" fn(
    reflection: *mut SlangReflection,
    index: c_int,
) -> *mut SlangReflectionParameter;

/// Get the type layout of a variable layout (parameter)
/// Note: In Slang, parameters are `VariableLayouts`
pub type FnSpReflectionParameterGetTypeLayout =
    unsafe extern "C" fn(
        var_layout: *mut SlangReflectionVariableLayout,
    ) -> *mut SlangReflectionTypeLayout;

/// Get the underlying variable from a variable layout
pub type FnSpReflectionVariableLayoutGetVariable =
    unsafe extern "C" fn(
        var_layout: *mut SlangReflectionVariableLayout,
    ) -> *mut SlangReflectionVariable;

/// Opaque reflection variable handle
pub type SlangReflectionVariable = c_void;

/// Get the name of a variable
pub type FnSpReflectionVariableGetName =
    unsafe extern "C" fn(variable: *mut SlangReflectionVariable) -> *const c_char;

/// Get the binding index for a parameter
pub type FnSpReflectionParameterGetBindingIndex =
    unsafe extern "C" fn(parameter: *mut SlangReflectionParameter) -> c_int;

/// Get the binding space/set for a parameter  
pub type FnSpReflectionParameterGetBindingSpace =
    unsafe extern "C" fn(parameter: *mut SlangReflectionParameter) -> c_int;

/// Get the size of a type layout in bytes
pub type FnSpReflectionTypeLayoutGetSize =
    unsafe extern "C" fn(type_layout: *mut SlangReflectionTypeLayout, category: c_int) -> usize;

/// Get the stride of a type layout (for arrays/buffers)
pub type FnSpReflectionTypeLayoutGetStride =
    unsafe extern "C" fn(type_layout: *mut SlangReflectionTypeLayout, category: c_int) -> usize;

/// Get the alignment of a type layout
pub type FnSpReflectionTypeLayoutGetAlignment =
    unsafe extern "C" fn(type_layout: *mut SlangReflectionTypeLayout, category: c_int) -> usize;

/// Get the number of fields in a struct type layout
pub type FnSpReflectionTypeLayoutGetFieldCount =
    unsafe extern "C" fn(type_layout: *mut SlangReflectionTypeLayout) -> c_int;

/// Get a field by index from a type layout
pub type FnSpReflectionTypeLayoutGetFieldByIndex =
    unsafe extern "C" fn(
        type_layout: *mut SlangReflectionTypeLayout,
        index: c_int,
    ) -> *mut SlangReflectionVariableLayout;

/// Get the type from a type layout
pub type FnSpReflectionTypeLayoutGetType =
    unsafe extern "C" fn(type_layout: *mut SlangReflectionTypeLayout) -> *mut SlangReflectionType;

/// Get the kind of a type
pub type FnSpReflectionTypeGetKind = unsafe extern "C" fn(type_: *mut SlangReflectionType) -> c_int;

/// Get the name of a type
pub type FnSpReflectionTypeGetName =
    unsafe extern "C" fn(type_: *mut SlangReflectionType) -> *const c_char;

/// Get the element type layout (for arrays, buffers, parameter blocks)
pub type FnSpReflectionTypeLayoutGetElementTypeLayout =
    unsafe extern "C" fn(
        type_layout: *mut SlangReflectionTypeLayout,
    ) -> *mut SlangReflectionTypeLayout;

/// Get the type layout of a variable layout (field)
pub type FnSpReflectionVariableLayoutGetTypeLayout =
    unsafe extern "C" fn(
        var_layout: *mut SlangReflectionVariableLayout,
    ) -> *mut SlangReflectionTypeLayout;

/// Get the offset of a variable layout within its container
pub type FnSpReflectionVariableLayoutGetOffset =
    unsafe extern "C" fn(var_layout: *mut SlangReflectionVariableLayout, category: c_int) -> usize;

/// Get the binding type of a type layout (for resources)
pub type FnSpReflectionTypeLayoutGetBindingType =
    unsafe extern "C" fn(type_layout: *mut SlangReflectionTypeLayout) -> c_int;

/// Get the category of a type layout
pub type FnSpReflectionTypeLayoutGetCategory =
    unsafe extern "C" fn(type_layout: *mut SlangReflectionTypeLayout) -> c_int;

/// Slang scalar type (matches `SlangScalarType` in slang.h).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlangScalarType {
    None = 0,
    Void = 1,
    Bool = 2,
    Int32 = 3,
    Uint32 = 4,
    Int64 = 5,
    Uint64 = 6,
    Float16 = 7,
    Float32 = 8,
    Float64 = 9,
    Int8 = 10,
    Uint8 = 11,
    Int16 = 12,
    Uint16 = 13,
}

pub type FnSpReflectionGetEntryPointCount =
    unsafe extern "C" fn(reflection: *mut SlangReflection) -> usize;
pub type FnSpReflectionGetEntryPointByIndex =
    unsafe extern "C" fn(
        reflection: *mut SlangReflection,
        index: usize,
    ) -> *mut SlangReflectionEntryPoint;
pub type FnSpReflectionEntryPointGetName =
    unsafe extern "C" fn(entry: *mut SlangReflectionEntryPoint) -> *const c_char;
pub type FnSpReflectionEntryPointGetParameterCount =
    unsafe extern "C" fn(entry: *mut SlangReflectionEntryPoint) -> u32;
pub type FnSpReflectionEntryPointGetParameterByIndex =
    unsafe extern "C" fn(
        entry: *mut SlangReflectionEntryPoint,
        index: u32,
    ) -> *mut SlangReflectionVariableLayout;
pub type FnSpReflectionEntryPointGetResultVarLayout =
    unsafe extern "C" fn(
        entry: *mut SlangReflectionEntryPoint,
    ) -> *mut SlangReflectionVariableLayout;
pub type FnSpReflectionEntryPointGetStage =
    unsafe extern "C" fn(entry: *mut SlangReflectionEntryPoint) -> c_int;
pub type FnSpReflectionVariableLayoutGetSemanticName =
    unsafe extern "C" fn(var_layout: *mut SlangReflectionVariableLayout) -> *const c_char;
pub type FnSpReflectionVariableLayoutGetSemanticIndex =
    unsafe extern "C" fn(var_layout: *mut SlangReflectionVariableLayout) -> usize;
pub type FnSpReflectionTypeGetElementType =
    unsafe extern "C" fn(type_: *mut SlangReflectionType) -> *mut SlangReflectionType;
pub type FnSpReflectionTypeGetColumnCount =
    unsafe extern "C" fn(type_: *mut SlangReflectionType) -> u32;
pub type FnSpReflectionTypeGetScalarType =
    unsafe extern "C" fn(type_: *mut SlangReflectionType) -> c_int;
pub type FnSpReflectionTypeGetFieldCount =
    unsafe extern "C" fn(type_: *mut SlangReflectionType) -> u32;
pub type FnSpReflectionTypeGetFieldByIndex = unsafe extern "C" fn(
    type_: *mut SlangReflectionType,
    index: u32,
) -> *mut SlangReflectionVariable;
pub type FnSpReflectionVariableGetType =
    unsafe extern "C" fn(variable: *mut SlangReflectionVariable) -> *mut SlangReflectionType;
