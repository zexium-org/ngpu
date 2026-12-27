use super::{SlangCompileTarget, SlangProfileID, SlangResult};
use crate::checked::sat_u32;
use std::ffi::c_void;
use std::os::raw::c_char;

/// Opaque session handle (deprecated C API)
pub type SlangSession = c_void;

/// Opaque global session handle (COM interface)
pub type IGlobalSession = c_void;

/// Opaque session handle (COM interface)
pub type ISession = c_void;

/// Slang API version
pub const SLANG_API_VERSION: u32 = 0;

// ============================================================================
// Session Description Structures (for COM API)
// ============================================================================

/// Preprocessor macro for session-level defines
#[repr(C)]
#[derive(Debug, Clone)]
pub struct PreprocessorMacroDesc {
    pub name: *const c_char,
    pub value: *const c_char,
}

/// Target description for code generation
#[repr(C)]
#[derive(Debug, Clone)]
pub struct TargetDesc {
    pub structure_size: usize,
    pub format: SlangCompileTarget,
    pub profile: SlangProfileID,
    pub flags: u32,
    pub floating_point_mode: i32,
    pub line_directive_mode: i32,
    pub force_glsl_scalar_buffer_layout: bool,
    pub compiler_option_entries: *const c_void,
    pub compiler_option_entry_count: u32,
}

impl Default for TargetDesc {
    fn default() -> Self {
        Self {
            structure_size: std::mem::size_of::<Self>(),
            format: SlangCompileTarget::Unknown,
            profile: 0,
            flags: 0,
            floating_point_mode: 0,
            line_directive_mode: 0,
            force_glsl_scalar_buffer_layout: false,
            compiler_option_entries: std::ptr::null(),
            compiler_option_entry_count: 0,
        }
    }
}

/// `slang::CompilerOptionValue` — one option value for [`CompilerOptionEntry`].
#[repr(C)]
#[derive(Debug, Clone)]
pub struct CompilerOptionValue {
    /// `CompilerOptionValueKind`: 0 = Int, 1 = String.
    pub kind: i32,
    pub int_value0: i32,
    pub int_value1: i32,
    pub string_value0: *const c_char,
    pub string_value1: *const c_char,
}

/// `slang::CompilerOptionEntry` — session/target-level compiler option
/// (`SessionDesc::compilerOptionEntries`).
#[repr(C)]
#[derive(Debug, Clone)]
pub struct CompilerOptionEntry {
    /// `CompilerOptionName` discriminant.
    pub name: i32,
    pub value: CompilerOptionValue,
}

impl CompilerOptionEntry {
    #[must_use]
    pub const fn int(name: i32, value: i32) -> Self {
        Self {
            name,
            value: CompilerOptionValue {
                kind: 0,
                int_value0: value,
                int_value1: 0,
                string_value0: std::ptr::null(),
                string_value1: std::ptr::null(),
            },
        }
    }
}

/// `CompilerOptionName::DebugInformation` (intValue0: `SlangDebugInfoLevel`).
pub const COMPILER_OPTION_DEBUG_INFORMATION: i32 = 44;

/// Slang matrix layout modes (matches `SlangMatrixLayoutMode` enum in slang.h).
/// Controls how `float4x4` in constant buffers is interpreted in memory.
pub const SLANG_MATRIX_LAYOUT_MODE_UNKNOWN: i32 = 0;
pub const SLANG_MATRIX_LAYOUT_ROW_MAJOR: i32 = 1;
pub const SLANG_MATRIX_LAYOUT_COLUMN_MAJOR: i32 = 2;

/// Session description for creating sessions with options.
/// This must match the C++ `SessionDesc` struct exactly (including padding).
#[repr(C)]
#[derive(Debug, Clone)]
pub struct SessionDesc {
    pub structure_size: usize,                             // size_t (8 bytes)
    pub targets: *const TargetDesc,                        // pointer (8 bytes)
    pub target_count: i64,                                 // SlangInt = int64_t (8 bytes)
    pub flags: u32,                                        // SessionFlags = uint32_t (4 bytes)
    pub default_matrix_layout_mode: i32,                   // SlangMatrixLayoutMode = int (4 bytes)
    pub search_paths: *const *const c_char,                // char const* const* (8 bytes)
    pub search_path_count: i64,                            // SlangInt = int64_t (8 bytes)
    pub preprocessor_macros: *const PreprocessorMacroDesc, // pointer (8 bytes)
    pub preprocessor_macro_count: i64,                     // SlangInt = int64_t (8 bytes)
    pub file_system: *const c_void,                        // ISlangFileSystem* (8 bytes)
    pub enable_effect_annotations: bool,                   // bool (1 byte)
    pub allow_glsl_syntax: bool,                           // bool (1 byte)
    _padding1: [u8; 6],                                    // padding to align next pointer
    pub compiler_option_entries: *const c_void,            // CompilerOptionEntry* (8 bytes)
    pub compiler_option_entry_count: u32,                  // uint32_t (4 bytes)
    pub skip_spirv_validation: bool,                       // bool (1 byte)
    _padding2: [u8; 3],                                    // padding to reach struct alignment
}

impl Default for SessionDesc {
    fn default() -> Self {
        Self {
            structure_size: std::mem::size_of::<Self>(),
            targets: std::ptr::null(),
            target_count: 0,
            flags: 0,
            default_matrix_layout_mode: SLANG_MATRIX_LAYOUT_COLUMN_MAJOR,
            search_paths: std::ptr::null(),
            search_path_count: 0,
            preprocessor_macros: std::ptr::null(),
            preprocessor_macro_count: 0,
            file_system: std::ptr::null(),
            enable_effect_annotations: false,
            allow_glsl_syntax: false,
            _padding1: [0; 6],
            compiler_option_entries: std::ptr::null(),
            compiler_option_entry_count: 0,
            skip_spirv_validation: false,
            _padding2: [0; 3],
        }
    }
}

/// Global session description
#[repr(C)]
#[derive(Debug, Clone)]
pub struct SlangGlobalSessionDesc {
    pub structure_size: u32,
    pub api_version: u32,
    pub min_language_version: u32,
    pub enable_glsl: bool,
    _padding: [u8; 3], // Padding after bool to align reserved array
    pub reserved: [u32; 16],
}

impl Default for SlangGlobalSessionDesc {
    fn default() -> Self {
        Self {
            structure_size: sat_u32(std::mem::size_of::<Self>()),
            api_version: SLANG_API_VERSION,
            min_language_version: 2025, // SLANG_LANGUAGE_VERSION_2025
            enable_glsl: false,
            _padding: [0; 3],
            reserved: [0; 16],
        }
    }
}

// ============================================================================
// COM Interface VTables
// ============================================================================

/// `IGlobalSession` vtable (COM-style)
/// The vtable layout must exactly match the C++ vtable order.
#[repr(C)]
pub struct IGlobalSessionVtable {
    // ISlangUnknown methods (3 methods)
    pub query_interface: unsafe extern "C" fn(
        this: *mut IGlobalSession,
        uuid: *const c_void,
        out_object: *mut *mut c_void,
    ) -> SlangResult,
    pub add_ref: unsafe extern "C" fn(this: *mut IGlobalSession) -> u32,
    pub release: unsafe extern "C" fn(this: *mut IGlobalSession) -> u32,
    // IGlobalSession methods
    pub create_session: unsafe extern "C" fn(
        this: *mut IGlobalSession,
        desc: *const SessionDesc,
        out_session: *mut *mut ISession,
    ) -> SlangResult,
    pub find_profile:
        unsafe extern "C" fn(this: *mut IGlobalSession, name: *const c_char) -> SlangProfileID,
    // ... more methods we don't need, but we need to know about them for vtable offset
}

/// `ISession` vtable (COM-style)
/// We need to include all methods up to createCompileRequest (vtable index 14)
#[repr(C)]
pub struct ISessionVtable {
    // ISlangUnknown methods (3 methods, indices 0-2)
    pub query_interface: unsafe extern "C" fn(
        this: *mut ISession,
        uuid: *const c_void,
        out_object: *mut *mut c_void,
    ) -> SlangResult,
    pub add_ref: unsafe extern "C" fn(this: *mut ISession) -> u32,
    pub release: unsafe extern "C" fn(this: *mut ISession) -> u32,
    // ISession methods (indices 3-13)
    pub get_global_session: *const c_void,              // 3
    pub load_module: *const c_void,                     // 4
    pub load_module_from_source: *const c_void,         // 5
    pub create_composite_component_type: *const c_void, // 6
    pub specialize_type: *const c_void,                 // 7
    pub get_type_layout: *const c_void,                 // 8
    pub get_container_type: *const c_void,              // 9
    pub get_dynamic_type: *const c_void,                // 10
    pub get_type_rtti_mangled_name: *const c_void,      // 11
    pub get_type_conformance_witness_mangled_name: *const c_void, // 12
    pub get_type_conformance_witness_sequential_id: *const c_void, // 13
    // createCompileRequest (index 14)
    pub create_compile_request: unsafe extern "C" fn(
        this: *mut ISession,
        out_compile_request: *mut *mut SlangCompileRequest,
    ) -> SlangResult,
}

/// Opaque compile request handle  
pub type SlangCompileRequest = c_void;

/// Opaque blob handle for output data
pub type ISlangBlob = c_void;
