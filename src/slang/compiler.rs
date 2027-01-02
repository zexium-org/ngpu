//! High-level Slang compiler API.
//!
//! Provides a safe, ergonomic interface for compiling Slang shaders.

use crate::checked::sat_u32;
use crate::error::Result;
use crate::sync::MutexExt;
use anyhow::Context;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::ptr;
use std::sync::{Arc, Mutex};

/// Serializes Slang global-session create/destroy and compilation.
///
/// Parallel `Instance::new` / `release_idle_shader_compiler` paths can otherwise
/// call `create_global_session` and `global_session_release` concurrently and SIGSEGV.
static SLANG_PROCESS_LOCK: Mutex<()> = Mutex::new(());

use super::ffi::{
    IGlobalSession, ISession, ISlangBlob, PreprocessorMacroDesc, SLANG_FLOATING_POINT_MODE_PRECISE,
    SLANG_OPTIMIZATION_LEVEL_HIGH, SLANG_OPTIMIZATION_LEVEL_MAXIMAL, SLANG_OPTIMIZATION_LEVEL_NONE,
    SessionDesc, SlangBindingType, SlangCompileRequest, SlangCompileTarget, SlangGlobalSessionDesc,
    SlangLayoutRules, SlangParameterCategory, SlangReflection, SlangReflectionParameter,
    SlangReflectionType, SlangReflectionTypeLayout, SlangSourceLanguage, SlangStage, SlangTypeKind,
    blob_get_data, blob_release, global_session_create_session, global_session_find_profile,
    global_session_release, session_create_compile_request, session_release, slang_succeeded,
};
use super::loader::SlangLibrary;
use super::virtual_main::effective_slang_source_for_compile;
use crate::types::{OptimizationLevel, ResourceCategory};
use crate::{ngpu_event, ngpu_span};

// ============================================================================

mod compile;
mod extract;
mod parameter_block;
mod reflect;
mod session;
mod session_desc;
mod types;

#[cfg(test)]
mod tests_a;
#[cfg(test)]
mod tests_b;
#[cfg(test)]
mod tests_c;
#[cfg(test)]
mod tests_d;

pub use session::SlangCompiler;
pub use types::{
    CompiledShader, CompiledShaderWithReflection, FieldLayout, OwnedLayoutCheck,
    ParameterBlockLayout, ResourceKind, ShaderReflection, ShaderTarget, builtin_type_stride,
};
// `pub` only so `api` can re-export these at `api::...`; the
// `compiler` module itself is `pub(crate)`.
pub use types::{LayoutCheck, StructFieldLayout, StructLayout};
