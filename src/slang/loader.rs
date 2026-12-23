//! Dynamic library loading for Slang compiler.
//!
//! Handles finding and loading the Slang shared library across platforms.
//! Slang binaries are embedded at compile time and extracted to a cache directory.

use crate::error::Result;
use anyhow::Context;
use libloading::Library;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Once;

use super::ffi::{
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
use crate::{ngpu_event, ngpu_span};

// Include the generated embedded module from build.rs
include!(concat!(env!("OUT_DIR"), "/slang_embedded.rs"));

#[cfg(windows)]
#[link(name = "kernel32", kind = "dylib")]
unsafe extern "system" {
    fn SetDllDirectoryW(lp_path_name: *const u16) -> i32;
}

/// On Windows, dependent DLLs (`slang-glslang.dll`, `spirv-opt`, etc.) live next to the primary
/// Slang DLL, as does `dxcompiler.dll`, which Slang loads by name as its DXIL pass-through
/// compiler. `LoadLibraryW` does not search that directory unless we add it via
/// [`SetDllDirectoryW`] (see DLL search order).
#[cfg(windows)]
fn set_dll_directory_for_slang_dependencies(lib_path: &std::path::Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    let Some(dir) = lib_path.parent() else {
        return Ok(());
    };
    let mut wide: Vec<u16> = dir.as_os_str().encode_wide().collect();
    wide.push(0);
    let ok = unsafe { SetDllDirectoryW(wide.as_ptr()) };
    if ok == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Declares [`SlangSymbols`] and its loader from one table that pairs each field with the
/// exported symbol it resolves.
macro_rules! slang_symbols {
    ($($field:ident: $ty:ty = $symbol:literal,)+) => {
        /// Function pointers exported by the Slang shared library.
        ///
        /// Each pointer stays valid only while the [`Library`] it was resolved from remains loaded.
        /// [`SlangLibrary`] owns that library next to this table and exposes the table only by reference.
        pub struct SlangSymbols {
            $(pub $field: $ty,)+
        }

        impl SlangSymbols {
            /// Resolves every Slang entry point from `library`.
            ///
            /// # Safety
            /// `library` must be the Slang shared library, exporting each symbol with the C ABI signature
            /// declared by the matching field type, and must outlive every use of the returned pointers.
            unsafe fn load(library: &Library) -> Result<Self> {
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

/// Loaded Slang library with function pointers.
pub struct SlangLibrary {
    /// Keeps the shared object mapped for as long as `symbols` is reachable.
    _library: Library,
    symbols: SlangSymbols,
}

impl std::ops::Deref for SlangLibrary {
    type Target = SlangSymbols;

    fn deref(&self) -> &SlangSymbols {
        &self.symbols
    }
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

impl SlangLibrary {
    /// Load the Slang library.
    ///
    /// Search order:
    /// 1. `NGPU_SLANG_PATH` environment variable (user override)
    /// 2. Next to executable (bundled distribution)
    /// 3. Cache directory (extracted from embedded)
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn load() -> Result<Self> {
        Self::load_from_cache_dir(None)
    }

    /// [`Self::load`] with an explicit extraction cache directory, so tests
    /// can reproduce a corrupt CI cache without touching the real one.
    fn load_from_cache_dir(cache_override: Option<&Path>) -> Result<Self> {
        let _span = ngpu_span!("slang.library.load").entered();

        let (lib_path, from_cache) = Self::find_library(cache_override)?;
        let library = match Self::open_library(&lib_path) {
            Ok(library) => library,
            Err(error) if from_cache => {
                // A cache restored from CI artifacts can hold a truncated
                // library that passes existence checks but fails dlopen
                // ("file too short"). Force one re-extraction and retry;
                // if the cache directory itself cannot be repaired (full
                // disk, locked files), extract to a fresh directory instead
                // of surfacing the original dlopen error alone.
                tracing::warn!("Cached Slang library failed to load ({error:#}); re-extracting");
                match Self::ensure_cached_library(true, cache_override) {
                    Some(lib_path) => match Self::open_library(&lib_path) {
                        Ok(library) => library,
                        Err(retry_error) => Self::load_from_fresh_dir(&error, &retry_error)?,
                    },
                    None => Self::load_from_fresh_dir(&error, &error)?,
                }
            }
            Err(error) => return Err(error),
        };

        ngpu_event!(
            "slang.library.load",
            path = %lib_path.display(),
            success = true
        );

        // SAFETY: `SlangSymbols::load` resolves every symbol from `library`, which is moved into the
        // returned value and therefore outlives all copied function pointers.
        let symbols = unsafe { SlangSymbols::load(&library) }?;
        ngpu_event!("slang.ffi.symbols", loaded = true);

        Ok(Self {
            _library: library,
            symbols,
        })
    }

    /// Extract the embedded libraries to a fresh unique directory and load
    /// from there. Last resort when the cache directory cannot be repaired;
    /// the returned error chains every failure so CI logs show why repair
    /// did not work instead of only the first dlopen error.
    fn load_from_fresh_dir(
        first_error: &crate::error::NgpuError,
        retry_error: &crate::error::NgpuError,
    ) -> Result<Library> {
        let dir = std::env::temp_dir().join(format!(
            "ngpu-slang-{}-{}",
            SLANG_VERSION,
            std::process::id()
        ));
        let extracted = extract_files(&dir, SLANG_FILES, &Self::sentinel())
            .map_err(crate::error::NgpuError::from_backend)
            .and_then(|()| Self::open_library(&dir.join(SLANG_PRIMARY)));
        extracted.map_err(|fresh_error| {
            crate::error::NgpuError::from_backend(anyhow::anyhow!(
                "cached Slang library failed to load ({first_error:#}); \
                 re-extraction retry failed ({retry_error:#}); \
                 fresh-directory extraction failed ({fresh_error:#})"
            ))
        })
    }

    /// Open the Slang library at `lib_path`.
    fn open_library(lib_path: &Path) -> Result<Library> {
        tracing::info!("Loading Slang library from: {}", lib_path.display());

        #[cfg(windows)]
        set_dll_directory_for_slang_dependencies(lib_path)
            .with_context(|| {
                format!(
                    "SetDllDirectoryW failed for Slang dependency search ({})",
                    lib_path.display()
                )
            })
            .map_err(crate::error::NgpuError::from_backend)?;

        // Safety: We're loading a known library with a stable C ABI
        unsafe { Library::new(lib_path) }
            .with_context(|| format!("Failed to load Slang library from {}", lib_path.display()))
            .map_err(crate::error::NgpuError::from_backend)
    }

    /// Find the Slang library path, and whether it came from the extraction
    /// cache (the only source we may repair by re-extracting).
    ///
    /// Search order:
    /// 1. `NGPU_SLANG_PATH` environment variable (user override)
    /// 2. Next to executable (bundled distribution)
    /// 3. Cache directory (extracted from embedded binaries)
    fn find_library(cache_override: Option<&Path>) -> Result<(PathBuf, bool)> {
        // An explicit cache directory (tests reproducing a corrupt cache)
        // must go straight to the cache path: NGPU_SLANG_PATH/vendored
        // would load a different library and leave the cache unrepaired.
        if cache_override.is_none() {
            // 1. Check NGPU_SLANG_PATH environment variable (user override)
            if let Ok(path) = std::env::var("NGPU_SLANG_PATH") {
                let path = PathBuf::from(path);
                if path.exists() {
                    tracing::debug!("Using Slang from NGPU_SLANG_PATH: {}", path.display());
                    return Ok((path, false));
                }
                tracing::warn!("NGPU_SLANG_PATH set but file not found: {}", path.display());
            }

            // 2. Check vendored binaries next to executable
            if let Some(path) = Self::find_vendored_library() {
                tracing::debug!("Using Slang from executable directory: {}", path.display());
                return Ok((path, false));
            }
        }

        // 3. Check/extract from cache
        if let Some(path) = Self::ensure_cached_library(false, cache_override) {
            tracing::debug!("Using Slang from cache: {}", path.display());
            return Ok((path, true));
        }

        Err(crate::error::NgpuError::from_backend(anyhow::anyhow!(
            "Could not find or extract Slang library. Options:\n\
             1. Ensure slang is bundled next to the executable\n\
             2. Set NGPU_SLANG_PATH environment variable\n\
             3. Slang version {SLANG_VERSION} may not be embedded"
        )))
    }

    /// Find vendored library next to the executable.
    ///
    /// This is the happy path for distribution - Slang libraries should be
    /// copied alongside the executable.
    fn find_vendored_library() -> Option<PathBuf> {
        if let Ok(exe_path) = std::env::current_exe()
            && let Some(exe_dir) = exe_path.parent()
        {
            let path = exe_dir.join(SLANG_PRIMARY);
            if path.exists() {
                return Some(path);
            }
        }
        None
    }

    /// Get the cache directory for Slang libraries.
    ///
    /// Returns platform-idiomatic cache directory:
    /// - Windows: %LOCALAPPDATA%\ngpu\slang\{version}\
    /// - Linux: ~/.cache/ngpu/slang/{version}/
    /// - macOS: ~/Library/Caches/ngpu/slang/{version}/
    fn cache_dir() -> Option<PathBuf> {
        if SLANG_VERSION.is_empty() {
            return None;
        }
        let base = std::env::var_os("NGPU_CACHE_DIR")
            .map(PathBuf::from)
            .or_else(dirs::cache_dir)
            .or_else(|| Some(std::env::temp_dir().join("ngpu-cache")));
        base.map(|d| {
            let mut p = d.join("ngpu").join("slang").join(SLANG_VERSION);
            if !SLANG_EMBED_PLATFORM.is_empty() {
                p.push(SLANG_EMBED_PLATFORM);
            }
            p
        })
    }

    /// Ensure Slang libraries are extracted to the cache directory.
    ///
    /// With `force`, re-extract even if the cache looks valid; used to repair
    /// a cache whose library failed to load. Returns the path to the primary
    /// library if successful.
    fn ensure_cached_library(force: bool, cache_override: Option<&Path>) -> Option<PathBuf> {
        // Cache is missing or stale — extract. Multiple processes (e.g. nextest
        // workers) may race here; extract_to_cache uses PID-unique temp files so
        // concurrent extractions don't interfere with each other.
        static EXTRACT_ONCE: Once = Once::new();
        if SLANG_FILES.is_empty() {
            tracing::debug!("No embedded Slang binaries available");
            return None;
        }

        let cache_dir = match cache_override {
            Some(dir) => dir.to_owned(),
            None => Self::cache_dir()?,
        };
        let primary_path = cache_dir.join(SLANG_PRIMARY);

        if !force && cache_is_valid(&cache_dir, SLANG_FILES, &Self::sentinel()) {
            return Some(primary_path);
        }

        // EXTRACT_ONCE guards only the real cache; an override directory
        // must extract even if a normal load already consumed the Once.
        let extract_result = if force || cache_override.is_some() {
            Self::extract_to_cache(&cache_dir)
        } else {
            let mut result = Ok(());
            EXTRACT_ONCE.call_once(|| {
                result = Self::extract_to_cache(&cache_dir);
            });
            result
        };

        if let Err(ref e) = extract_result {
            tracing::warn!("Slang extraction failed: {e:#}");
        }

        // Even if *our* extraction failed, another process may have succeeded.
        if cache_is_valid(&cache_dir, SLANG_FILES, &Self::sentinel()) {
            Some(primary_path)
        } else {
            None
        }
    }

    fn sentinel() -> String {
        let mut sentinel = SLANG_VERSION.to_owned();
        for (filename, _) in SLANG_FILES {
            sentinel.push('\n');
            sentinel.push_str(filename);
        }
        sentinel
    }

    /// Extract all embedded Slang files to the cache directory.
    fn extract_to_cache(cache_dir: &Path) -> Result<()> {
        tracing::info!(
            "Extracting Slang {} to cache: {}",
            SLANG_VERSION,
            cache_dir.display()
        );

        extract_files(cache_dir, SLANG_FILES, &Self::sentinel())
            .map_err(crate::error::NgpuError::from_backend)?;

        ngpu_event!(
            "slang.cache.extracted",
            version = SLANG_VERSION,
            path = %cache_dir.display(),
            file_count = SLANG_FILES.len()
        );

        Ok(())
    }
}

/// Whether the cache at `cache_dir` holds exactly `files`.
///
/// The sentinel must match the embedded version and file set, so adding a
/// library (e.g. DXC on Windows) re-extracts instead of reusing a cache that
/// lacks it. Every file's size must also match the embedded bytes: a cache
/// restored from CI artifacts can contain a truncated library that exists
/// and carries a valid sentinel yet fails dlopen with "file too short".
fn cache_is_valid(cache_dir: &Path, files: &[(&str, &[u8])], sentinel: &str) -> bool {
    let sentinel_matches =
        fs::read_to_string(cache_dir.join("version.txt")).is_ok_and(|v| v.trim() == sentinel);
    sentinel_matches
        && files.iter().all(|(filename, bytes)| {
            fs::metadata(cache_dir.join(filename))
                .is_ok_and(|m| m.len() == u64::try_from(bytes.len()).unwrap_or(u64::MAX))
        })
}

/// Extract `files` into `cache_dir`, writing the sentinel last so a partial
/// extraction never leaves a valid marker.
fn extract_files(cache_dir: &Path, files: &[(&str, &[u8])], sentinel: &str) -> anyhow::Result<()> {
    fs::create_dir_all(cache_dir)
        .with_context(|| format!("Failed to create cache directory: {}", cache_dir.display()))?;

    // PID-scoped temp names avoid conflicts when multiple processes extract
    // concurrently (e.g. cargo-nextest parallel workers).
    let pid = std::process::id();
    for (filename, bytes) in files {
        let dest_path = cache_dir.join(filename);
        let temp_path = cache_dir.join(format!("{filename}.{pid}.tmp"));

        write_synced(&temp_path, bytes)
            .with_context(|| format!("Failed to write Slang library: {}", temp_path.display()))?;

        // rename is atomic on POSIX; on Windows it replaces the target.
        if let Err(first_error) = fs::rename(&temp_path, &dest_path) {
            let dest_size_ok = fs::metadata(&dest_path)
                .is_ok_and(|m| m.len() == u64::try_from(bytes.len()).unwrap_or(u64::MAX));
            if dest_size_ok {
                // Another process already placed the same file.
                let _ = fs::remove_file(&temp_path);
                tracing::debug!("Extracted by another process: {filename}");
                continue;
            }
            // The destination is corrupt (e.g. truncated by a cache restore)
            // or locked. Remove it and retry once instead of keeping it.
            let _ = fs::remove_file(&dest_path);
            fs::rename(&temp_path, &dest_path).with_context(|| {
                format!(
                    "Failed to rename {} to {} (first attempt: {first_error})",
                    temp_path.display(),
                    dest_path.display()
                )
            })?;
        }
        tracing::debug!("Extracted: {filename} ({} bytes)", bytes.len());
    }

    let sentinel_tmp = cache_dir.join(format!("version.{pid}.txt"));
    write_synced(&sentinel_tmp, sentinel.as_bytes())
        .context("Failed to write Slang version sentinel")?;
    let sentinel_path = cache_dir.join("version.txt");
    if fs::rename(&sentinel_tmp, &sentinel_path).is_err() {
        let _ = fs::remove_file(&sentinel_path);
        fs::rename(&sentinel_tmp, &sentinel_path)
            .context("Failed to place Slang version sentinel")?;
    }

    Ok(())
}

/// Write `bytes` to `path` and fsync before returning, so a rename never
/// publishes a file whose contents are still only in flight.
fn write_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = fs::File::create(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

#[cfg(test)]
mod tests {
    use super::{cache_is_valid, extract_files};
    use std::fs;
    use std::path::PathBuf;

    fn temp_cache(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ngpu-slang-cache-test-{name}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn truncated_cached_library_is_invalid_and_repaired() {
        let dir = temp_cache("truncated");
        let files: &[(&str, &[u8])] = &[
            ("libslang-compiler.so", b"full library bytes"),
            ("libslang.so", b"other"),
        ];
        let sentinel = "1.0\nlibslang-compiler.so\nlibslang.so";

        extract_files(&dir, files, sentinel).expect("extract");
        assert!(cache_is_valid(&dir, files, sentinel));

        // Simulate a CI cache restore truncating the primary library while
        // leaving the sentinel intact.
        fs::write(dir.join("libslang-compiler.so"), b"full").expect("truncate");
        assert!(!cache_is_valid(&dir, files, sentinel));

        extract_files(&dir, files, sentinel).expect("re-extract");
        assert!(cache_is_valid(&dir, files, sentinel));
        assert_eq!(
            fs::read(dir.join("libslang-compiler.so")).expect("read"),
            b"full library bytes"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_repairs_truncated_cache_with_old_sentinel() {
        use super::{SLANG_FILES, SLANG_PRIMARY, SLANG_VERSION, SlangLibrary};
        if SLANG_FILES.is_empty() {
            return;
        }
        let dir = temp_cache("load-repair");
        fs::create_dir_all(&dir).expect("create cache dir");
        // Exact CI scenario: sentinel from an older extraction (version
        // only, no file list) and a truncated primary library.
        fs::write(dir.join("version.txt"), SLANG_VERSION).expect("old sentinel");
        fs::write(dir.join(SLANG_PRIMARY), b"truncated").expect("truncate primary");

        let library = SlangLibrary::load_from_cache_dir(Some(&dir))
            .expect("load must repair the truncated cache");
        drop(library);
        assert!(super::cache_is_valid(
            &dir,
            SLANG_FILES,
            &SlangLibrary::sentinel()
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_file_and_stale_sentinel_are_invalid() {
        let dir = temp_cache("missing");
        let files: &[(&str, &[u8])] = &[("libslang.so", b"bytes")];

        extract_files(&dir, files, "1.0\nlibslang.so").expect("extract");
        assert!(!cache_is_valid(&dir, files, "2.0\nlibslang.so"));

        fs::remove_file(dir.join("libslang.so")).expect("remove");
        assert!(!cache_is_valid(&dir, files, "1.0\nlibslang.so"));

        let _ = fs::remove_dir_all(&dir);
    }
}
