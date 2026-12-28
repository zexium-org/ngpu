use crate::error::Result;
use anyhow::Context;
use libloading::Library;
use std::path::{Path, PathBuf};
use std::sync::Once;

use super::cache::{cache_is_valid, extract_files};
use super::symbols::SlangSymbols;
use super::{SLANG_EMBED_PLATFORM, SLANG_FILES, SLANG_PRIMARY, SLANG_VERSION};
use crate::{ngpu_event, ngpu_span};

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
    pub(super) fn load_from_cache_dir(cache_override: Option<&Path>) -> Result<Self> {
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

    pub(super) fn sentinel() -> String {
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
