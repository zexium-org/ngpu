//! Shader library system for reusable Slang modules.
//!
//! Shader libraries provide a way to package and distribute reusable Slang shader code.
//! Libraries are registered with a [`Runtime`](crate::api::Runtime) and are automatically available for
//! `import` statements in shaders.
//!
//! # Built-in Library
//!
//! Ngpu ships with the `ngpu` library, which is automatically registered:
//!
//! ```slang
//! import ngpu;
//!
//! [shader("vertex")]
//! FullscreenVarying vs_main(FullscreenVertex input) {
//!     return vs_fullscreen(input);
//! }
//! ```
//!
//! # Custom Libraries
//!
//! You can create and register your own libraries:
//!
//! ```rust,ignore
//! use ngpu::api::ShaderLibrary;
//!
//! let my_lib = ShaderLibrary::from_source("myutils", r#"
//!     module myutils;
//!     public float3 custom_effect(float2 uv) { return float3(uv, 0.5); }
//! "#);
//!
//! device.register_library(my_lib)?;
//! ```

use crate::error::Result;
use crate::slang::GpuType;
use anyhow::Context;
use std::collections::HashMap;
use std::path::Path;

/// A shader library containing reusable Slang modules.
///
/// Libraries are named collections of Slang source files that can be imported
/// by other shaders. The library name becomes the import name in Slang code.
///
/// # Example
///
/// ```rust
/// use ngpu::api::ShaderLibrary;
///
/// // Create a simple single-module library
/// let lib = ShaderLibrary::from_source("mylib", r#"
///     module mylib;
///     public float3 my_func() { return float3(1, 0, 0); }
/// "#);
///
/// // The library can now be imported in shaders:
/// // import mylib;
/// // float3 color = my_func();
/// ```
#[derive(Debug, Clone)]
pub struct ShaderLibrary {
    name: String,
    /// Map of module path to source code
    /// The primary module uses the library name as key
    /// Sub-modules use paths like "libname/submodule"
    modules: HashMap<String, String>,
}

impl ShaderLibrary {
    /// Create a library from a single source string.
    ///
    /// This is the simplest way to create a library with a single module.
    /// The source should start with `module <name>;`.
    ///
    /// # Example
    ///
    /// ```rust
    /// use ngpu::api::ShaderLibrary;
    ///
    /// let lib = ShaderLibrary::from_source("effects", r#"
    ///     module effects;
    ///     public float3 glow(float intensity) { return float3(intensity, intensity, 0); }
    /// "#);
    /// ```
    #[must_use]
    pub fn from_source(name: &str, source: &str) -> Self {
        let mut modules = HashMap::new();
        modules.insert(name.to_string(), source.to_string());
        Self {
            name: name.to_string(),
            modules,
        }
    }

    /// Create a library after injecting Slang declarations generated from Rust GPU types.
    ///
    /// Use this when a shared module references a type whose ABI is owned by Rust
    /// ([`gpu_struct!`](crate::gpu_struct)). The generated structs are prepended before `source`.
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn from_source_with_gpu_types(
        name: &str,
        source: &str,
        gpu_types: &[GpuType<'_>],
    ) -> Result<Self> {
        let mut generated = String::new();
        let mut seen = std::collections::HashSet::with_capacity(gpu_types.len());
        for gpu_type in gpu_types {
            if !seen.insert(gpu_type.type_name) {
                return Err(crate::error::NgpuError::Validation(format!(
                    "duplicate generated GpuType `{}`",
                    gpu_type.type_name
                )));
            }
            generated.push_str(&gpu_type.to_slang_source()?);
            generated.push('\n');
        }
        if !generated.is_empty() {
            generated.push_str("#line 1\n");
        }
        generated.push_str(source);
        Ok(Self::from_source(name, &generated))
    }

    /// Create a library from multiple embedded source strings.
    ///
    /// Use this for libraries with multiple modules (primary + sub-modules).
    /// The first entry should be the primary module with key equal to the library name.
    ///
    /// # Example
    ///
    /// ```rust
    /// use ngpu::api::ShaderLibrary;
    ///
    /// let lib = ShaderLibrary::from_embedded("mylib", &[
    ///     ("mylib", "module mylib; __include \"mylib/utils\";"),
    ///     ("mylib/utils", "implementing mylib; public float helper() { return 1.0; }"),
    /// ]);
    /// ```
    #[must_use]
    pub fn from_embedded(name: &str, modules: &[(&str, &str)]) -> Self {
        let modules = modules
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Self {
            name: name.to_string(),
            modules,
        }
    }

    /// Create a library from a directory on the filesystem.
    ///
    /// Scans the directory for `.slang` files and includes them as modules.
    /// The primary module should be `<name>.slang` in the directory.
    ///
    /// # Directory Structure
    ///
    /// ```text
    /// mylib/
    /// ├── mylib.slang        # Primary module: `module mylib;`
    /// └── mylib/
    ///     ├── utils.slang    # Sub-module: `implementing mylib;`
    ///     └── effects.slang  # Sub-module: `implementing mylib;`
    /// ```
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use ngpu::api::ShaderLibrary;
    /// use std::path::Path;
    ///
    /// let lib = ShaderLibrary::from_directory("mylib", Path::new("shaders/mylib"))?;
    /// # Ok::<(), ngpu::api::NgpuError>(())
    /// ```
    ///
    /// # Errors
    /// Returns an error if the operation fails.
    pub fn from_directory(name: &str, path: &Path) -> Result<Self> {
        let mut modules = HashMap::new();

        let primary_path = path.join(format!("{name}.slang"));
        let primary_source = std::fs::read_to_string(&primary_path)
            .with_context(|| format!("Failed to read primary module: {}", primary_path.display()))
            .map_err(crate::error::NgpuError::from_backend)?;
        modules.insert(name.to_string(), primary_source);

        let subdir = path.join(name);
        if subdir.is_dir() {
            Self::read_submodules(&mut modules, name, &subdir)?;
        }

        Ok(Self {
            name: name.to_string(),
            modules,
        })
    }

    fn read_submodules(
        modules: &mut HashMap<String, String>,
        prefix: &str,
        dir: &Path,
    ) -> Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();

            if path.is_file() && path.extension().is_some_and(|e| e == "slang") {
                let stem = path
                    .file_stem()
                    .with_context(|| format!("Path has no file_stem: {}", path.display()))
                    .map_err(crate::error::NgpuError::from_backend)?
                    .to_string_lossy();
                let module_name = format!("{prefix}/{stem}");
                let source = std::fs::read_to_string(&path)
                    .with_context(|| format!("Failed to read module: {}", path.display()))
                    .map_err(crate::error::NgpuError::from_backend)?;
                modules.insert(module_name, source);
            } else if path.is_dir() {
                let dir_name = path
                    .file_name()
                    .with_context(|| format!("Path has no file_name: {}", path.display()))
                    .map_err(crate::error::NgpuError::from_backend)?
                    .to_string_lossy();
                let new_prefix = format!("{prefix}/{dir_name}");
                Self::read_submodules(modules, &new_prefix, &path)?;
            }
        }
        Ok(())
    }

    /// Get the library name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Get all module sources in this library.
    #[must_use]
    pub const fn modules(&self) -> &HashMap<String, String> {
        &self.modules
    }

    /// Get source for a specific module path.
    #[must_use]
    pub fn get_module(&self, path: &str) -> Option<&str> {
        self.modules.get(path).map(std::string::String::as_str)
    }

    /// Check if this library contains a module.
    #[must_use]
    pub fn has_module(&self, path: &str) -> bool {
        self.modules.contains_key(path)
    }

    /// The built-in Ngpu shader library (experimental).
    ///
    /// **⚠️ EXPERIMENTAL**: This library's API is unstable and may change
    /// significantly in future versions as we learn what abstractions work best.
    ///
    /// Provides common utilities for shader development:
    /// - Math functions: `hash`, `center_uv`, `scale_uv`, `PI`, `TAU`
    /// - Color utilities: `rainbow`, `palette`, `hsv_to_rgb`
    /// - Vertex formats: `FullscreenVertex`, `ColoredVertex`
    /// - Vertex shaders: `vs_fullscreen`, `vs_colored`
    ///
    /// # Example
    ///
    /// ```slang
    /// import ngpu_std;
    ///
    /// [shader("vertex")]
    /// FullscreenVarying vs_main(FullscreenVertex input) {
    ///     return vs_fullscreen(input);
    /// }
    ///
    /// [shader("fragment")]
    /// float4 fs_main(FullscreenVarying input) : SV_Target {
    ///     float2 uv = center_uv(input.uv);
    ///     return float4(rainbow(uv.x), 1.0);
    /// }
    /// ```
    #[must_use]
    pub fn ngpu_std() -> Self {
        Self::from_embedded(
            "ngpu_std",
            &[
                ("ngpu_std", include_str!("../shaders/ngpu_std.slang")),
                (
                    "ngpu_std/math",
                    include_str!("../shaders/ngpu_std/math.slang"),
                ),
                (
                    "ngpu_std/color",
                    include_str!("../shaders/ngpu_std/color.slang"),
                ),
                (
                    "ngpu_std/vertex",
                    include_str!("../shaders/ngpu_std/vertex.slang"),
                ),
                (
                    "ngpu_std/types",
                    include_str!("../shaders/ngpu_std/types.slang"),
                ),
                (
                    "ngpu_std/interlocked",
                    include_str!("../shaders/ngpu_std/interlocked.slang"),
                ),
                (
                    "ngpu_std/primitives",
                    include_str!("../shaders/ngpu_std/primitives.slang"),
                ),
                (
                    "ngpu_std/bindless",
                    include_str!("../shaders/ngpu_std/bindless.slang"),
                ),
                (
                    "ngpu_std/descriptor_handle",
                    include_str!("../shaders/ngpu_std/descriptor_handle.slang"),
                ),
                (
                    "ngpu_std/bindless_resources",
                    include_str!("../shaders/ngpu_std/bindless_resources.slang"),
                ),
                (
                    "ngpu_std/access",
                    include_str!("../shaders/ngpu_std/access.slang"),
                ),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_source_creates_single_module() {
        let lib = ShaderLibrary::from_source("test", "module test; void foo() {}");

        assert_eq!(lib.name(), "test");
        assert_eq!(lib.modules().len(), 1);
        assert!(lib.has_module("test"));
        assert!(!lib.has_module("other"));
    }

    #[test]
    fn test_from_embedded_creates_multiple_modules() {
        let lib = ShaderLibrary::from_embedded(
            "mylib",
            &[
                ("mylib", "module mylib;"),
                ("mylib/sub", "implementing mylib;"),
            ],
        );

        assert_eq!(lib.name(), "mylib");
        assert_eq!(lib.modules().len(), 2);
        assert!(lib.has_module("mylib"));
        assert!(lib.has_module("mylib/sub"));
    }

    #[test]
    fn test_get_module_returns_source() {
        let lib = ShaderLibrary::from_source("test", "module test; float x = 1.0;");

        let source = lib.get_module("test").unwrap();
        assert!(source.contains("float x = 1.0"));
    }

    #[test]
    fn test_get_module_returns_none_for_missing() {
        let lib = ShaderLibrary::from_source("test", "module test;");

        assert!(lib.get_module("nonexistent").is_none());
    }

    #[test]
    fn test_ngpu_library_has_expected_modules() {
        let lib = ShaderLibrary::ngpu_std();

        assert_eq!(lib.name(), "ngpu_std");
        assert!(lib.has_module("ngpu_std"));
        assert!(lib.has_module("ngpu_std/math"));
        assert!(lib.has_module("ngpu_std/color"));
        assert!(lib.has_module("ngpu_std/vertex"));
        assert!(lib.has_module("ngpu_std/types"));
        assert!(lib.has_module("ngpu_std/interlocked"));
        assert!(lib.has_module("ngpu_std/primitives"));
        assert!(lib.has_module("ngpu_std/bindless"));
        assert!(lib.has_module("ngpu_std/descriptor_handle"));
        assert!(lib.has_module("ngpu_std/bindless_resources"));
        assert!(lib.has_module("ngpu_std/access"));
    }

    #[test]
    fn test_ngpu_library_modules_are_valid() {
        let lib = ShaderLibrary::ngpu_std();

        let primary = lib.get_module("ngpu_std").unwrap();
        assert!(primary.contains("module ngpu_std;"));

        let math = lib.get_module("ngpu_std/math").unwrap();
        assert!(math.contains("implementing ngpu_std;"));

        let color = lib.get_module("ngpu_std/color").unwrap();
        assert!(color.contains("implementing ngpu_std;"));

        let vertex = lib.get_module("ngpu_std/vertex").unwrap();
        assert!(vertex.contains("implementing ngpu_std;"));
    }
}
