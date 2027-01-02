//! Reusable Slang modules registered with a [`Runtime`]
//! and available to shader `import`s; `ngpu` is registered by default.

use crate::error::Result;
use crate::slang::GpuType;
use anyhow::Context;
use std::collections::HashMap;
use std::path::Path;

/// Named Slang modules; the name is the import name.
#[derive(Debug, Clone)]
pub struct ShaderLibrary {
    name: String,
    /// Module path to source; primary key is the library name.
    modules: HashMap<String, String>,
}

impl ShaderLibrary {
    /// Single-module library; source starts with `module <name>;`.
    #[must_use]
    /// Library name.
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
    /// # Errors
    /// GPU-type declaration generation or Slang source parsing fails.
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

    /// Multi-module library; first entry is primary, keyed by name.
    #[must_use]
    /// Module sources by path.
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

    /// Library from a directory of `.slang` files; primary is `<name>.slang`.
    ///
    /// # Errors
    /// The primary module or a submodule cannot be read.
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

    #[must_use]
    /// Library name as given at load time.
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    /// All modules by path, as loaded.
    pub const fn modules(&self) -> &HashMap<String, String> {
        &self.modules
    }

    #[must_use]
    /// Source of the module at `path`, if present.
    pub fn get_module(&self, path: &str) -> Option<&str> {
        self.modules.get(path).map(std::string::String::as_str)
    }

    #[must_use]
    /// Whether a module exists at `path`.
    pub fn has_module(&self, path: &str) -> bool {
        self.modules.contains_key(path)
    }

    /// Built-in `ngpu_std` library; API is experimental/unstable.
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
