use crate::error::Result;
use crate::shader_library::ShaderLibrary;
use anyhow::Context;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static REGISTRY_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(super) struct ShaderLibraryRegistry {
    libraries: HashMap<String, ShaderLibrary>,
    temp_dir: Option<PathBuf>,
    dirty: bool,
}

impl ShaderLibraryRegistry {
    pub(super) fn new() -> Self {
        Self {
            libraries: HashMap::new(),
            temp_dir: None,
            dirty: true,
        }
    }

    pub(super) fn register(&mut self, library: ShaderLibrary) -> Result<()> {
        let name = library.name().to_string();
        if self.libraries.contains_key(&name) {
            return Err(crate::error::NgpuError::Validation(format!(
                "Library '{name}' is already registered"
            )));
        }
        self.libraries.insert(name, library);
        self.dirty = true;
        Ok(())
    }

    pub(super) fn unregister(&mut self, name: &str) -> bool {
        if self.libraries.remove(name).is_some() {
            self.dirty = true;
            true
        } else {
            false
        }
    }

    pub(super) fn has(&self, name: &str) -> bool {
        self.libraries.contains_key(name)
    }

    pub(super) fn list(&self) -> Vec<&str> {
        self.libraries
            .keys()
            .map(std::string::String::as_str)
            .collect()
    }

    /// Ensure temp files are written and return search paths.
    pub(super) fn get_search_paths(&mut self) -> Result<Vec<PathBuf>> {
        if self.libraries.is_empty() {
            return Ok(vec![]);
        }

        if self.temp_dir.is_none() {
            let unique_id = REGISTRY_COUNTER.fetch_add(1, Ordering::Relaxed);
            let temp_dir = std::env::temp_dir().join(format!(
                "ngpu-shaders-{}-{}",
                std::process::id(),
                unique_id
            ));
            std::fs::create_dir_all(&temp_dir)
                .context("Failed to create shader library temp directory")
                .map_err(crate::error::NgpuError::from_backend)?;
            self.temp_dir = Some(temp_dir);
        }

        if self.dirty {
            let temp_dir = self
                .temp_dir
                .as_ref()
                .context("shader library temp directory missing")
                .map_err(crate::error::NgpuError::from_backend)?;

            for library in self.libraries.values() {
                for (module_path, source) in library.modules() {
                    let mut file_path = temp_dir.clone();
                    for component in module_path.split('/') {
                        file_path = file_path.join(component);
                    }
                    file_path.set_extension("slang");

                    if let Some(parent) = file_path.parent() {
                        std::fs::create_dir_all(parent)
                            .context("Failed to create module directory")
                            .map_err(crate::error::NgpuError::from_backend)?;
                    }

                    std::fs::write(&file_path, source)
                        .with_context(|| format!("Failed to write module: {module_path}"))
                        .map_err(crate::error::NgpuError::from_backend)?;
                }
            }

            self.dirty = false;
        }

        let temp_dir = self
            .temp_dir
            .clone()
            .context("shader library temp directory missing")
            .map_err(crate::error::NgpuError::from_backend)?;
        Ok(vec![temp_dir])
    }
}

impl Drop for ShaderLibraryRegistry {
    fn drop(&mut self) {
        if let Some(temp_dir) = self.temp_dir.take() {
            let _ = std::fs::remove_dir_all(temp_dir);
        }
    }
}
