//! Fallible lookup of registered handles.

use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::{BuildHasher, Hash};

use anyhow::{Result, anyhow};

/// Lookup that reports an unregistered handle as an error.
#[cfg(feature = "vulkan")]
pub trait HandleMapExt<K, V> {
    /// Returns the value registered under `key`.
    ///
    /// # Errors
    /// Fails when `key` is not registered.
    fn require(&self, key: &K) -> Result<&V>;

    /// Returns the value registered under `key` for mutation.
    ///
    /// # Errors
    /// Fails when `key` is not registered.
    fn require_mut(&mut self, key: &K) -> Result<&mut V>;
}

#[cfg(feature = "vulkan")]
impl<K: Eq + Hash + Debug, V, S: BuildHasher> HandleMapExt<K, V> for HashMap<K, V, S> {
    fn require(&self, key: &K) -> Result<&V> {
        self.get(key)
            .ok_or_else(|| anyhow!("unregistered handle: {key:?}"))
    }

    fn require_mut(&mut self, key: &K) -> Result<&mut V> {
        self.get_mut(key)
            .ok_or_else(|| anyhow!("unregistered handle: {key:?}"))
    }
}
