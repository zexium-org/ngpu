//! Persistent Slang compilation cache.
//!
//! Archives are `bytecheck`-validated before reading, so corruption yields an error,
//! never UB. Invalidated by `NGPU_CACHE_VERSION` / `NGPU_SHADER_CACHE_MAGIC` changes.

#[path = "shader_cache/disk.rs"]
mod disk;
#[path = "shader_cache/key.rs"]
mod key;
#[cfg(test)]
#[path = "shader_cache/tests.rs"]
mod tests;

pub use disk::ShaderBytecodeDiskCache;
pub(crate) use key::compile_cache_key;
#[cfg(test)]
pub(crate) use key::hash_ngpu_std_sources;

/// Leading bytes of the decompressed shader cache payload.
pub const NGPU_SHADER_CACHE_MAGIC: &[u8; 8] = b"NG_RKYV1";

/// Build-time fingerprint: package version + git short hash + bundled Slang version.
pub const NGPU_CACHE_VERSION: &str = env!("NGPU_CACHE_VERSION");
