//! Dynamic library loading for Slang compiler.
//!
//! Handles finding and loading the Slang shared library across platforms.
//! Slang binaries are embedded at compile time and extracted to a cache directory.

mod cache;
mod library;
mod symbols;
#[cfg(test)]
mod tests;

pub use library::SlangLibrary;
pub use symbols::SlangSymbols;

// Include the generated embedded module from build.rs
include!(concat!(env!("OUT_DIR"), "/slang_embedded.rs"));
