//! `MetalBackend` trait impls, split into submodules under 500 lines each.

mod graphics;
mod instance;
mod mut_helpers;
mod mut_trait;
#[cfg(test)]
mod tests;
mod timeline;
mod waiters;
