//! Backend-facing external import descriptor: the public
//! `ExternalTextureDesc` with the plane count erased to a slice.
//! Crate-private so the erased form is not public API.

use crate::types::{ExternalFence, ExternalHandle, ExternalPlane};

#[derive(Debug)]
/// External image import descriptor.
pub struct ExternalImportDesc<'a> {
    /// Debug name; only the Vulkan dma-buf import records it.
    #[cfg(all(feature = "vulkan", unix))]
    pub label: Option<&'a str>,
    /// Plane descriptors in format order.
    pub planes: &'a [ExternalPlane],
    /// Platform external-memory handle.
    pub handle: &'a ExternalHandle,
    /// Optional producer fence waited on before use.
    pub acquire: Option<&'a ExternalFence>,
}
