//! Kind, category, and access markers (stage 8).
//!
//! Markers are zero-sized proof tokens: `Buffer<'static, ScatteredKind>` can
//! only issue scattered ids, `BindlessId<'static, ScatteredCategory,
//! WriteAccess>` can only fill a scattered write slot. The erased
//! forms (`AnyBufferKind`, `AnyCategory`, ...) are the default type
//! arguments, so heterogeneous collections keep working; erasing is
//! explicit via `erase()` and the erased `set_bindings` path keeps
//! its runtime category/access validation, because the shader
//! signature is a runtime fact there. Signature-typed pipelines
//! ([`crate::api::ComputePipeline`]) check once at creation.

//! Broadcast buffers have no write id:
//!
//! ```compile_fail
//! use ngpu::api::{BroadcastKind, Buffer};
//! fn f(buffer: &Buffer<'static, BroadcastKind>) {
//!     let _ = buffer.write_id();
//! }
//! ```
//!
//! Interpolated textures have no write id:
//!
//! ```compile_fail
//! use ngpu::api::{InterpolatedKind, Texture};
//! fn f(texture: &Texture<'static, InterpolatedKind>) {
//!     let _ = texture.write_id(0);
//! }
//! ```
//!
//! A scattered write id cannot fill a broadcast read slot:
//!
//! ```compile_fail
//! use ngpu::api::{
//!     BindlessId, BroadcastCategory, ReadAccess, ScatteredCategory, WriteAccess,
//! };
//! fn f(id: BindlessId<'static, ScatteredCategory, WriteAccess>) {
//!     let _: BindlessId<'static, BroadcastCategory, ReadAccess> = id;
//! }
//! ```

use crate::types::{ResourceAccess, ResourceCategory};

mod sealed {
    pub trait Sealed {}
}

/// Bindless slot category marker.
pub trait CategoryMarker: sealed::Sealed {
    /// Runtime category, `None` for the erased marker.
    const CATEGORY: Option<ResourceCategory>;
}

/// Descriptor access marker.
pub trait AccessMarker: sealed::Sealed {
    /// Runtime access, `None` for the erased marker.
    const ACCESS: Option<ResourceAccess>;
}

/// Buffer kind marker.
pub trait BufferKindMarker: sealed::Sealed {}

/// Texture kind marker.
pub trait TextureKindMarker: sealed::Sealed {}

macro_rules! marker {
    ($name:ident, $trait:ident) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $name;
        impl sealed::Sealed for $name {}
        impl $trait for $name {}
    };
}

marker!(AnyBufferKind, BufferKindMarker);
marker!(BroadcastKind, BufferKindMarker);
marker!(ScatteredKind, BufferKindMarker);
marker!(AnyTextureKind, TextureKindMarker);
marker!(InterpolatedKind, TextureKindMarker);
marker!(DirectKind, TextureKindMarker);
marker!(DirectInterpolatedKind, TextureKindMarker);

macro_rules! category_marker {
    ($name:ident, $category:expr) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $name;
        impl sealed::Sealed for $name {}
        impl CategoryMarker for $name {
            const CATEGORY: Option<ResourceCategory> = $category;
        }
    };
}

category_marker!(AnyCategory, None);
category_marker!(ScatteredCategory, Some(ResourceCategory::Scattered));
category_marker!(BroadcastCategory, Some(ResourceCategory::Broadcast));
category_marker!(StorageImageCategory, Some(ResourceCategory::StorageImage));
category_marker!(TextureCategory, Some(ResourceCategory::Texture));
category_marker!(SamplerCategory, Some(ResourceCategory::Sampler));
category_marker!(AccelCategory, Some(ResourceCategory::Accel));

macro_rules! access_marker {
    ($name:ident, $access:expr) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $name;
        impl sealed::Sealed for $name {}
        impl AccessMarker for $name {
            const ACCESS: Option<ResourceAccess> = $access;
        }
    };
}

access_marker!(AnyAccess, None);
access_marker!(ReadAccess, Some(ResourceAccess::Read));
access_marker!(WriteAccess, Some(ResourceAccess::Write));
access_marker!(ReadWriteAccess, Some(ResourceAccess::ReadWrite));
