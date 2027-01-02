//! Kind, category, and access markers.
//!
//! Category/access markers are zero-sized proof tokens, kind markers carry the kind fields: `Buffer<'d, ScatteredKind>` can
//! only issue scattered ids, `BindlessId<'d, ScatteredCategory,
//! WriteAccess>` can only fill a scattered write slot. There are no
//! default type arguments: the erased forms (`AnyBufferKind`,
//! `AnyCategory`, ...) are always written explicitly, so a bare
//! `Buffer<'d>` does not compile and heterogeneous collections name
//! their erasure. The one exception is the unused kind parameter
//! of `ResourceBarrier`/`ResourceUse`, which defaults to the
//! erased kind so a list naming only one resource kind still has
//! a nameable type; that default proves nothing. Erasing is explicit via `erase_kind()`; the erased
//! `set_bindings` path keeps runtime category/access validation,
//! because the shader signature is a runtime fact there.
//! Signature-typed pipelines check once at creation.
//!
//! A creation descriptor is typed by the same marker
//! (`BufferDesc<'_, ScatteredKind>`), so the kind proof propagates
//! from descriptor to resource with no runtime re-check: only the
//! fields that kind actually has can be expressed.
//!
//! Broadcast buffers have no write id:
//!
//! ```compile_fail
//! use ngpu::api::resource::{BroadcastKind, Buffer};
//! fn f(buffer: &Buffer<'_, BroadcastKind>) {
//!     let _ = buffer.write_id();
//! }
//! ```
//!
//! Interpolated textures have no write id:
//!
//! ```compile_fail
//! use ngpu::api::resource::{InterpolatedKind, Texture};
//! fn f(texture: &Texture<'_, InterpolatedKind>) {
//!     let _ = texture.write_id(0);
//! }
//! ```
//!
//! A scattered write id cannot fill a broadcast read slot:
//!
//! ```compile_fail
//! use ngpu::api::resource::{
//!     BindlessId, BroadcastCategory, ReadAccess, ScatteredCategory, WriteAccess,
//! };
//! fn f(id: BindlessId<'_, ScatteredCategory, WriteAccess>) {
//!     let _: BindlessId<'_, BroadcastCategory, ReadAccess> = id;
//! }
//! ```

use crate::types::{
    BroadcastPlacement, BufferKindDesc, MemoryPlacement, ResourceAccess, ResourceCategory,
    SampledFormat, StorageFormat, TextureKindDesc,
};

mod sealed {
    pub trait Sealed {}
}

/// Bindless slot category marker.
pub trait CategoryMarker: sealed::Sealed + 'static {
    /// Runtime category, `None` for the erased marker.
    const CATEGORY: Option<ResourceCategory>;
}

/// Descriptor access marker.
pub trait AccessMarker: sealed::Sealed + 'static {
    /// Runtime access, `None` for the erased marker.
    const ACCESS: Option<ResourceAccess>;
}

/// Scattered-buffer kind: element stride and placement.
///
/// The marker is the descriptor value itself, so
/// `BufferDesc { kind: ScatteredKind { .. }, .. }` infers
/// `BufferDesc<'_, ScatteredKind>` and creation yields
/// `Buffer<'d, ScatteredKind>`. Only scattered buffers carry
/// these fields, so they do not exist on the broadcast kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScatteredKind {
    /// Structured-buffer element stride; `None` is a raw byte view.
    pub element_stride: Option<std::num::NonZeroU32>,
    /// Memory placement.
    pub placement: MemoryPlacement,
}

/// Broadcast-buffer kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BroadcastKind {
    /// Broadcast placement.
    pub placement: BroadcastPlacement,
}

/// Interpolated-texture kind. The format subset excludes
/// storage-only formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InterpolatedKind {
    /// Sampled format.
    pub format: SampledFormat,
}

/// Direct-texture kind. Storage formats exclude sRGB, which has
/// no typed UAV/storage view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DirectKind {
    /// Storage format.
    pub format: StorageFormat,
}

/// Direct+interpolated texture kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DirectInterpolatedKind {
    /// Storage format.
    pub format: StorageFormat,
}

/// Erased buffer kind: the runtime descriptor, named explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AnyBufferKind(pub BufferKindDesc);

/// Erased texture kind: the runtime descriptor, named explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AnyTextureKind(pub TextureKindDesc);

/// Buffer kind marker and descriptor value in one: creating from
/// `BufferDesc<'_, K>` yields `Buffer<'d, K>`.
pub trait BufferKindMarker: sealed::Sealed + Copy + std::fmt::Debug + 'static {
    /// Erase to the runtime descriptor.
    fn erased(self) -> BufferKindDesc;
}

/// Texture kind marker; see [`BufferKindMarker`].
pub trait TextureKindMarker: sealed::Sealed + Copy + std::fmt::Debug + 'static {
    /// Erase to the runtime descriptor.
    fn erased(self) -> TextureKindDesc;
}

impl sealed::Sealed for AnyBufferKind {}
impl sealed::Sealed for BroadcastKind {}
impl sealed::Sealed for ScatteredKind {}
impl sealed::Sealed for AnyTextureKind {}
impl sealed::Sealed for InterpolatedKind {}
impl sealed::Sealed for DirectKind {}
impl sealed::Sealed for DirectInterpolatedKind {}

impl BufferKindMarker for AnyBufferKind {
    fn erased(self) -> BufferKindDesc {
        self.0
    }
}

impl BufferKindMarker for BroadcastKind {
    fn erased(self) -> BufferKindDesc {
        BufferKindDesc::Broadcast {
            placement: self.placement,
        }
    }
}

impl BufferKindMarker for ScatteredKind {
    fn erased(self) -> BufferKindDesc {
        BufferKindDesc::Scattered {
            element_stride: self.element_stride,
            placement: self.placement,
        }
    }
}

impl TextureKindMarker for AnyTextureKind {
    fn erased(self) -> TextureKindDesc {
        self.0
    }
}

impl TextureKindMarker for InterpolatedKind {
    fn erased(self) -> TextureKindDesc {
        TextureKindDesc::Interpolated {
            format: self.format,
        }
    }
}

impl TextureKindMarker for DirectKind {
    fn erased(self) -> TextureKindDesc {
        TextureKindDesc::Direct {
            format: self.format,
        }
    }
}

impl TextureKindMarker for DirectInterpolatedKind {
    fn erased(self) -> TextureKindDesc {
        TextureKindDesc::DirectInterpolated {
            format: self.format,
        }
    }
}

macro_rules! category_marker {
    ($name:ident, $category:expr) => {
        /// Bindless category marker; see [`CategoryMarker`].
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
        /// Descriptor access marker; see [`AccessMarker`].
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
