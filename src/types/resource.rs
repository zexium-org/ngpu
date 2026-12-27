use bitflags::bitflags;
use bytemuck::{Pod, Zeroable};

/// Workgroup triple matching `ngpu_std.types.DispatchShape`; first 12
/// bytes are consumed by indirect dispatch.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Pod, Zeroable)]
pub struct DispatchShape {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl DispatchShape {
    #[must_use]
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }
}

impl From<(u32, u32, u32)> for DispatchShape {
    fn from((x, y, z): (u32, u32, u32)) -> Self {
        Self::new(x, y, z)
    }
}

/// Descriptor access direction for `bindless_id` selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ResourceAccess {
    /// Read-only access (SRV, CBV, sampled texture, etc.).
    #[default]
    Read,
    /// Write-only access (UAV, storage image, etc.).
    Write,
    /// Read-write access (UAV / storage where both directions are valid).
    ReadWrite,
}

impl ResourceAccess {
    /// Short name for validation messages.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Read => "read (SRV)",
            Self::Write => "write (UAV)",
            Self::ReadWrite => "read-write (UAV)",
        }
    }

    /// True when an id issued with `self` can fill a slot expecting
    /// `expected`: UAV ids (`Write`/`ReadWrite`) are interchangeable,
    /// SRV (`Read`) ids only fill read slots. Mixing them reads zeros
    /// on DX12/WARP instead of erroring.
    #[must_use]
    pub const fn satisfies(self, expected: Self) -> bool {
        match expected {
            Self::Read => matches!(self, Self::Read),
            Self::Write | Self::ReadWrite => matches!(self, Self::Write | Self::ReadWrite),
        }
    }
}

/// DX12 descriptor view kind; wrong SRV/UAV index reads zeros on WARP.
#[cfg(all(feature = "dx12", target_os = "windows"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BindlessSlotKind {
    /// `StorageBuffer<T>` / `RWStructuredBuffer` (UAV).
    StorageUav,
    /// `BufRO<T>` / read-only `StructuredBuffer` (SRV).
    ReadOnlySrv,
    /// Broadcast uniform / CBV.
    UniformCbv,
}

#[cfg(all(feature = "dx12", target_os = "windows"))]
impl BindlessSlotKind {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::StorageUav => "storage UAV",
            Self::ReadOnlySrv => "read-only SRV",
            Self::UniformCbv => "uniform CBV",
        }
    }
}

/// Buffer access pattern. `&[u8]` infers stride 1; use typed slices or
/// explicit element stride for structured data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BufferKind {
    /// Any thread/address; views use the recorded element stride.
    #[default]
    Scattered,
    /// All threads read one address (uniform/constant buffer).
    Broadcast,
}

/// In-place resize cost on this device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BufferResizeCost {
    /// Handle is stable; growth within reserved capacity is metadata-only.
    Constant,
    /// Physical pages bound/unbound (Vulkan sparse, DX12 tiled).
    PageBind,
    /// Reallocation plus GPU copy of existing contents.
    #[default]
    Copy,
}

/// Descriptor slot category; indices are meaningful only per category.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub enum ResourceCategory {
    /// Storage-buffer slot (`ngpu_scattered`/`ngpu_buf_ro`).
    Scattered,
    /// Uniform slot (`ngpu_broadcast`).
    Broadcast,
    /// Storage-image slot (`ngpu_direct_spatial`).
    StorageImage,
    /// Sampled-texture slot (`ngpu_interpolated`).
    Texture,
    /// Sampler slot (`ngpu_filter`).
    Sampler,
    /// Acceleration-structure slot (`ngpu_accel`).
    Accel,
}

impl ResourceCategory {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scattered => "scattered",
            Self::Broadcast => "broadcast",
            Self::StorageImage => "storage_image",
            Self::Texture => "texture",
            Self::Sampler => "sampler",
            Self::Accel => "accel",
        }
    }

    /// Whether this category satisfies an `expected` slot; categories are
    /// not interchangeable.
    #[must_use]
    pub fn is_compatible_with(self, expected: Self) -> bool {
        self == expected
    }
}

impl From<BufferKind> for ResourceCategory {
    fn from(access: BufferKind) -> Self {
        match access {
            BufferKind::Scattered => Self::Scattered,
            BufferKind::Broadcast => Self::Broadcast,
        }
    }
}

impl From<TextureKind> for ResourceCategory {
    fn from(access: TextureKind) -> Self {
        match access {
            TextureKind::Interpolated => Self::Texture,
            TextureKind::Direct | TextureKind::DirectInterpolated => Self::StorageImage,
        }
    }
}

/// Typed descriptor identity `(category, index)`; raw index is private.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResourceHandle {
    category: ResourceCategory,
    index: u32,
}

impl ResourceHandle {
    pub(crate) const fn new(category: ResourceCategory, index: u32) -> Self {
        Self { category, index }
    }

    pub(crate) const fn index(self) -> u32 {
        self.index
    }

    #[must_use]
    pub const fn category(self) -> ResourceCategory {
        self.category
    }
}

/// Texture access pattern: filtered, direct, or both.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TextureKind {
    /// Filtered sampled image (`Texture2D` + sampler).
    #[default]
    Interpolated,
    /// Direct storage image (`RWTexture2D`), no filtering.
    Direct,
    /// UAV write plus SRV read on one texture; `bindless_id` access selects.
    DirectInterpolated,
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct BufferFlags: u32 {
        const COPY_SRC = 1 << 0;
        const COPY_DST = 1 << 1;
        /// Host-read hint; semantics identical without it (staged copy). See
        /// [`crate::runtime::RuntimeFeatures::ZERO_COPY_STORAGE_READBACK`].
        const CPU_READABLE = 1 << 2;
        /// GPU-local, no CPU mapping (Metal private). Not with `CPU_READABLE`;
        /// other backends ignore it.
        const GPU_ONLY = 1 << 3;
        /// Host-visible staging.
        ///
        /// `write_buffer` does not queue-order behind in-flight GPU readers: write only
        /// when settled or fresh. Scattered only; not with `CPU_READABLE`/`GPU_ONLY`.
        const CPU_WRITABLE = 1 << 4;
        /// BLAS build input; Vulkan adds device-address/build-input usage.
        const ACCEL_INPUT = 1 << 5;
    }
}
