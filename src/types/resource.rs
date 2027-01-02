use bitflags::bitflags;
use std::num::{NonZeroU32, NonZeroU64};

/// Compile-time-checked nonzero `u32` for descriptor fields.
///
/// ```compile_fail
/// let n = ngpu::api::resource::nonzero_u32::<0>();
/// ```
#[must_use]
pub const fn nonzero_u32<const N: u32>() -> NonZeroU32 {
    const { assert!(N != 0, "value must be non-zero") };
    // SAFETY: the const assertion above rejects zero at compile time.
    unsafe { NonZeroU32::new_unchecked(N) }
}

/// Compile-time-checked nonzero `u64` for descriptor fields.
///
/// ```compile_fail
/// let n = ngpu::api::resource::nonzero_u64::<0>();
/// ```
#[must_use]
pub const fn nonzero_u64<const N: u64>() -> NonZeroU64 {
    const { assert!(N != 0, "value must be non-zero") };
    // SAFETY: the const assertion above rejects zero at compile time.
    unsafe { NonZeroU64::new_unchecked(N) }
}

/// Element stride of `T` as a nonzero `u32`, checked at compile time.
///
/// ```rust
/// assert_eq!(ngpu::api::resource::stride_of::<u16>().get(), 2);
/// ```
#[must_use]
pub const fn stride_of<T>() -> NonZeroU32 {
    const {
        assert!(size_of::<T>() != 0, "stride type must not be zero-sized");
        assert!(
            size_of::<T>() <= u32::MAX as usize,
            "stride type exceeds u32 range"
        );
    }
    // The const assertions above bound the size to `1..=u32::MAX`, so
    // the low 32 bits hold the whole value on every target.
    let bytes = size_of::<T>().to_le_bytes();
    let size = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    // SAFETY: the const assertions above reject zero and overflow.
    unsafe { NonZeroU32::new_unchecked(size) }
}

use bytemuck::{Pod, Zeroable};

/// Workgroup triple matching `ngpu_std.types.DispatchShape`; first 12
/// bytes are consumed by indirect dispatch.
///
/// Fields are private so the ABI stays three `u32`s; zero is a valid
/// component (indirect dispatch treats it as no work).
///
/// ```compile_fail
/// let shape = ngpu::api::encoder::DispatchShape { x: 1, y: 1, z: 1 };
/// ```
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Pod, Zeroable)]
pub struct DispatchShape {
    x: u32,
    y: u32,
    z: u32,
}

impl DispatchShape {
    #[must_use]
    /// Workgroup counts along x, y, and z; zero on any axis is no work.
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// Workgroups along x.
    #[must_use]
    pub const fn x(self) -> u32 {
        self.x
    }

    /// Workgroups along y.
    #[must_use]
    pub const fn y(self) -> u32 {
        self.y
    }

    /// Workgroups along z.
    #[must_use]
    pub const fn z(self) -> u32 {
        self.z
    }
}

/// One dispatch dimension: `0..=65535` workgroups.
///
/// The upper bound is the portable per-dimension dispatch limit
/// (D3D12 `D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION`, Vulkan
/// required `maxComputeWorkGroupCount`, Metal threadgroup count cap
/// in the same range). Zero is allowed and records no work.
///
/// ```rust
/// let n = ngpu::api::encoder::WorkgroupCount::new::<64>();
/// assert_eq!(n.get(), 64);
/// ```
///
/// ```compile_fail
/// let n = ngpu::api::encoder::WorkgroupCount::new::<65536>();
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct WorkgroupCount(u32);

impl WorkgroupCount {
    /// Largest portable per-dimension workgroup count.
    pub const MAX: u32 = 65535;

    /// No workgroups.
    pub const ZERO: Self = Self(0);

    /// One workgroup.
    pub const ONE: Self = Self(1);

    /// Compile-time-checked count.
    #[must_use]
    pub const fn new<const N: u32>() -> Self {
        const { assert!(N <= Self::MAX, "workgroup count exceeds 65535") };
        Self(N)
    }

    /// Runtime-checked count; `None` above [`Self::MAX`].
    #[must_use]
    pub const fn from_u32(n: u32) -> Option<Self> {
        if n <= Self::MAX { Some(Self(n)) } else { None }
    }

    /// The count as `u32`.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl TryFrom<u32> for WorkgroupCount {
    type Error = WorkgroupCountTooLarge;

    fn try_from(n: u32) -> Result<Self, Self::Error> {
        Self::from_u32(n).ok_or(WorkgroupCountTooLarge(n))
    }
}

/// A runtime workgroup count above [`WorkgroupCount::MAX`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("workgroup count {0} exceeds 65535")]
pub struct WorkgroupCountTooLarge(pub u32);

/// Max user push-constant words per bind.
///
/// Portable contract, not a queried limit: the push block also carries
/// routing words, and 8 user words is what every backend layout
/// reserves. Not a specification value.
pub const MAX_PUSH_WORDS: usize = 8;

pub mod push_sealed {
    pub trait Sealed {}
}

/// One user push-constant word.
///
/// Sealed so only ngpu-approved word types enter a [`PushWords`]:
/// scalars and typed bindless ids. A bindless id enters only as a
/// whole word through this trait; its raw slot number is not
/// exposed, so a word cannot be detached from the branded id that
/// proves which device issued it.
pub trait PushWord: Copy + push_sealed::Sealed {
    /// The raw word written to the push block.
    fn into_word(self) -> u32;
}

impl push_sealed::Sealed for u32 {}
impl PushWord for u32 {
    fn into_word(self) -> u32 {
        self
    }
}

impl push_sealed::Sealed for i32 {}
impl PushWord for i32 {
    fn into_word(self) -> u32 {
        u32::from_ne_bytes(self.to_ne_bytes())
    }
}

impl push_sealed::Sealed for f32 {}
impl PushWord for f32 {
    fn into_word(self) -> u32 {
        self.to_bits()
    }
}

/// Fixed-length user push-constant words.
///
/// The length is part of the type and capped at [`MAX_PUSH_WORDS`] at
/// compile time, so an over-long bind cannot be expressed.
///
/// ```rust
/// let words = ngpu::api::encoder::PushWords::new([1u32, 2]);
/// assert_eq!(words.len(), 2);
/// ```
///
/// ```compile_fail
/// let words = ngpu::api::encoder::PushWords::new([0u32; 9]);
/// ```
///
/// ```compile_fail
/// let words = ngpu::api::encoder::PushWords::<9>::default();
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PushWords<const N: usize>([u32; N]);

impl<const N: usize> PushWords<N> {
    /// Words from raw `u32`s.
    #[must_use]
    pub const fn new(words: [u32; N]) -> Self {
        const { assert!(N <= MAX_PUSH_WORDS, "push words exceed MAX_PUSH_WORDS") };
        Self(words)
    }

    /// Words from typed push words.
    #[must_use]
    pub fn from_words<W: PushWord>(words: [W; N]) -> Self {
        const { assert!(N <= MAX_PUSH_WORDS, "push words exceed MAX_PUSH_WORDS") };
        Self(words.map(PushWord::into_word))
    }

    /// The words as a slice, crate-internal only: a public readback
    /// would detach a bindless slot from its branded id.
    #[must_use]
    pub(crate) const fn as_slice(&self) -> &[u32] {
        &self.0
    }

    /// Number of words.
    #[must_use]
    pub const fn len(&self) -> usize {
        N
    }

    /// True when there are no words.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        N == 0
    }
}

impl PushWords<0> {
    /// No user words.
    pub const EMPTY: Self = Self([]);
}

impl PushWords<MAX_PUSH_WORDS> {
    /// Runtime-length words zero-padded to the full block; `None`
    /// when `words` exceeds [`MAX_PUSH_WORDS`]. Padding matches the
    /// recorded layout, where missing words read as zero.
    #[must_use]
    pub const fn try_from_slice(words: &[u32]) -> Option<Self> {
        if words.len() > MAX_PUSH_WORDS {
            return None;
        }
        let mut padded = [0u32; MAX_PUSH_WORDS];
        let (head, _) = padded.split_at_mut(words.len());
        head.copy_from_slice(words);
        Some(Self(padded))
    }
}

impl<const N: usize> Default for PushWords<N> {
    fn default() -> Self {
        const { assert!(N <= MAX_PUSH_WORDS, "push words exceed MAX_PUSH_WORDS") };
        Self([0; N])
    }
}

/// Heterogeneous typed words: `(bindless_id, offset)` and the like
/// convert without either side exposing a raw word.
macro_rules! push_words_from_tuple {
    ($n:expr; $($t:ident : $v:ident),+) => {
        impl<$($t: PushWord),+> From<($($t,)+)> for PushWords<$n> {
            fn from(words: ($($t,)+)) -> Self {
                let ($($v,)+) = words;
                Self([$($v.into_word()),+])
            }
        }
    };
}

push_words_from_tuple!(1; A: a);
push_words_from_tuple!(2; A: a, B: b);
push_words_from_tuple!(3; A: a, B: b, C: c);
push_words_from_tuple!(4; A: a, B: b, C: c, D: d);
push_words_from_tuple!(5; A: a, B: b, C: c, D: d, E: e);
push_words_from_tuple!(6; A: a, B: b, C: c, D: d, E: e, F: f);
push_words_from_tuple!(7; A: a, B: b, C: c, D: d, E: e, F: f, G: g);
push_words_from_tuple!(8; A: a, B: b, C: c, D: d, E: e, F: f, G: g, H: h);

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
    /// Stable lowercase category name for diagnostics and shader slot naming.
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
    /// Descriptor category this handle indexes into.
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
    /// Backend buffer flag encoding of kind, placement, and usage; prefer the typed descriptor fields.
    pub struct BufferFlags: u32 {
        /// Buffer may be a copy source.
        const COPY_SRC = 1 << 0;
        /// Buffer may be a copy destination.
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

/// Where a scattered buffer lives. Exclusive: the placement flags
/// cannot be combined, so they are one enum instead of bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MemoryPlacement {
    /// GPU-local, staged host transfers.
    #[default]
    DeviceLocal,
    /// Host-read hint; semantics identical without it (staged copy).
    CpuReadable,
    /// GPU-local, no CPU mapping (Metal private); other backends ignore it.
    GpuOnly,
    /// Host-visible staging. Host writes do not queue-order behind
    /// in-flight GPU readers: write only when settled or fresh.
    CpuWritable,
}

/// Where a broadcast (uniform) buffer lives. CPU-readable/writable
/// placements are scattered-only on every backend, so they do not
/// exist here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BroadcastPlacement {
    /// GPU-local, staged host transfers.
    #[default]
    DeviceLocal,
    /// GPU-local, no CPU mapping (Metal private); other backends ignore it.
    GpuOnly,
}

bitflags! {
    /// Buffer uses orthogonal to kind and placement.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct BufferUsage: u32 {
        /// Buffer may be a copy source.
        const COPY_SRC = 1 << 0;
        /// Buffer may be a copy destination (uploads, blits into it).
        const COPY_DST = 1 << 1;
        /// BLAS build input; Vulkan adds device-address/build-input usage.
        const ACCEL_INPUT = 1 << 2;
    }
}

/// Buffer kind with the fields each kind actually has: only
/// scattered buffers carry an element stride and the full placement
/// set, so invalid combinations cannot be expressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferKindDesc {
    /// All threads read one address (uniform/constant buffer).
    Broadcast {
        /// Where the broadcast buffer lives.
        placement: BroadcastPlacement,
    },
    /// Any thread/address; views use the recorded element stride.
    Scattered {
        /// Structured-buffer element stride; `None` is a raw byte view.
        element_stride: Option<NonZeroU32>,
        /// Where the scattered buffer lives.
        placement: MemoryPlacement,
    },
}

impl BufferKindDesc {
    /// Broadcast buffer in device-local memory.
    pub const BROADCAST: Self = Self::Broadcast {
        placement: BroadcastPlacement::DeviceLocal,
    };

    /// Scattered raw-byte buffer in device-local memory.
    pub const SCATTERED: Self = Self::Scattered {
        element_stride: None,
        placement: MemoryPlacement::DeviceLocal,
    };

    /// The plain kind, for resource queries.
    #[must_use]
    pub const fn kind(self) -> BufferKind {
        match self {
            Self::Broadcast { .. } => BufferKind::Broadcast,
            Self::Scattered { .. } => BufferKind::Scattered,
        }
    }

    /// Structured-buffer element stride (scattered only).
    #[must_use]
    pub const fn element_stride(self) -> Option<NonZeroU32> {
        match self {
            Self::Broadcast { .. } => None,
            Self::Scattered { element_stride, .. } => element_stride,
        }
    }

    /// Backend flag encoding of placement and usage.
    pub(crate) fn flags(self, usage: BufferUsage) -> BufferFlags {
        let mut flags = BufferFlags::empty();
        flags.set(BufferFlags::COPY_SRC, usage.contains(BufferUsage::COPY_SRC));
        flags.set(BufferFlags::COPY_DST, usage.contains(BufferUsage::COPY_DST));
        flags.set(
            BufferFlags::ACCEL_INPUT,
            usage.contains(BufferUsage::ACCEL_INPUT),
        );
        match self {
            Self::Broadcast { placement } => {
                flags.set(
                    BufferFlags::GPU_ONLY,
                    placement == BroadcastPlacement::GpuOnly,
                );
            }
            Self::Scattered { placement, .. } => match placement {
                MemoryPlacement::DeviceLocal => {}
                MemoryPlacement::CpuReadable => flags.insert(BufferFlags::CPU_READABLE),
                MemoryPlacement::GpuOnly => flags.insert(BufferFlags::GPU_ONLY),
                MemoryPlacement::CpuWritable => flags.insert(BufferFlags::CPU_WRITABLE),
            },
        }
        flags
    }
}

impl Default for BufferKindDesc {
    fn default() -> Self {
        Self::SCATTERED
    }
}

/// Texture kind with the format subset each kind accepts: storage
/// kinds take [`super::StorageFormat`], so an sRGB storage texture
/// cannot be expressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureKindDesc {
    /// Filtered sampled image (`Texture2D` + sampler).
    Interpolated {
        /// Sampled texel format.
        format: super::SampledFormat,
    },
    /// Direct storage image (`RWTexture2D`), no filtering.
    Direct {
        /// Storage texel format (never sRGB).
        format: super::StorageFormat,
    },
    /// UAV write plus SRV read on one texture.
    DirectInterpolated {
        /// Storage texel format (never sRGB), also sampled.
        format: super::StorageFormat,
    },
}

impl TextureKindDesc {
    /// The plain kind, for resource queries.
    #[must_use]
    pub const fn kind(self) -> TextureKind {
        match self {
            Self::Interpolated { .. } => TextureKind::Interpolated,
            Self::Direct { .. } => TextureKind::Direct,
            Self::DirectInterpolated { .. } => TextureKind::DirectInterpolated,
        }
    }

    /// The texture format.
    #[must_use]
    pub const fn format(self) -> super::TextureFormat {
        match self {
            Self::Interpolated { format } => format.get(),
            Self::Direct { format } | Self::DirectInterpolated { format } => format.get(),
        }
    }
}
