//! Common types used throughout Ngpu.

use crate::checked::{sat_u32, unorm8};
use bitflags::bitflags;
use bytemuck::{Pod, Zeroable};

/// RGBA color with floating point components (0.0 - 1.0).
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

/// Attachment load declared on [`crate::api::ColorAttachment`].
///
/// - [`Self::Load`] — preserve prior contents.
/// - [`Self::Clear`] — clear to a value, then draw.
/// - [`Self::Discard`] — prior contents irrelevant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadOp<T> {
    /// Depend on prior contents.
    Load,
    /// Clear the attachment to this value at pass begin.
    Clear(T),
    /// Discard prior contents (private-inaugural).
    Discard,
}

impl<T> LoadOp<T> {
    /// True when the pass does not depend on prior contents.
    #[must_use]
    pub const fn overwrites(&self) -> bool {
        matches!(self, Self::Clear(_) | Self::Discard)
    }
}

/// Attachment store at pass end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StoreOp {
    /// Keep the rendered contents.
    #[default]
    Store,
    /// Contents are undefined after the pass.
    Discard,
}

/// Upper bound of color attachments per render target and per pipeline.
pub const MAX_COLOR_TARGETS: usize = 8;

/// One color attachment of a render pass: render-target attachment `index`, load, store.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorPassOps {
    /// Attachment index inside the render target.
    pub index: u32,
    /// Load operation.
    pub load: LoadOp<Color>,
    /// Store operation.
    pub store: StoreOp,
}

/// Backend-level render target creation parameters.
#[derive(Debug, Clone, Copy)]
pub struct RenderTargetSpec<'a> {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Color attachment formats (1 to [`MAX_COLOR_TARGETS`]).
    pub color_formats: &'a [TextureFormat],
    /// Depth format; `None` for no depth buffer.
    pub depth: Option<DepthFormat>,
    /// Samples per pixel of the rendered attachments.
    pub samples: SampleCount,
}

/// Samples per pixel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SampleCount {
    /// No multisampling.
    #[default]
    X1,
    /// 2x MSAA.
    X2,
    /// 4x MSAA.
    X4,
    /// 8x MSAA.
    X8,
}

impl SampleCount {
    /// Number of samples.
    #[must_use]
    pub const fn get(self) -> u32 {
        match self {
            Self::X1 => 1,
            Self::X2 => 2,
            Self::X4 => 4,
            Self::X8 => 8,
        }
    }

    /// The set containing only this count.
    #[must_use]
    pub const fn flag(self) -> SampleCounts {
        match self {
            Self::X1 => SampleCounts::X1,
            Self::X2 => SampleCounts::X2,
            Self::X4 => SampleCounts::X4,
            Self::X8 => SampleCounts::X8,
        }
    }
}

bitflags! {
    /// Set of supported [`SampleCount`]s.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct SampleCounts: u8 {
        /// 1 sample.
        const X1 = 1 << 0;
        /// 2 samples.
        const X2 = 1 << 1;
        /// 4 samples.
        const X4 = 1 << 2;
        /// 8 samples.
        const X8 = 1 << 3;
    }
}

/// Per-format multisample support of an adapter.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SampleSupport([(TextureFormat, SampleCounts); 8]);

impl Default for SampleSupport {
    fn default() -> Self {
        Self::probe(|_| SampleCounts::X1)
    }
}

impl SampleSupport {
    /// Build from a per-format query. [`SampleCounts::X1`] is always included.
    pub(crate) fn probe(query: impl Fn(TextureFormat) -> SampleCounts) -> Self {
        use TextureFormat as F;
        Self(
            [
                F::R8Unorm,
                F::Rg8Unorm,
                F::Rgba8UnormSrgb,
                F::Rgba8Unorm,
                F::Bgra8UnormSrgb,
                F::Bgra8Unorm,
                F::Rgba16Float,
                F::Rgba32Float,
            ]
            .map(|format| (format, query(format) | SampleCounts::X1)),
        )
    }

    pub(crate) fn get(&self, format: TextureFormat) -> SampleCounts {
        self.0
            .iter()
            .find(|(candidate, _)| *candidate == format)
            .map_or(SampleCounts::X1, |(_, counts)| *counts)
    }
}

impl Color {
    pub const BLACK: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };
    pub const WHITE: Self = Self {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    };
    pub const RED: Self = Self {
        r: 1.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };
    pub const GREEN: Self = Self {
        r: 0.0,
        g: 1.0,
        b: 0.0,
        a: 1.0,
    };
    pub const BLUE: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 1.0,
        a: 1.0,
    };
    pub const CORNFLOWER_BLUE: Self = Self {
        r: 0.392,
        g: 0.584,
        b: 0.929,
        a: 1.0,
    };

    /// Create a color from RGB values (0-255).
    #[must_use]
    pub const fn from_rgb(r: u8, g: u8, b: u8) -> Self {
        Self {
            r: r as f32 / 255.0,
            g: g as f32 / 255.0,
            b: b as f32 / 255.0,
            a: 1.0,
        }
    }

    /// Create a color from RGBA values (0-255).
    #[must_use]
    pub const fn from_rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: r as f32 / 255.0,
            g: g as f32 / 255.0,
            b: b as f32 / 255.0,
            a: a as f32 / 255.0,
        }
    }

    /// Convert to RGBA u8 array.
    #[must_use]
    pub fn to_rgba8(&self) -> [u8; 4] {
        [
            unorm8(self.r),
            unorm8(self.g),
            unorm8(self.b),
            unorm8(self.a),
        ]
    }
}

/// Texture format for render targets and textures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TextureFormat {
    /// Single-channel 8-bit unsigned normalized (red only)
    R8Unorm,
    /// Two-channel 8-bit unsigned normalized (red + green)
    Rg8Unorm,
    /// 8-bit RGBA, sRGB color space
    Rgba8UnormSrgb,
    /// 8-bit RGBA, linear color space
    #[default]
    Rgba8Unorm,
    /// 8-bit BGRA, sRGB color space
    Bgra8UnormSrgb,
    /// 8-bit BGRA, linear color space
    Bgra8Unorm,
    /// 16-bit RGBA float
    Rgba16Float,
    /// 32-bit RGBA float
    Rgba32Float,
}

impl TextureFormat {
    /// Get the number of bytes per pixel.
    #[must_use]
    pub const fn bytes_per_pixel(&self) -> u32 {
        match self {
            Self::R8Unorm => 1,
            Self::Rg8Unorm => 2,
            Self::Rgba8UnormSrgb | Self::Rgba8Unorm | Self::Bgra8UnormSrgb | Self::Bgra8Unorm => 4,
            Self::Rgba16Float => 8,
            Self::Rgba32Float => 16,
        }
    }
}

/// Workgroup-count triple for compute dispatch (direct or indirect).
///
/// Matches `ngpu_std.types.DispatchShape` in shaders. When held in a device
/// buffer, the first 12 bytes at the dispatch offset are consumed by
/// indirect dispatch commands (`vkCmdDispatchIndirect` / DX12 `ExecuteIndirect`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Pod, Zeroable)]
pub struct DispatchShape {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl DispatchShape {
    /// Create a workgroup-count triple.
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

/// Use-time access direction for a resource descriptor slot.
///
/// Passed to [`crate::api::Buffer::bindless_id`], [`crate::api::Texture::bindless_id`], and related
/// accessors to select the correct descriptor pool entry for how the resource
/// will be used in the current dispatch — read-only, write-only, or read-write.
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

/// DX12 bindless descriptor view kind for a push-constant slot.
///
/// Scattered buffers get separate SRV and UAV heap indices; binding the wrong
/// one compiles but reads zeros on WARP (and may misbehave on hardware).
#[cfg(all(feature = "dx12", target_os = "windows"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum BindlessSlotKind {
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

/// Buffer kind / data access pattern for buffers.
///
/// This describes how threads will access the buffer, which determines
/// hardware optimization strategies:
///
/// - `Scattered`: Any thread can access any address. No coherence assumptions.
/// - `Broadcast`: All threads read the same address. Hardware can broadcast
///   a single fetch to the entire wave (32-64 threads).
///
/// When creating buffers with [`crate::api::Device::create_buffer_init`], the inferred
/// element stride must match what the shader expects. Passing `&[u8]` (e.g. from
/// `bytemuck::bytes_of`) sets stride to 1 byte; for structured data use a typed slice or
/// [`crate::api::Device::create_buffer`] with an explicit element stride.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BufferKind {
    /// Any thread, any address, read/write. No coherence assumptions.
    ///
    /// Structured-buffer views use the buffer's recorded **element stride** (from
    /// [`crate::api::Device::create_buffer`]).
    ///
    /// Maps to storage buffers (`StructuredBuffer`, `RWStructuredBuffer` in shaders).
    #[default]
    Scattered,
    /// All threads read the same address. Hardware can broadcast a single
    /// fetch to the entire wave. Maps to uniform buffers (Vulkan/Metal) or
    /// constant buffers (DX12/HLSL) depending on the backend.
    Broadcast,
}

/// How costly in-place buffer resize (`resize_to`) is on this device.
///
/// Phase 1 uses [`Self::Copy`] on all backends. Later phases may report
/// [`Self::Constant`] (oversized + demand paging) or [`Self::PageBind`] (sparse).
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

/// Category of a resource descriptor slot.
///
/// Ngpu's bindless argument buffers / descriptor heaps are organized into
/// separate pools per access pattern. A resource index is only meaningful
/// relative to its category — e.g. a `Scattered` slot #3 and a `Broadcast`
/// slot #3 refer to different physical entries on Metal (`storageBuffers[3]`
/// vs `uniformBuffers[3]`) even though the `u32` indices are identical.
///
/// Capturing the category alongside the index lets the CPU API and the
/// shader-side `ngpu_std` access functions be type-checked against each
/// other — see [`ResourceHandle`].
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub enum ResourceCategory {
    /// Storage-buffer slot. Used with `ngpu_scattered<T>` / `ngpu_buf_ro<T>`
    /// (both shader functions index the same pool).
    Scattered,
    /// Uniform / constant-buffer slot. Used with `ngpu_broadcast<T>`.
    Broadcast,
    /// Storage-image (writable texture) slot. Used with `ngpu_direct_spatial<T>`.
    StorageImage,
    /// Sampled-texture slot. Used with `ngpu_interpolated<T>`.
    Texture,
    /// Sampler slot. Used with `ngpu_filter`.
    Sampler,
    /// Acceleration-structure slot. Used with `ngpu_accel` / `Accel`.
    Accel,
}

impl ResourceCategory {
    /// Short human-readable name for diagnostics.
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

    /// True if this handle can satisfy a shader slot declared as `expected`.
    ///
    /// `Scattered` and `Broadcast` are strictly distinct (different pools on Metal,
    /// different descriptor types on Vulkan/DX12). `StorageImage`, `Texture`, and
    /// `Sampler` are likewise non-interchangeable.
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

/// Opaque typed resource descriptor identity: `(category, index)`.
///
/// Ngpu's resources (`Buffer`, `Texture`, `Sampler`) expose `handle(access)`
/// which returns one of these. Equality and hashing are stable for a live
/// descriptor identity, so callers may compare handles without observing the underlying heap slot.
///
/// The raw descriptor index is crate-private (`index`) so backends may
/// reinterpret slots without a public heap-index contract.
/// Push-constant / bind paths that accept `ResourceHandle` validate the
/// handle's [`ResourceCategory`] against shader reflection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResourceHandle {
    category: ResourceCategory,
    index: u32,
}

impl ResourceHandle {
    /// Build a handle from a category and raw index.
    pub(crate) const fn new(category: ResourceCategory, index: u32) -> Self {
        Self { category, index }
    }

    /// Raw descriptor index for this handle (crate-internal bindless plumbing).
    pub(crate) const fn index(self) -> u32 {
        self.index
    }

    /// Category this handle was tagged with at creation.
    #[must_use]
    pub const fn category(self) -> ResourceCategory {
        self.category
    }
}

/// Presentation mode controlling how frames are displayed.
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PresentMode {
    /// Vsync: wait for display refresh. No tearing, capped at display Hz.
    /// Maps to Metal `displaySyncEnabled=YES`, Vulkan `FIFO`, DX12 `Present(1)`.
    Fifo,
    /// Triple-buffered: latest frame queued, older frames dropped. Low latency + no tearing.
    /// Maps to Vulkan `MAILBOX`. Falls back to Fifo on Metal and some DX12 configurations.
    Mailbox,
    /// No sync: present immediately. May tear. Maximum throughput for benchmarks.
    /// Maps to Metal `displaySyncEnabled=NO`, Vulkan `IMMEDIATE`, DX12 `Present(0)`.
    Immediate,
    /// Let Ngpu choose (Mailbox if available, then Fifo).
    #[default]
    Auto,
}

/// Preferred swapchain pixel format class.
///
/// A preference, not a requirement: when the surface reports no matching format, creation
/// falls back to [`Self::Auto`]. Read the outcome with `Surface::format`.
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SurfaceFormatPreference {
    /// First 8-bit RGBA/BGRA format the surface reports (sRGB or UNORM).
    #[default]
    Auto,
    /// 8-bit UNORM: shaders write display-encoded values unchanged.
    NonSrgb,
    /// 8-bit sRGB: hardware encodes on write.
    Srgb,
    /// 16-bit float in extended-range linear sRGB.
    Hdr,
}

/// How the window compositor treats the alpha channel of presented frames.
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SurfaceAlphaMode {
    /// Opaque when supported, otherwise the first supported mode.
    #[default]
    Auto,
    /// Alpha ignored.
    Opaque,
    /// Color channels are premultiplied by alpha.
    PreMultiplied,
}

/// Formats, present modes and alpha modes a surface supports.
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SurfaceCapabilities {
    /// Swapchain formats expressible as [`TextureFormat`], without duplicates.
    pub formats: Vec<TextureFormat>,
    /// Concrete present modes ([`PresentMode::Auto`] is never listed).
    pub present_modes: Vec<PresentMode>,
    /// Concrete alpha modes ([`SurfaceAlphaMode::Auto`] is never listed).
    pub alpha_modes: Vec<SurfaceAlphaMode>,
}

/// Configuration for surface creation.
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Default)]
pub struct SurfaceConfig {
    /// Presentation mode (vsync strategy).
    pub present_mode: PresentMode,
    /// Optional depth buffer for 3D rendering.
    pub depth_format: Option<DepthFormat>,
    /// Preferred swapchain format class.
    pub format_preference: SurfaceFormatPreference,
    /// Compositor alpha handling. An unsupported explicit mode fails surface creation.
    pub alpha_mode: SurfaceAlphaMode,
}

/// Texture kind / spatial access pattern for textures and images.
///
/// This describes how the texture will be accessed:
///
/// - `Interpolated`: Hardware filtering between neighbors (texture units).
/// - `Direct`: Direct 2D/3D indexing without filtering, read/write.
/// - `DirectInterpolated`: Both storage (UAV) and sampled (SRV) access on the same texture.
///   Suitable for filter layers that are written by one pass and read with hardware bilinear
///   by the next.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TextureKind {
    /// Hardware filtering between neighbors (texture units).
    /// Maps to sampled images (`Texture2D` with sampler in shaders).
    #[default]
    Interpolated,
    /// Direct 2D/3D indexing, no filtering, read/write.
    /// Maps to storage images (`RWTexture2D` in shaders).
    Direct,
    /// Both UAV (storage/write via `DirectSpatial`) and SRV (sampled/read via `Interpolated`)
    /// access on the same underlying texture resource.
    ///
    /// The primary resource handle (returned by
    /// [`crate::Texture::handle`](ResourceAccess::Write)) is the storage slot;
    /// the secondary sampled handle is returned by
    /// [`crate::Texture::handle`](ResourceAccess::Read).
    DirectInterpolated,
}

bitflags! {
    /// Additional buffer flags for copy operations and CPU readback.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct BufferFlags: u32 {
        /// Can be used as a copy source.
        const COPY_SRC = 1 << 0;
        /// Can be used as a copy destination.
        const COPY_DST = 1 << 1;
        /// Placement hint: expect host reads of this buffer. Backends that can may keep the
        /// medium host-coherent so a read is a timeline wait plus a mapped pointer. Semantics are
        /// identical without the flag (a staged copy). This is not a public readback API by itself.
        ///
        /// Query [`crate::runtime::RuntimeFeatures::ZERO_COPY_STORAGE_READBACK`] to
        /// see whether this backend honors the hint with a mapped `take()`.
        const CPU_READABLE = 1 << 2;
        /// GPU-local storage (Metal: [`MTLStorageMode::Private`]), no CPU mapping.
        ///
        /// Intended for purely device-side buffers (e.g. frame scratch pools filled via blits /
        /// compute only). Cannot be combined with [`Self::CPU_READABLE`].
        ///
        /// **Backends**: implemented on Metal. Other backends treat this flag as unused for now.
        const GPU_ONLY = 1 << 3;
        /// Host-visible storage buffer for per-frame CPU writes (staging uploads).
        ///
        /// On Vulkan/Metal the buffer is persistently mapped for [`crate::api::Queue::write_buffer`].
        /// On Direct3D 12, storage buffers use a paired UPLOAD heap for CPU writes and
        /// a DEFAULT heap UAV for GPU access; a staging → device copy runs each submission.
        ///
        /// **Write contract:** [`crate::api::Queue::write_buffer`] on a `CPU_WRITABLE` buffer does
        /// **not** queue-order the host write behind in-flight GPU readers. Callers must
        /// only write when the buffer is **settled** (host-observed GPU progress past its
        /// last use) or **fresh** (never GPU-referenced). Arbitrary reuse with live GPU
        /// readers is a race (Vulkan/Metal host-visible semantics; DX12 applies at copy time).
        ///
        /// Only valid for [`BufferKind::Scattered`].
        /// Cannot be combined with [`Self::CPU_READABLE`] or [`Self::GPU_ONLY`].
        const CPU_WRITABLE = 1 << 4;
        /// Geometry buffer used as BLAS build input (vertex or index data).
        ///
        /// Vulkan adds `SHADER_DEVICE_ADDRESS` and acceleration-structure build-input
        /// usage. Other backends ignore extra bits that are not required.
        const ACCEL_INPUT = 1 << 5;
    }
}

/// Vertex attribute format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VertexFormat {
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Uint32,
    Sint32,
    Uint8x4,
    Unorm8x4,
}

impl VertexFormat {
    /// Get the size in bytes of this format.
    #[must_use]
    pub const fn size(&self) -> u32 {
        match self {
            Self::Float32x2 => 8,
            Self::Float32x3 => 12,
            Self::Float32x4 => 16,
            Self::Float32 | Self::Uint32 | Self::Sint32 | Self::Uint8x4 | Self::Unorm8x4 => 4,
        }
    }
}

/// Vertex attribute description.
#[derive(Debug, Clone)]
pub struct VertexAttribute {
    /// Shader location (e.g., `layout(location = 0)`).
    pub location: u32,
    /// Data format.
    pub format: VertexFormat,
    /// Byte offset within the vertex.
    pub offset: u32,
}

/// Vertex buffer layout.
#[derive(Debug, Clone)]
pub struct VertexBufferLayout {
    /// Stride in bytes between vertices.
    pub stride: u32,
    /// Attribute descriptions.
    pub attributes: Vec<VertexAttribute>,
}

impl VertexBufferLayout {
    /// Create an empty vertex layout.
    ///
    /// Use this when the shader doesn't read from vertex buffers
    /// (e.g., when using only `SV_VertexID` and storage buffers).
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            stride: 0,
            attributes: Vec::new(),
        }
    }

    /// Build a layout from a list of formats, inferring offsets and locations.
    ///
    /// Locations are assigned sequentially (0, 1, 2, ...). Offsets are computed
    /// by accumulating each format's byte size. The stride is taken from
    /// `size_of::<T>()`, and the method panics if the summed format sizes don't
    /// match — catching field-list mismatches immediately rather than producing
    /// silent GPU corruption.
    ///
    /// # Example
    ///
    /// ```rust
    /// use ngpu::types::{VertexBufferLayout, VertexFormat};
    ///
    /// #[repr(C)]
    /// struct MyVertex {
    ///     pos: [f32; 3],
    ///     uv: [f32; 2],
    ///     color: u32,
    /// }
    ///
    /// let layout = VertexBufferLayout::from_formats::<MyVertex>(&[
    ///     VertexFormat::Float32x3, // pos
    ///     VertexFormat::Float32x2, // uv
    ///     VertexFormat::Uint32,    // color
    /// ]);
    /// assert_eq!(layout.stride, 24);
    /// assert_eq!(layout.attributes.len(), 3);
    /// ```
    ///
    /// # Panics
    /// Panics when the total size of `formats` differs from `size_of::<T>()`.
    #[must_use]
    pub fn from_formats<T>(formats: &[VertexFormat]) -> Self {
        let mut offset = 0u32;
        let attributes: Vec<VertexAttribute> = formats
            .iter()
            .enumerate()
            .map(|(i, fmt)| {
                let attr = VertexAttribute {
                    location: sat_u32(i),
                    offset,
                    format: *fmt,
                };
                offset += fmt.size();
                attr
            })
            .collect();
        let expected_stride = sat_u32(std::mem::size_of::<T>());
        assert_eq!(
            offset,
            expected_stride,
            "VertexBufferLayout::from_formats: sum of format sizes ({offset}) != \
             size_of::<{}>() ({expected_stride}). Check field order and padding.",
            std::any::type_name::<T>(),
        );
        Self {
            stride: expected_stride,
            attributes,
        }
    }
}

/// Primitive topology for drawing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PrimitiveTopology {
    PointList,
    LineList,
    LineStrip,
    #[default]
    TriangleList,
    TriangleStrip,
}

/// Index buffer format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum IndexFormat {
    /// 16-bit unsigned indices (0-65535).
    #[default]
    Uint16,
    /// 32-bit unsigned indices (0-4 billion).
    Uint32,
}

impl IndexFormat {
    /// Get the size in bytes of one index.
    #[must_use]
    pub const fn size(&self) -> u32 {
        match self {
            Self::Uint16 => 2,
            Self::Uint32 => 4,
        }
    }
}

/// Type of GPU device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceType {
    /// Discrete GPU (dedicated graphics card).
    DiscreteGpu,
    /// Integrated GPU (part of CPU).
    IntegratedGpu,
    /// Software renderer (CPU).
    Cpu,
    /// Other/unknown.
    Other,
}

/// Shader compiler optimization level.
///
/// Controls how aggressively the Slang compiler optimizes generated SPIR-V / DXIL / Metal IR.
/// Use `None` to work around driver bugs in software renderers (e.g. lavapipe SSA corruption
/// across barriers).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OptimizationLevel {
    /// No optimization — preserves all loads and barriers exactly as written.
    None,
    /// Default balanced optimization.
    #[default]
    Default,
    /// Aggressive optimization.
    High,
    /// Maximum optimization (may be very slow to compile).
    Maximal,
}

/// Graphics backend type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendType {
    Vulkan,
    Metal,
    Dx12,
}

/// A simple 2D vertex with position and color.
/// Use for colored primitives (triangle, particles, etc.)
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct Vertex2D {
    pub position: [f32; 2],
    pub color: [f32; 4],
}

impl Vertex2D {
    #[must_use]
    pub const fn new(x: f32, y: f32, color: Color) -> Self {
        Self {
            position: [x, y],
            color: [color.r, color.g, color.b, color.a],
        }
    }

    /// Get the vertex buffer layout for this vertex type.
    #[must_use]
    pub fn layout() -> VertexBufferLayout {
        VertexBufferLayout::from_formats::<Self>(&[
            VertexFormat::Float32x2,
            VertexFormat::Float32x4,
        ])
    }
}

/// A 2D vertex with position and UV coordinates.
/// Use for textured/shader effects (plasma, gradient, etc.)
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct Vertex2DUv {
    pub position: [f32; 2],
    pub uv: [f32; 2],
}

impl Vertex2DUv {
    #[must_use]
    pub const fn new(x: f32, y: f32, u: f32, v: f32) -> Self {
        Self {
            position: [x, y],
            uv: [u, v],
        }
    }

    /// Get the vertex buffer layout for this vertex type.
    #[must_use]
    pub fn layout() -> VertexBufferLayout {
        VertexBufferLayout::from_formats::<Self>(&[
            VertexFormat::Float32x2,
            VertexFormat::Float32x2,
        ])
    }
}

use crate::buffer::StructuredBufferElement;
impl StructuredBufferElement for Vertex2D {}
impl StructuredBufferElement for Vertex2DUv {}

/// Depth/stencil texture format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DepthFormat {
    /// 16-bit depth, no stencil
    Depth16Unorm,
    /// 24-bit depth, no stencil (platform may use 32-bit internally)
    Depth24Plus,
    /// 24-bit depth + 8-bit stencil
    Depth24PlusStencil8,
    /// 32-bit floating point depth, no stencil
    Depth32Float,
    /// 32-bit floating point depth + 8-bit stencil
    Depth32FloatStencil8,
}

impl DepthFormat {
    /// Returns true if this format includes a stencil component.
    #[must_use]
    pub const fn has_stencil(&self) -> bool {
        matches!(self, Self::Depth24PlusStencil8 | Self::Depth32FloatStencil8)
    }
}

/// Depth comparison function for depth testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CompareFunction {
    /// Never passes.
    Never,
    /// Passes if new < current.
    #[default]
    Less,
    /// Passes if new == current.
    Equal,
    /// Passes if new <= current.
    LessEqual,
    /// Passes if new > current.
    Greater,
    /// Passes if new != current.
    NotEqual,
    /// Passes if new >= current.
    GreaterEqual,
    /// Always passes.
    Always,
}

/// Multiplier applied to the source or destination term of a blend equation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendFactor {
    /// `0`.
    Zero,
    /// `1`.
    One,
    /// Source color. On the alpha channel this is the source alpha on DX12.
    SrcColor,
    /// `1 - source color`. On the alpha channel this is `1 - source alpha` on DX12.
    OneMinusSrcColor,
    /// Source alpha.
    SrcAlpha,
    /// `1 - source alpha`.
    OneMinusSrcAlpha,
    /// Destination color. On the alpha channel this is the destination alpha on DX12.
    DstColor,
    /// `1 - destination color`. On the alpha channel this is `1 - destination alpha` on DX12.
    OneMinusDstColor,
    /// Destination alpha.
    DstAlpha,
    /// `1 - destination alpha`.
    OneMinusDstAlpha,
    /// `min(source alpha, 1 - destination alpha)`.
    SrcAlphaSaturated,
}

/// Operator combining the weighted source and destination terms.
///
/// `Min` and `Max` ignore both factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendOp {
    /// `src + dst`.
    Add,
    /// `src - dst`.
    Subtract,
    /// `dst - src`.
    ReverseSubtract,
    /// `min(src, dst)`.
    Min,
    /// `max(src, dst)`.
    Max,
}

/// Blend equation of one channel group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlendComponent {
    /// Source multiplier.
    pub src_factor: BlendFactor,
    /// Destination multiplier.
    pub dst_factor: BlendFactor,
    /// Combining operator.
    pub op: BlendOp,
}

/// Blend equations for the color and alpha channels of the render target.
///
/// `None` in [`crate::RenderPipelineDesc::blend`] writes the fragment output unmodified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlendState {
    /// RGB equation.
    pub color: BlendComponent,
    /// Alpha equation.
    pub alpha: BlendComponent,
}

impl BlendState {
    /// Straight-alpha "over": `src * a + dst * (1 - a)`.
    pub const ALPHA: Self = Self {
        color: BlendComponent {
            src_factor: BlendFactor::SrcAlpha,
            dst_factor: BlendFactor::OneMinusSrcAlpha,
            op: BlendOp::Add,
        },
        alpha: BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::OneMinusSrcAlpha,
            op: BlendOp::Add,
        },
    };

    /// Premultiplied-alpha "over": `src + dst * (1 - a)`.
    pub const PREMULTIPLIED: Self = Self {
        color: BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::OneMinusSrcAlpha,
            op: BlendOp::Add,
        },
        alpha: BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::OneMinusSrcAlpha,
            op: BlendOp::Add,
        },
    };

    /// Additive: `src * a + dst`.
    pub const ADDITIVE: Self = Self {
        color: BlendComponent {
            src_factor: BlendFactor::SrcAlpha,
            dst_factor: BlendFactor::One,
            op: BlendOp::Add,
        },
        alpha: BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::One,
            op: BlendOp::Add,
        },
    };
}

/// Depth/stencil state for render pipelines.
#[derive(Debug, Clone)]
pub struct DepthStencilState {
    /// Depth format to use. Must match the render target's depth format.
    pub format: DepthFormat,
    /// Whether to write depth values.
    pub depth_write_enabled: bool,
    /// Comparison function for depth test.
    pub depth_compare: CompareFunction,
}

impl Default for DepthStencilState {
    fn default() -> Self {
        Self {
            format: DepthFormat::Depth24Plus,
            depth_write_enabled: true,
            depth_compare: CompareFunction::Less,
        }
    }
}

bitflags! {
    /// Channels written to a color target.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ColorWrites: u8 {
        /// Red channel.
        const RED = 1 << 0;
        /// Green channel.
        const GREEN = 1 << 1;
        /// Blue channel.
        const BLUE = 1 << 2;
        /// Alpha channel.
        const ALPHA = 1 << 3;
        /// All channels.
        const ALL = Self::RED.bits() | Self::GREEN.bits() | Self::BLUE.bits() | Self::ALPHA.bits();
    }
}

impl Default for ColorWrites {
    fn default() -> Self {
        Self::ALL
    }
}

/// Format, blend, and write mask of one pipeline color target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ColorTargetState {
    /// Target format; must equal the render-target attachment format.
    pub format: TextureFormat,
    /// Blend state; `None` replaces the target.
    pub blend: Option<BlendState>,
    /// Written channels.
    pub write_mask: ColorWrites,
}

bitflags! {
    /// Additional texture flags for copy and render operations.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct TextureFlags: u32 {
        /// Can be used as a copy source.
        const COPY_SRC = 1 << 0;
        /// Can be used as a copy destination.
        const COPY_DST = 1 << 1;
        /// Can be used as a render attachment.
        const RENDER_TARGET = 1 << 2;
    }
}

/// Texture addressing mode for coordinates outside [0, 1].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AddressMode {
    /// Clamp to edge color.
    #[default]
    ClampToEdge,
    /// Repeat the texture.
    Repeat,
    /// Mirror and repeat the texture.
    MirrorRepeat,
}

/// Texture filtering mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FilterMode {
    /// Nearest-neighbor sampling (blocky).
    #[default]
    Nearest,
    /// Linear interpolation (smooth).
    Linear,
}

/// Sampler descriptor for texture sampling.
#[derive(Debug, Clone)]
pub struct SamplerDesc {
    /// Addressing mode for U (horizontal) coordinate.
    pub address_mode_u: AddressMode,
    /// Addressing mode for V (vertical) coordinate.
    pub address_mode_v: AddressMode,
    /// Addressing mode for W (depth) coordinate.
    pub address_mode_w: AddressMode,
    /// Magnification filter (when texture is enlarged).
    pub mag_filter: FilterMode,
    /// Minification filter (when texture is shrunk).
    pub min_filter: FilterMode,
    /// Mipmap filter mode.
    pub mipmap_filter: FilterMode,
    /// Maximum anisotropic filtering level (1.0 = disabled).
    pub max_anisotropy: f32,
    /// Compare function for depth textures (None = no comparison).
    pub compare: Option<CompareFunction>,
    /// Minimum LOD clamp.
    pub lod_min_clamp: f32,
    /// Maximum LOD clamp.
    pub lod_max_clamp: f32,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        Self {
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Nearest,
            mipmap_filter: FilterMode::Nearest,
            max_anisotropy: 1.0,
            compare: None,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
        }
    }
}

/// 他 API が所有するネイティブ資源のハンドル値（非 0）。
///
/// 値の解釈（`HANDLE`・`IOSurfaceRef`）は [`ExternalHandle`] の各 variant が定める。
/// ngpu は値を保持するだけで、参照カウントを増減しない。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NativeHandle(std::num::NonZeroUsize);

impl NativeHandle {
    /// 0 以外の生値から作る。0 は `None`。
    #[must_use]
    pub const fn new(raw: usize) -> Option<Self> {
        match std::num::NonZeroUsize::new(raw) {
            Some(raw) => Some(Self(raw)),
            None => None,
        }
    }

    /// 生値。
    #[must_use]
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// dma-buf のメモリプレーン配置。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaBufPlane {
    /// `ExternalHandle::DmaBuf::fds` の添字。異なる添字が混在する画像は disjoint 取り込みになる。
    pub fd_index: usize,
    /// fd 内のバイトオフセット。
    pub offset: u64,
    /// 行ピッチ（バイト）。
    pub row_pitch: u64,
}

/// 外部から取り込む資源の種別。
///
/// 所有権: ngpu は取り込み時に必要な複製（dma-buf は `dup`）だけを取る。
/// 渡した fd / ハンドルの寿命と解放は呼び出し側（デコーダ）に残る。
#[derive(Debug)]
pub enum ExternalHandle {
    /// Linux dma-buf。全プレーンが同一 `fd_index` なら 1 メモリ、異なれば disjoint 画像。
    #[cfg(unix)]
    DmaBuf {
        /// 画像全体を裏付ける dma-buf の fd。
        fds: Vec<std::os::fd::OwnedFd>,
        /// DRM format modifier。
        modifier: u64,
        /// メモリプレーン配置（形式のプレーン順）。
        planes: Vec<DmaBufPlane>,
    },
    /// Windows 共有ハンドル（`ID3D12Device::OpenSharedHandle` 用）。
    Win32Shared(NativeHandle),
    /// macOS の `IOSurfaceRef`。
    IoSurface(NativeHandle),
}

/// 外部同期オブジェクトの種別。
#[derive(Debug)]
pub enum ExternalFenceHandle {
    /// Vulkan timeline semaphore の opaque fd。
    #[cfg(unix)]
    OpaqueFd(std::os::fd::OwnedFd),
    /// `ID3D12Fence` の共有ハンドル。
    Win32Shared(NativeHandle),
    /// `MTLSharedEvent` のオブジェクトポインタ。
    MetalSharedEvent(NativeHandle),
}

/// 生成側（デコーダ）の完了を示す同期点。`value` に達するまで取り込み画像を使わない。
///
/// 取り込み時にホストで `value` 到達を待ってから、最初の GPU 使用を許可する。
#[derive(Debug)]
pub struct ExternalFence {
    /// 同期オブジェクト。
    pub handle: ExternalFenceHandle,
    /// 待機するタイムライン値。
    pub value: u64,
}

/// 外部画像の 1 プレーン。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExternalPlane {
    /// プレーンの幅（ピクセル）。
    pub width: u32,
    /// プレーンの高さ（ピクセル）。
    pub height: u32,
    /// プレーンの読み取り形式。
    pub format: TextureFormat,
}

/// 外部画像の取り込み記述子。`planes[0]` が画像全体の寸法を定める。
#[derive(Debug)]
pub struct ExternalTextureDesc<'a> {
    /// デバッグ名。
    pub label: Option<&'a str>,
    /// プレーン一覧（1 以上 3 以下）。
    pub planes: &'a [ExternalPlane],
    /// 取り込み元。
    pub handle: &'a ExternalHandle,
    /// 画像の生成完了を示す同期点。`None` は同期済みとして扱う。
    pub acquire: Option<&'a ExternalFence>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_color_from_rgb() {
        let color = Color::from_rgb(255, 128, 0);
        assert!((color.r - 1.0).abs() < 0.01);
        assert!((color.g - 0.502).abs() < 0.01);
        assert!((color.b - 0.0).abs() < 0.01);
        assert!((color.a - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_color_to_rgba8() {
        let color = Color {
            r: 1.0,
            g: 0.5,
            b: 0.0,
            a: 1.0,
        };
        let rgba = color.to_rgba8();
        assert_eq!(rgba[0], 255);
        assert_eq!(rgba[1], 127);
        assert_eq!(rgba[2], 0);
        assert_eq!(rgba[3], 255);
    }

    #[test]
    fn test_color_constants() {
        assert_eq!(Color::BLACK.r, 0.0);
        assert_eq!(Color::WHITE.r, 1.0);
        assert_eq!(Color::RED.r, 1.0);
        assert_eq!(Color::RED.g, 0.0);
    }

    #[test]
    fn test_texture_format_bytes_per_pixel() {
        assert_eq!(TextureFormat::R8Unorm.bytes_per_pixel(), 1);
        assert_eq!(TextureFormat::Rg8Unorm.bytes_per_pixel(), 2);
        assert_eq!(TextureFormat::Rgba8Unorm.bytes_per_pixel(), 4);
        assert_eq!(TextureFormat::Rgba16Float.bytes_per_pixel(), 8);
        assert_eq!(TextureFormat::Rgba32Float.bytes_per_pixel(), 16);
    }

    #[test]
    fn test_vertex_format_size() {
        assert_eq!(VertexFormat::Float32.size(), 4);
        assert_eq!(VertexFormat::Float32x2.size(), 8);
        assert_eq!(VertexFormat::Float32x3.size(), 12);
        assert_eq!(VertexFormat::Float32x4.size(), 16);
    }

    #[test]
    fn test_vertex2d_layout() {
        let layout = Vertex2D::layout();
        assert_eq!(layout.stride, 24);
        assert_eq!(layout.attributes.len(), 2);
        assert_eq!(layout.attributes[0].location, 0);
        assert_eq!(layout.attributes[1].location, 1);
    }

    #[test]
    fn test_vertex2duv_layout() {
        let layout = Vertex2DUv::layout();
        assert_eq!(layout.stride, 16);
        assert_eq!(layout.attributes.len(), 2);
    }

    #[test]
    fn test_buffer_flags() {
        let flags = BufferFlags::COPY_SRC | BufferFlags::COPY_DST;
        assert!(flags.contains(BufferFlags::COPY_SRC));
        assert!(flags.contains(BufferFlags::COPY_DST));
    }

    #[test]
    fn test_buffer_kind_default() {
        assert_eq!(BufferKind::default(), BufferKind::Scattered);
    }

    #[test]
    fn test_texture_kind_default() {
        assert_eq!(TextureKind::default(), TextureKind::Interpolated);
    }

    #[test]
    fn test_index_format_size() {
        assert_eq!(IndexFormat::Uint16.size(), 2);
        assert_eq!(IndexFormat::Uint32.size(), 4);
    }

    #[test]
    fn test_index_format_default() {
        assert_eq!(IndexFormat::default(), IndexFormat::Uint16);
    }

    #[test]
    fn test_depth_format_has_stencil() {
        assert!(!DepthFormat::Depth16Unorm.has_stencil());
        assert!(!DepthFormat::Depth24Plus.has_stencil());
        assert!(DepthFormat::Depth24PlusStencil8.has_stencil());
        assert!(!DepthFormat::Depth32Float.has_stencil());
        assert!(DepthFormat::Depth32FloatStencil8.has_stencil());
    }

    #[test]
    fn test_compare_function_default() {
        assert_eq!(CompareFunction::default(), CompareFunction::Less);
    }

    #[test]
    fn test_depth_stencil_state_default() {
        let state = DepthStencilState::default();
        assert_eq!(state.format, DepthFormat::Depth24Plus);
        assert!(state.depth_write_enabled);
        assert_eq!(state.depth_compare, CompareFunction::Less);
    }

    #[test]
    fn test_dispatch_shape_size() {
        assert_eq!(std::mem::size_of::<DispatchShape>(), 12);
    }

    #[test]
    fn test_texture_flags() {
        let flags = TextureFlags::COPY_SRC | TextureFlags::COPY_DST;
        assert!(flags.contains(TextureFlags::COPY_SRC));
        assert!(flags.contains(TextureFlags::COPY_DST));
        assert!(!flags.contains(TextureFlags::RENDER_TARGET));
    }

    #[test]
    fn test_address_mode_default() {
        assert_eq!(AddressMode::default(), AddressMode::ClampToEdge);
    }

    #[test]
    fn test_filter_mode_default() {
        assert_eq!(FilterMode::default(), FilterMode::Nearest);
    }

    #[test]
    fn test_sampler_desc_default() {
        let desc = SamplerDesc::default();
        assert_eq!(desc.address_mode_u, AddressMode::ClampToEdge);
        assert_eq!(desc.address_mode_v, AddressMode::ClampToEdge);
        assert_eq!(desc.address_mode_w, AddressMode::ClampToEdge);
        assert_eq!(desc.mag_filter, FilterMode::Nearest);
        assert_eq!(desc.min_filter, FilterMode::Nearest);
        assert_eq!(desc.mipmap_filter, FilterMode::Nearest);
        assert_eq!(desc.max_anisotropy, 1.0);
        assert!(desc.compare.is_none());
        assert_eq!(desc.lod_min_clamp, 0.0);
        assert_eq!(desc.lod_max_clamp, 32.0);
    }
}
