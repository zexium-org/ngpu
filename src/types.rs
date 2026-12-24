//! Common types used throughout Ngpu.

use crate::checked::{sat_u32, unorm8};
use bitflags::bitflags;
use bytemuck::{Pod, Zeroable};

/// RGBA color, components 0.0-1.0.
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

/// Attachment load operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadOp<T> {
    /// Depend on prior contents.
    Load,
    /// Clear the attachment to this value at pass begin.
    Clear(T),
    /// Discard prior contents.
    Discard,
}

impl<T> LoadOp<T> {
    /// True when the pass does not depend on prior contents.
    #[must_use]
    pub const fn overwrites(&self) -> bool {
        matches!(self, Self::Clear(_) | Self::Discard)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StoreOp {
    /// Keep the rendered contents.
    #[default]
    Store,
    /// Contents are undefined after the pass.
    Discard,
}

/// Max color attachments per target/pipeline.
pub const MAX_COLOR_TARGETS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorPassOps {
    pub index: u32,
    pub load: LoadOp<Color>,
    pub store: StoreOp,
}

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
    /// Samples per pixel.
    pub samples: SampleCount,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SampleCount {
    #[default]
    X1,
    X2,
    X4,
    X8,
}

impl SampleCount {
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
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct SampleCounts: u8 {
        const X1 = 1 << 0;
        const X2 = 1 << 1;
        const X4 = 1 << 2;
        const X8 = 1 << 3;
    }
}

/// Per-format multisample support of an adapter.
#[derive(Debug, Clone, Copy)]
pub struct SampleSupport([(TextureFormat, SampleCounts); 10]);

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
                F::R16Unorm,
                F::Rg16Unorm,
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

    #[must_use]
    pub const fn from_rgb(r: u8, g: u8, b: u8) -> Self {
        Self {
            r: r as f32 / 255.0,
            g: g as f32 / 255.0,
            b: b as f32 / 255.0,
            a: 1.0,
        }
    }

    #[must_use]
    pub const fn from_rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: r as f32 / 255.0,
            g: g as f32 / 255.0,
            b: b as f32 / 255.0,
            a: a as f32 / 255.0,
        }
    }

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TextureFormat {
    R8Unorm,
    Rg8Unorm,
    Rgba8UnormSrgb,
    #[default]
    Rgba8Unorm,
    Bgra8UnormSrgb,
    Bgra8Unorm,
    Rgba16Float,
    Rgba32Float,
    /// 16-bit unorm; P010 Y plane view of an external image.
    R16Unorm,
    /// 16-bit unorm pair; P010 UV plane view of an external image.
    Rg16Unorm,
}

impl TextureFormat {
    /// sRGB-encoded formats; they have no typed storage (UAV) view, so
    /// texture creation rejects them with a storage kind.
    pub(crate) const fn is_srgb(self) -> bool {
        matches!(self, Self::Rgba8UnormSrgb | Self::Bgra8UnormSrgb)
    }

    #[must_use]
    pub const fn bytes_per_pixel(&self) -> u32 {
        match self {
            Self::R8Unorm => 1,
            Self::Rg8Unorm | Self::R16Unorm => 2,
            Self::Rgba8UnormSrgb
            | Self::Rgba8Unorm
            | Self::Bgra8UnormSrgb
            | Self::Bgra8Unorm
            | Self::Rg16Unorm => 4,
            Self::Rgba16Float => 8,
            Self::Rgba32Float => 16,
        }
    }
}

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

#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PresentMode {
    /// Vsync (Metal displaySync, Vulkan FIFO, DX12 `Present(1)`).
    Fifo,
    /// Latest frame wins, no tearing; falls back to Fifo where unsupported.
    Mailbox,
    /// No sync, may tear (Metal displaySync off, Vulkan IMMEDIATE, `Present(0)`).
    Immediate,
    /// Mailbox if available, else Fifo.
    #[default]
    Auto,
}

/// Format preference, not a requirement; falls back to [`Self::Auto`].
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SurfaceFormatPreference {
    /// First reported 8-bit RGBA/BGRA format.
    #[default]
    Auto,
    /// 8-bit UNORM; values written unchanged.
    NonSrgb,
    /// 8-bit sRGB; hardware encodes on write.
    Srgb,
    /// 16-bit float extended-range linear sRGB.
    Hdr,
}

#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SurfaceAlphaMode {
    /// Opaque if supported, else first supported.
    #[default]
    Auto,
    Opaque,
    /// Premultiplied by alpha.
    PreMultiplied,
}

#[cfg(feature = "graphics")]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SurfaceCapabilities {
    /// Supported formats, deduplicated.
    pub formats: Vec<TextureFormat>,
    /// Concrete modes; [`PresentMode::Auto`] never listed.
    pub present_modes: Vec<PresentMode>,
    /// Concrete modes; [`SurfaceAlphaMode::Auto`] never listed.
    pub alpha_modes: Vec<SurfaceAlphaMode>,
}

#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Default)]
pub struct SurfaceConfig {
    pub present_mode: PresentMode,
    /// Optional depth buffer.
    pub depth_format: Option<DepthFormat>,
    pub format_preference: SurfaceFormatPreference,
    /// Unsupported explicit mode fails creation.
    pub alpha_mode: SurfaceAlphaMode,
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

#[derive(Debug, Clone)]
pub struct VertexAttribute {
    /// Shader location.
    pub location: u32,
    pub format: VertexFormat,
    /// Byte offset in the vertex.
    pub offset: u32,
}

#[derive(Debug, Clone)]
pub struct VertexBufferLayout {
    /// Vertex stride in bytes.
    pub stride: u32,
    pub attributes: Vec<VertexAttribute>,
}

impl VertexBufferLayout {
    /// Empty layout for `SV_VertexID`-only shaders.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            stride: 0,
            attributes: Vec::new(),
        }
    }

    /// Layout from formats; sequential locations, stride `size_of::<T>()`.
    ///
    /// # Panics
    /// Format sizes do not sum to `size_of::<T>()`.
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PrimitiveTopology {
    PointList,
    LineList,
    LineStrip,
    #[default]
    TriangleList,
    TriangleStrip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum IndexFormat {
    #[default]
    Uint16,
    Uint32,
}

impl IndexFormat {
    #[must_use]
    pub const fn size(&self) -> u32 {
        match self {
            Self::Uint16 => 2,
            Self::Uint32 => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceType {
    DiscreteGpu,
    IntegratedGpu,
    Cpu,
    Other,
}

/// Slang optimization level; `None` works around driver bugs.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OptimizationLevel {
    /// No optimization; loads/barriers preserved.
    None,
    #[default]
    Default,
    High,
    /// Maximum optimization; slow to compile.
    Maximal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendType {
    Vulkan,
    Metal,
    Dx12,
}

/// 2D position+color vertex.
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

    #[must_use]
    pub fn layout() -> VertexBufferLayout {
        VertexBufferLayout::from_formats::<Self>(&[
            VertexFormat::Float32x2,
            VertexFormat::Float32x4,
        ])
    }
}

/// 2D position+UV vertex.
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DepthFormat {
    Depth16Unorm,
    Depth24Plus,
    Depth24PlusStencil8,
    Depth32Float,
    Depth32FloatStencil8,
}

impl DepthFormat {
    #[must_use]
    pub const fn has_stencil(&self) -> bool {
        matches!(self, Self::Depth24PlusStencil8 | Self::Depth32FloatStencil8)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CompareFunction {
    Never,
    #[default]
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendFactor {
    Zero,
    One,
    /// Source color (source alpha on DX12 alpha channel).
    SrcColor,
    /// `1 - source color` (DX12 alpha: `1 - source alpha`).
    OneMinusSrcColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    /// Destination color (destination alpha on DX12 alpha channel).
    DstColor,
    /// `1 - destination color` (DX12 alpha: `1 - destination alpha`).
    OneMinusDstColor,
    DstAlpha,
    OneMinusDstAlpha,
    /// `min(source alpha, 1 - destination alpha)`.
    SrcAlphaSaturated,
}

/// Blend operator; `Min`/`Max` ignore factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendOp {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlendComponent {
    pub src_factor: BlendFactor,
    pub dst_factor: BlendFactor,
    pub op: BlendOp,
}

/// Color/alpha blend equations; `None` blend writes output unmodified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlendState {
    pub color: BlendComponent,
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

#[derive(Debug, Clone)]
pub struct DepthStencilState {
    /// Must match the target depth format.
    pub format: DepthFormat,
    pub depth_write_enabled: bool,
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
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ColorWrites: u8 {
        const RED = 1 << 0;
        const GREEN = 1 << 1;
        const BLUE = 1 << 2;
        const ALPHA = 1 << 3;
        const ALL = Self::RED.bits() | Self::GREEN.bits() | Self::BLUE.bits() | Self::ALPHA.bits();
    }
}

impl Default for ColorWrites {
    fn default() -> Self {
        Self::ALL
    }
}

/// One pipeline color target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ColorTargetState {
    /// Must equal the attachment format.
    pub format: TextureFormat,
    /// `None` replaces the target.
    pub blend: Option<BlendState>,
    pub write_mask: ColorWrites,
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct TextureFlags: u32 {
        const COPY_SRC = 1 << 0;
        const COPY_DST = 1 << 1;
        const RENDER_TARGET = 1 << 2;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AddressMode {
    #[default]
    ClampToEdge,
    Repeat,
    MirrorRepeat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FilterMode {
    #[default]
    Nearest,
    Linear,
}

#[derive(Debug, Clone)]
pub struct SamplerDesc {
    pub address_mode_u: AddressMode,
    pub address_mode_v: AddressMode,
    pub address_mode_w: AddressMode,
    pub mag_filter: FilterMode,
    pub min_filter: FilterMode,
    pub mipmap_filter: FilterMode,
    /// Max anisotropy (1.0 disables).
    pub max_anisotropy: f32,
    /// Depth compare; `None` disables.
    pub compare: Option<CompareFunction>,
    pub lod_min_clamp: f32,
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

/// Nonzero native handle owned by another API; interpretation is per
/// [`ExternalHandle`] variant. ngpu never refcounts it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NativeHandle(std::num::NonZeroUsize);

impl NativeHandle {
    /// From a nonzero raw value; 0 is `None`.
    #[must_use]
    pub const fn new(raw: usize) -> Option<Self> {
        match std::num::NonZeroUsize::new(raw) {
            Some(raw) => Some(Self(raw)),
            None => None,
        }
    }

    #[must_use]
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaBufPlane {
    /// Index into `ExternalHandle::DmaBuf::fds`; mixed indices are disjoint.
    pub fd_index: usize,
    pub offset: u64,
    pub row_pitch: u64,
}

/// External resource kind. ngpu duplicates only what import needs
/// (dma-buf `dup`); caller keeps ownership of fd/handle.
#[derive(Debug)]
pub enum ExternalHandle {
    /// Linux dma-buf; one `fd_index` is one memory, mixed is disjoint.
    #[cfg(unix)]
    DmaBuf {
        /// Fds backing the whole image.
        fds: Vec<std::os::fd::OwnedFd>,
        modifier: u64,
        /// Plane layout in format plane order.
        planes: Vec<DmaBufPlane>,
    },
    /// Windows shared handle (`OpenSharedHandle`).
    Win32Shared(NativeHandle),
    /// macOS `IOSurfaceRef`.
    IoSurface(NativeHandle),
}

/// External synchronization object kind.
#[derive(Debug)]
pub enum ExternalFenceHandle {
    /// Vulkan timeline semaphore opaque fd.
    #[cfg(unix)]
    OpaqueFd(std::os::fd::OwnedFd),
    /// `ID3D12Fence` shared handle.
    Win32Shared(NativeHandle),
    /// `MTLSharedEvent` pointer.
    MetalSharedEvent(NativeHandle),
}

/// Producer completion point; host waits for `value` at import before
/// first GPU use.
#[derive(Debug)]
pub struct ExternalFence {
    pub handle: ExternalFenceHandle,
    /// Timeline value to wait for.
    pub value: u64,
}

/// One external-image plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExternalPlane {
    /// Plane width in pixels.
    pub width: u32,
    /// Plane height in pixels.
    pub height: u32,
    /// Plane read format.
    pub format: TextureFormat,
}

/// External import descriptor; `planes[0]` sets image dimensions.
#[derive(Debug)]
pub struct ExternalTextureDesc<'a> {
    pub label: Option<&'a str>,
    /// Planes (1 to 3).
    pub planes: &'a [ExternalPlane],
    pub handle: &'a ExternalHandle,
    /// Producer completion; `None` means already synchronized.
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
