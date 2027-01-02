use crate::checked::unorm8;
use bitflags::bitflags;
use bytemuck::{Pod, Zeroable};

use super::DepthFormat;

/// RGBA color, components 0.0-1.0.
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Color {
    /// Red component, nominally `0.0..=1.0` (HDR values may exceed).
    pub r: f32,
    /// Green component, nominally `0.0..=1.0`.
    pub g: f32,
    /// Blue component, nominally `0.0..=1.0`.
    pub b: f32,
    /// Alpha component; `1.0` is opaque.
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
/// Attachment store operation at pass end.
pub enum StoreOp {
    /// Keep the rendered contents.
    #[default]
    Store,
    /// Contents are undefined after the pass.
    Discard,
}

/// Max color attachments per target/pipeline.
///
/// Portable contract, not a queried limit: D3D12
/// `D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT`
/// is 8, Metal render passes expose 8 color attachment slots, and
/// the Vulkan required limit for `maxColorAttachments` is 8 (the
/// Vulkan backend additionally checks the queried device limit).
pub const MAX_COLOR_TARGETS: usize = 8;

/// A draw range as first element plus count.
///
/// Unlike `Range<u32>`, a reversed range cannot be expressed, so the
/// draw entry points need no range validation.
///
/// ```rust
/// let range = ngpu::api::encoder::DrawRange::new(6, 6);
/// assert_eq!(range.first(), 6);
/// assert_eq!(range.count_of(), 6);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DrawRange {
    first: u32,
    count: u32,
}

impl DrawRange {
    /// Range starting at `first` with `count` elements.
    #[must_use]
    pub const fn new(first: u32, count: u32) -> Self {
        Self { first, count }
    }

    /// Range of `count` elements starting at zero.
    #[must_use]
    pub const fn count(count: u32) -> Self {
        Self { first: 0, count }
    }

    /// One instance starting at zero.
    pub const ONE: Self = Self::count(1);

    /// First element.
    #[must_use]
    pub const fn first(self) -> u32 {
        self.first
    }

    /// Element count.
    #[must_use]
    pub const fn count_of(self) -> u32 {
        self.count
    }
}

/// A scissor rectangle in target pixels.
///
/// Fields are private and construction is the only entry, so a
/// rectangle is always a plain extent; whether it fits the current
/// target is checked once when it is set on a pass, because the
/// target extent is a runtime value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ScissorRect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl ScissorRect {
    /// Rectangle at (`x`, `y`) with the given size.
    #[must_use]
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Left edge.
    #[must_use]
    pub const fn x(self) -> u32 {
        self.x
    }

    /// Top edge.
    #[must_use]
    pub const fn y(self) -> u32 {
        self.y
    }

    /// Width in pixels.
    #[must_use]
    pub const fn width(self) -> u32 {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub const fn height(self) -> u32 {
        self.height
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Load/store operations for one color attachment of a pass.
pub struct ColorPassOps {
    /// Attachment index within the target's color formats.
    pub index: u32,
    /// What happens to prior contents at pass begin.
    pub load: LoadOp<Color>,
    /// Whether rendered contents survive the pass.
    pub store: StoreOp,
}

#[derive(Debug, Clone, Copy)]
/// Render target shape: extent, attachment formats, depth, and MSAA.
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
/// MSAA samples per pixel for a render target.
pub enum SampleCount {
    #[default]
    /// No multisampling.
    X1,
    /// 2 samples per pixel.
    X2,
    /// 4 samples per pixel.
    X4,
    /// 8 samples per pixel.
    X8,
}

impl SampleCount {
    #[must_use]
    /// Samples per pixel as a number (`1`, `2`, `4`, or `8`).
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
    /// Set of supported MSAA sample counts, as reported per format.
    pub struct SampleCounts: u8 {
        /// 1 sample (no MSAA) is supported.
        const X1 = 1 << 0;
        /// 2 samples per pixel supported.
        const X2 = 1 << 1;
        /// 4 samples per pixel supported.
        const X4 = 1 << 2;
        /// 8 samples per pixel supported.
        const X8 = 1 << 3;
    }
}

/// Per-format multisample support of an adapter.
#[derive(Debug, Clone, Copy)]
pub struct SampleSupport([(TextureFormat, SampleCounts); 11]);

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
                F::R32Float,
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
    /// Opaque black `(0, 0, 0, 1)`.
    pub const BLACK: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };
    /// Opaque white `(1, 1, 1, 1)`.
    pub const WHITE: Self = Self {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    };
    /// Opaque red `(1, 0, 0, 1)`.
    pub const RED: Self = Self {
        r: 1.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };
    /// Opaque green `(0, 1, 0, 1)`.
    pub const GREEN: Self = Self {
        r: 0.0,
        g: 1.0,
        b: 0.0,
        a: 1.0,
    };
    /// Opaque blue `(0, 0, 1, 1)`.
    pub const BLUE: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 1.0,
        a: 1.0,
    };
    /// Opaque cornflower blue, the classic clear color.
    pub const CORNFLOWER_BLUE: Self = Self {
        r: 0.392,
        g: 0.584,
        b: 0.929,
        a: 1.0,
    };

    #[must_use]
    /// Opaque color from 8-bit sRGB-encoded components, scaled to `0.0..=1.0`.
    pub const fn from_rgb(r: u8, g: u8, b: u8) -> Self {
        Self {
            r: r as f32 / 255.0,
            g: g as f32 / 255.0,
            b: b as f32 / 255.0,
            a: 1.0,
        }
    }

    #[must_use]
    /// Color from 8-bit components including alpha, scaled to `0.0..=1.0`.
    pub const fn from_rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: r as f32 / 255.0,
            g: g as f32 / 255.0,
            b: b as f32 / 255.0,
            a: a as f32 / 255.0,
        }
    }

    #[must_use]
    /// 8-bit components, clamped to `0.0..=1.0` and rounded.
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
/// Texel format: channel count, bit depth, and encoding (unorm, sRGB, or float).
pub enum TextureFormat {
    /// One 8-bit unsigned-normalized channel.
    R8Unorm,
    /// Two 8-bit unsigned-normalized channels.
    Rg8Unorm,
    /// Four 8-bit channels, sRGB-encoded; sampling decodes to linear.
    Rgba8UnormSrgb,
    #[default]
    /// Four 8-bit unsigned-normalized channels, no color conversion.
    Rgba8Unorm,
    /// Four 8-bit channels in BGRA order, sRGB-encoded.
    Bgra8UnormSrgb,
    /// Four 8-bit channels in BGRA order, no color conversion.
    Bgra8Unorm,
    /// Four 16-bit float channels (HDR).
    Rgba16Float,
    /// Four 32-bit float channels.
    Rgba32Float,
    /// One 32-bit float channel.
    R32Float,
    /// 16-bit unorm; P010 Y plane view of an external image.
    R16Unorm,
    /// 16-bit unorm pair; P010 UV plane view of an external image.
    Rg16Unorm,
}

impl TextureFormat {
    #[must_use]
    /// Bytes one texel occupies in a tightly packed row.
    pub const fn bytes_per_pixel(&self) -> u32 {
        match self {
            Self::R8Unorm => 1,
            Self::Rg8Unorm | Self::R16Unorm => 2,
            Self::Rgba8UnormSrgb
            | Self::Rgba8Unorm
            | Self::Bgra8UnormSrgb
            | Self::Bgra8Unorm
            | Self::Rg16Unorm
            | Self::R32Float => 4,
            Self::Rgba16Float => 8,
            Self::Rgba32Float => 16,
        }
    }
}

/// Non-zero 2D extent in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Extent2D {
    width: std::num::NonZeroU32,
    height: std::num::NonZeroU32,
}

impl Extent2D {
    #[must_use]
    /// Extent from non-zero width and height in pixels.
    pub const fn new(width: std::num::NonZeroU32, height: std::num::NonZeroU32) -> Self {
        Self { width, height }
    }

    #[must_use]
    /// Width in pixels (non-zero).
    pub const fn width(self) -> std::num::NonZeroU32 {
        self.width
    }

    #[must_use]
    /// Height in pixels (non-zero).
    pub const fn height(self) -> std::num::NonZeroU32 {
        self.height
    }
}

/// Mip chain length: the full chain to 1x1, or an explicit count.
/// A count above the full chain for the extent is still a runtime
/// error at creation, because the extent is a runtime value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MipLevels {
    /// Full chain down to 1x1.
    #[default]
    Full,
    /// Exactly this many levels.
    Count(std::num::NonZeroU32),
}

impl MipLevels {
    /// A single mip level.
    pub const ONE: Self = Self::Count(std::num::NonZeroU32::MIN);
}

macro_rules! format_subset {
    ($name:ident, $doc:literal, $default:ident = $default_doc:literal, $($variant:ident = $variant_doc:literal),+ $(,)?) => {
        #[doc = $doc]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
        pub enum $name {
            #[doc = $default_doc]
            #[default]
            $default,
            $(#[doc = $variant_doc] $variant),+
        }

        impl $name {
            /// The underlying texture format.
            #[must_use]
            pub const fn get(self) -> TextureFormat {
                match self {
                    Self::$default => TextureFormat::$default,
                    $(Self::$variant => TextureFormat::$variant),+
                }
            }

            /// Narrow a runtime format; `None` when it is not in this subset.
            #[must_use]
            pub fn from_texture_format(format: TextureFormat) -> Option<Self> {
                let all = [Self::$default, $(Self::$variant),+];
                let mut index = 0;
                while let Some(candidate) = all.get(index) {
                    if candidate.get() as u8 == format as u8 {
                        return Some(*candidate);
                    }
                    index += 1;
                }
                None
            }
        }

        impl From<$name> for TextureFormat {
            fn from(format: $name) -> Self {
                format.get()
            }
        }
    };
}

format_subset!(
    SampledFormat,
    "Formats usable as a sampled (filtered) texture: every format.",
    Rgba8Unorm = "Four 8-bit unsigned-normalized channels, no color conversion.",
    R8Unorm = "One 8-bit unsigned-normalized channel.",
    Rg8Unorm = "Two 8-bit unsigned-normalized channels.",
    Rgba8UnormSrgb = "Four 8-bit channels, sRGB-encoded.",
    Bgra8UnormSrgb = "Four 8-bit channels in BGRA order, sRGB-encoded.",
    Bgra8Unorm = "Four 8-bit channels in BGRA order, no color conversion.",
    Rgba16Float = "Four 16-bit float channels (HDR).",
    Rgba32Float = "Four 32-bit float channels.",
    R32Float = "One 32-bit float channel.",
    R16Unorm = "One 16-bit unsigned-normalized channel (P010 Y plane).",
    Rg16Unorm = "Two 16-bit unsigned-normalized channels (P010 UV plane)."
);

format_subset!(
    StorageFormat,
    "Formats usable as a storage (UAV) texture. sRGB formats are excluded: they have no typed storage view on any backend.",
    Rgba8Unorm = "Four 8-bit unsigned-normalized channels, no color conversion.",
    R8Unorm = "One 8-bit unsigned-normalized channel.",
    Rg8Unorm = "Two 8-bit unsigned-normalized channels.",
    Bgra8Unorm = "Four 8-bit channels in BGRA order, no color conversion.",
    Rgba16Float = "Four 16-bit float channels (HDR).",
    Rgba32Float = "Four 32-bit float channels.",
    R32Float = "One 32-bit float channel.",
    R16Unorm = "One 16-bit unsigned-normalized channel (P010 Y plane).",
    Rg16Unorm = "Two 16-bit unsigned-normalized channels (P010 UV plane)."
);

format_subset!(
    RenderFormat,
    "Formats usable as a color attachment, matching the supported render-target format list in runtime capabilities.",
    Rgba8Unorm = "Four 8-bit unsigned-normalized channels, no color conversion.",
    Rgba8UnormSrgb = "Four 8-bit channels, sRGB-encoded.",
    Bgra8Unorm = "Four 8-bit channels in BGRA order, no color conversion.",
    Bgra8UnormSrgb = "Four 8-bit channels in BGRA order, sRGB-encoded.",
    Rgba16Float = "Four 16-bit float channels (HDR).",
    Rgba32Float = "Four 32-bit float channels.",
    R32Float = "One 32-bit float channel."
);

/// Row alignment of depth copied into a buffer. Portable contract
/// from D3D12 `D3D12_TEXTURE_DATA_PITCH_ALIGNMENT` (256), the
/// strictest backend requirement; other backends accept the padded
/// pitch.
pub const DEPTH_ROW_ALIGNMENT: u32 = 256;

/// Bytes per row of a `Depth32Float` target copied into a buffer.
#[must_use]
pub const fn depth_row_bytes(width: u32) -> u32 {
    (width * 4).next_multiple_of(DEPTH_ROW_ALIGNMENT)
}
