use bitflags::bitflags;

use super::RenderFormat;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// Depth/stencil attachment format; the `Plus` variants let the backend pick the native depth precision (24-bit or better).
pub enum DepthFormat {
    /// 16-bit unsigned-normalized depth, no stencil.
    Depth16Unorm,
    /// At least 24-bit depth, no stencil; exact layout is backend-chosen.
    Depth24Plus,
    /// At least 24-bit depth plus 8-bit stencil.
    Depth24PlusStencil8,
    /// 32-bit float depth, no stencil.
    Depth32Float,
    /// 32-bit float depth plus 8-bit stencil.
    Depth32FloatStencil8,
}

impl DepthFormat {
    #[must_use]
    /// Whether the format carries an 8-bit stencil component.
    pub const fn has_stencil(&self) -> bool {
        matches!(self, Self::Depth24PlusStencil8 | Self::Depth32FloatStencil8)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
/// Comparison `incoming OP stored` for depth, stencil, and sampler shadow tests; the fragment passes when it holds.
pub enum CompareFunction {
    /// Never passes.
    Never,
    #[default]
    /// Passes when incoming is less than stored (default depth test).
    Less,
    /// Passes when incoming equals stored.
    Equal,
    /// Passes when incoming is less than or equal to stored.
    LessEqual,
    /// Passes when incoming is greater than stored.
    Greater,
    /// Passes when incoming differs from stored.
    NotEqual,
    /// Passes when incoming is greater than or equal to stored.
    GreaterEqual,
    /// Always passes.
    Always,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// Blend equation factor multiplying the source or destination term.
pub enum BlendFactor {
    /// Factor `0`.
    Zero,
    /// Factor `1`.
    One,
    /// Source color (source alpha on DX12 alpha channel).
    SrcColor,
    /// `1 - source color` (DX12 alpha: `1 - source alpha`).
    OneMinusSrcColor,
    /// Source alpha, broadcast to all channels.
    SrcAlpha,
    /// `1 - source alpha`, broadcast to all channels.
    OneMinusSrcAlpha,
    /// Destination color (destination alpha on DX12 alpha channel).
    DstColor,
    /// `1 - destination color` (DX12 alpha: `1 - destination alpha`).
    OneMinusDstColor,
    /// Destination alpha, broadcast to all channels.
    DstAlpha,
    /// `1 - destination alpha`, broadcast to all channels.
    OneMinusDstAlpha,
    /// `min(source alpha, 1 - destination alpha)`.
    SrcAlphaSaturated,
}

/// Blend operator; `Min`/`Max` ignore factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendOp {
    /// `src * src_factor + dst * dst_factor`.
    Add,
    /// `src * src_factor - dst * dst_factor`.
    Subtract,
    /// `dst * dst_factor - src * src_factor`.
    ReverseSubtract,
    /// Per-channel minimum of source and destination; factors ignored.
    Min,
    /// Per-channel maximum of source and destination; factors ignored.
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// One blend equation: factors and operator for a single channel group.
pub struct BlendComponent {
    /// Factor applied to the fragment output.
    pub src_factor: BlendFactor,
    /// Factor applied to the existing attachment value.
    pub dst_factor: BlendFactor,
    /// Operator combining the two factored terms.
    pub op: BlendOp,
}

/// Color/alpha blend equations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlendState {
    /// Equation for the RGB channels.
    pub color: BlendComponent,
    /// Equation for the alpha channel.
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

/// Color-target blending; `Replace` writes output unmodified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Blend {
    #[default]
    /// Fragment output overwrites the attachment; no blending.
    Replace,
    /// Blend with these color/alpha equations.
    State(BlendState),
}

impl Blend {
    /// The blend equations, or `None` for [`Blend::Replace`].
    #[must_use]
    pub const fn state(self) -> Option<BlendState> {
        match self {
            Self::Replace => None,
            Self::State(state) => Some(state),
        }
    }
}

/// Whether draws write depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DepthWrite {
    #[default]
    /// Draws update the depth attachment where they pass.
    Enabled,
    /// Depth attachment is read-only for draws.
    Disabled,
}

impl DepthWrite {
    #[must_use]
    /// Whether draws write depth.
    pub const fn enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

#[derive(Debug, Clone)]
/// Depth/stencil attachment state of a render pipeline.
pub struct DepthStencilState {
    /// Must match the target depth format.
    pub format: DepthFormat,
    /// Whether passing fragments update depth.
    pub depth_write: DepthWrite,
    /// Depth test applied before the write.
    pub depth_compare: CompareFunction,
}

impl Default for DepthStencilState {
    fn default() -> Self {
        Self {
            format: DepthFormat::Depth24Plus,
            depth_write: DepthWrite::Enabled,
            depth_compare: CompareFunction::Less,
        }
    }
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    /// Per-channel write mask for a color target; cleared channels keep their previous value.
    pub struct ColorWrites: u8 {
        /// Write the red channel.
        const RED = 1 << 0;
        /// Write the green channel.
        const GREEN = 1 << 1;
        /// Write the blue channel.
        const BLUE = 1 << 2;
        /// Write the alpha channel.
        const ALPHA = 1 << 3;
        /// Write all four channels.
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
    pub format: RenderFormat,
    /// Blending applied to this target, or `Replace` to overwrite.
    pub blend: Blend,
    /// Channels this target writes; others are preserved.
    pub write_mask: ColorWrites,
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    /// Texture usage beyond sampling/storage access kind: copy roles and render-target use.
    pub struct TextureFlags: u32 {
        /// Texture may be a copy source.
        const COPY_SRC = 1 << 0;
        /// Texture may be a copy destination (uploads, blits into it).
        const COPY_DST = 1 << 1;
        /// Texture may be bound as a color/depth attachment.
        const RENDER_TARGET = 1 << 2;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
/// Sampling behavior for texture coordinates outside `[0, 1]`.
pub enum AddressMode {
    #[default]
    /// Clamp to the edge texel.
    ClampToEdge,
    /// Tile: the fractional part of the coordinate is used.
    Repeat,
    /// Tile with mirroring on every other repetition.
    MirrorRepeat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
/// Texel filtering for magnification, minification, or mip selection.
pub enum FilterMode {
    #[default]
    /// Nearest texel / mip level, no interpolation.
    Nearest,
    /// Linear interpolation between texels / mip levels.
    Linear,
}

/// Sampler max anisotropy ratio; `1.0` disables anisotropic filtering.
///
/// The variants are private so a non-finite or non-positive ratio
/// cannot be constructed; [`Anisotropy::new`] is the only entry.
///
/// ```compile_fail
/// let anisotropy = ngpu::api::resource::Anisotropy::Max(f32::NAN);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Anisotropy(AnisotropyKind);

#[derive(Debug, Clone, Copy, PartialEq)]
enum AnisotropyKind {
    Disabled,
    Max(f32),
}

impl Anisotropy {
    /// Anisotropic filtering off (ratio `1.0`).
    pub const DISABLED: Self = Self(AnisotropyKind::Disabled);

    /// Finite `max > 1.0` enables anisotropy at that ratio; finite
    /// `0.0 < max <= 1.0` disables it. Non-finite or non-positive
    /// values are `None`.
    #[must_use]
    pub fn new(max: f32) -> Option<Self> {
        if !max.is_finite() || max <= 0.0 {
            None
        } else if max <= 1.0 {
            Some(Self::DISABLED)
        } else {
            Some(Self(AnisotropyKind::Max(max)))
        }
    }

    /// The max ratio; `1.0` when disabled.
    #[must_use]
    pub const fn get(self) -> f32 {
        match self.0 {
            AnisotropyKind::Disabled => 1.0,
            AnisotropyKind::Max(max) => max,
        }
    }
}

impl Default for Anisotropy {
    fn default() -> Self {
        Self::DISABLED
    }
}

/// Sampler LOD clamp range, `0.0 <= min <= max`, both finite.
///
/// Fields are private so an inverted or non-finite range cannot be
/// constructed; [`LodRange::new`] is the only entry.
///
/// ```compile_fail
/// let lod = ngpu::api::resource::LodRange { min: 4.0, max: 2.0 };
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodRange {
    min: f32,
    max: f32,
}

impl LodRange {
    /// Default clamp: LOD `0.0..=32.0`, effectively unclamped above.
    pub const DEFAULT: Self = Self {
        min: 0.0,
        max: 32.0,
    };

    /// `None` unless both bounds are finite and `0.0 <= min <= max`.
    #[must_use]
    pub fn new(min: f32, max: f32) -> Option<Self> {
        (min.is_finite() && max.is_finite() && 0.0 <= min && min <= max)
            .then_some(Self { min, max })
    }

    #[must_use]
    /// Lower LOD clamp; sampling never uses a sharper level.
    pub const fn min(self) -> f32 {
        self.min
    }

    #[must_use]
    /// Upper LOD clamp; sampling never uses a coarser level.
    pub const fn max(self) -> f32 {
        self.max
    }
}

impl Default for LodRange {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Debug, Clone)]
/// Sampler creation descriptor; every field except `label` is sampler identity for interning.
pub struct SamplerDesc<'a> {
    /// Optional debug label, applied to the backend sampler object
    /// where one exists (Vulkan debug-utils name, Metal `label`;
    /// DX12 samplers are bare descriptors and cannot be named).
    /// Excluded from the sampler interning key: samplers differing
    /// only by label intern to one resource, and on an interned hit
    /// the first creator's label remains on the shared sampler.
    pub label: Option<&'a str>,
    /// Address mode for the U (x) coordinate.
    pub address_mode_u: AddressMode,
    /// Address mode for the V (y) coordinate.
    pub address_mode_v: AddressMode,
    /// Address mode for the W (z) coordinate of 3D textures.
    pub address_mode_w: AddressMode,
    /// Filter when a texel covers more than one pixel.
    pub mag_filter: FilterMode,
    /// Filter when a texel covers less than one pixel.
    pub min_filter: FilterMode,
    /// Filter between mip levels.
    pub mipmap_filter: FilterMode,
    /// Max anisotropy ratio; `DISABLED` is plain trilinear/bilinear.
    pub anisotropy: Anisotropy,
    /// Depth compare; `None` disables.
    pub compare: Option<CompareFunction>,
    /// LOD clamp range applied after bias.
    pub lod: LodRange,
}

impl Default for SamplerDesc<'_> {
    fn default() -> Self {
        Self {
            label: None,
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Nearest,
            mipmap_filter: FilterMode::Nearest,
            anisotropy: Anisotropy::DISABLED,
            compare: None,
            lod: LodRange::DEFAULT,
        }
    }
}

impl SamplerDesc<'_> {
    /// Copy with the label dropped, for backend state that outlives
    /// the descriptor borrow. The label is creation-time naming
    /// only and is not part of sampler identity.
    #[must_use]
    pub(crate) const fn without_label(&self) -> SamplerDesc<'static> {
        SamplerDesc {
            label: None,
            address_mode_u: self.address_mode_u,
            address_mode_v: self.address_mode_v,
            address_mode_w: self.address_mode_w,
            mag_filter: self.mag_filter,
            min_filter: self.min_filter,
            mipmap_filter: self.mipmap_filter,
            anisotropy: self.anisotropy,
            compare: self.compare,
            lod: self.lod,
        }
    }
}
