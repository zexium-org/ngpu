use bitflags::bitflags;

use super::RenderFormat;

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

/// Color/alpha blend equations.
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

/// Color-target blending; `Replace` writes output unmodified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Blend {
    #[default]
    Replace,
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
    Enabled,
    Disabled,
}

impl DepthWrite {
    #[must_use]
    pub const fn enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

#[derive(Debug, Clone)]
pub struct DepthStencilState {
    /// Must match the target depth format.
    pub format: DepthFormat,
    pub depth_write: DepthWrite,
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
    pub format: RenderFormat,
    pub blend: Blend,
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

/// Sampler max anisotropy ratio; `1.0` disables anisotropic filtering.
///
/// The variants are private so a non-finite or non-positive ratio
/// cannot be constructed; [`Anisotropy::new`] is the only entry.
///
/// ```compile_fail
/// let anisotropy = ngpu::api::Anisotropy::Max(f32::NAN);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Anisotropy(AnisotropyKind);

#[derive(Debug, Clone, Copy, PartialEq)]
enum AnisotropyKind {
    Disabled,
    Max(f32),
}

impl Anisotropy {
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
/// let lod = ngpu::api::LodRange { min: 4.0, max: 2.0 };
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodRange {
    min: f32,
    max: f32,
}

impl LodRange {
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
    pub const fn min(self) -> f32 {
        self.min
    }

    #[must_use]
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
pub struct SamplerDesc {
    pub address_mode_u: AddressMode,
    pub address_mode_v: AddressMode,
    pub address_mode_w: AddressMode,
    pub mag_filter: FilterMode,
    pub min_filter: FilterMode,
    pub mipmap_filter: FilterMode,
    pub anisotropy: Anisotropy,
    /// Depth compare; `None` disables.
    pub compare: Option<CompareFunction>,
    pub lod: LodRange,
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
            anisotropy: Anisotropy::DISABLED,
            compare: None,
            lod: LodRange::DEFAULT,
        }
    }
}
