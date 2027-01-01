use super::{DepthFormat, TextureFormat};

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
    /// 8-bit sRGB; hardware encodes on write. Vulkan never selects an sRGB
    /// swapchain (its scratch image shares the format), so there this
    /// falls back to [`Self::NonSrgb`] and `Surface::format` reports the
    /// UNORM format.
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
    /// Extent to create the swapchain at when the platform does not
    /// fix one (Vulkan `currentExtent == u32::MAX`). `None` invents
    /// no size: the surface starts at `(0, 0)`, occluded, and the
    /// first non-zero `resize` creates the swapchain. Ignored where
    /// the window size is authoritative (DX12/Metal).
    pub initial_extent: Option<(std::num::NonZeroU32, std::num::NonZeroU32)>,
}
