use super::{DepthFormat, TextureFormat};

#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
/// Swapchain presentation timing: vsync, mailbox, or immediate.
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
/// How the compositor blends the surface with what is behind it.
pub enum SurfaceAlphaMode {
    /// Opaque if supported, else first supported.
    #[default]
    Auto,
    /// Surface is opaque; alpha is ignored.
    Opaque,
    /// Premultiplied by alpha.
    PreMultiplied,
}

#[cfg(feature = "graphics")]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
/// Formats and modes a surface supports, as queried from the platform.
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
/// Surface creation descriptor: present mode, format/alpha preference, depth, and frame-ring depth.
pub struct SurfaceDesc<'a> {
    /// Optional debug label for the swapchain: Vulkan names the
    /// surface and swapchain objects (reapplied on recreation),
    /// DX12 sets the swapchain debug name, Metal names the
    /// `CAMetalLayer`. Diagnostic only; never affects presentation.
    pub label: Option<&'a str>,
    /// Presentation timing requested at creation.
    pub present_mode: PresentMode,
    /// Optional depth buffer.
    pub depth_format: Option<DepthFormat>,
    /// Swapchain format preference; falls back when unavailable.
    pub format_preference: SurfaceFormatPreference,
    /// Unsupported explicit mode fails creation.
    pub alpha_mode: SurfaceAlphaMode,
    /// Extent to create the swapchain at when the platform does not
    /// fix one (Vulkan `currentExtent == u32::MAX`). `None` invents
    /// no size: the surface starts at `(0, 0)`, occluded, and the
    /// first non-zero `resize` creates the swapchain. Ignored where
    /// the window size is authoritative (DX12/Metal).
    pub initial_extent: Option<(std::num::NonZeroU32, std::num::NonZeroU32)>,
    /// Frame-ring depth: how many frames may be in flight before the
    /// oldest slot is reused (and waited on). `None` derives it from
    /// `present_mode` (see [`Self::resolved_frames_in_flight`]).
    /// Resolved once at creation; `set_present_mode` does not resize
    /// the ring. Backends reject values past a platform limit (DXGI
    /// flip-model buffers/frame latency, `CAMetalLayer` drawables)
    /// instead of clamping.
    pub frames_in_flight: Option<std::num::NonZeroU32>,
}

#[cfg(feature = "graphics")]
impl SurfaceDesc<'_> {
    /// Effective frame-ring depth: the explicit `frames_in_flight`
    /// when set, else derived from `present_mode`.
    #[must_use]
    pub const fn resolved_frames_in_flight(&self) -> std::num::NonZeroU32 {
        const TWO: std::num::NonZeroU32 = match std::num::NonZeroU32::new(2) {
            Some(frames) => frames,
            None => std::num::NonZeroU32::MIN,
        };
        const THREE: std::num::NonZeroU32 = match std::num::NonZeroU32::new(3) {
            Some(frames) => frames,
            None => std::num::NonZeroU32::MIN,
        };
        if let Some(frames) = self.frames_in_flight {
            return frames;
        }
        // Immediate presents without queueing, so a second slot only
        // adds latency: reuse (and wait on) the single slot.
        // Fifo queues one frame for the next refresh while the next
        // renders: two slots keep both busy without a third queued.
        // Mailbox holds a displayed frame, the latest queued frame,
        // and the frame being rendered: three slots. Auto resolves
        // to Mailbox where available, so it takes the same depth
        // (on the Fifo fallback the third slot is spare headroom).
        match self.present_mode {
            PresentMode::Immediate => std::num::NonZeroU32::MIN,
            PresentMode::Fifo => TWO,
            PresentMode::Mailbox | PresentMode::Auto => THREE,
        }
    }
}
