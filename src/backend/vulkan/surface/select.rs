//! Swapchain configuration selection against reported surface capabilities.
//!
//! The scratch image shares the swapchain format and is written as a
//! storage image, then copied into the acquired image. sRGB swapchain
//! formats are therefore never selected: sRGB storage writes are not
//! generally supported, and the copy would double-encode. A
//! [`SurfaceFormatPreference::Srgb`] request falls back to the UNORM
//! selection, so `Surface::format` reports e.g. `Bgra8Unorm`, not
//! `Bgra8UnormSrgb`, on Vulkan (matching DX12).

use crate::backend::vulkan::sys;
use crate::types::{PresentMode, SurfaceAlphaMode, SurfaceFormatPreference, TextureFormat};
use anyhow::{Context, Result};

/// Selectable as a swapchain format: representable as a [`TextureFormat`]
/// (so the scratch copy is format-compatible) and not sRGB (see module
/// docs). `surface_capabilities` reports exactly this set.
pub(super) const fn selectable_texture_format(
    candidate: sys::KnownSurfaceFormat,
) -> Option<TextureFormat> {
    if matches!(
        candidate.format,
        sys::VkFormat::FORMAT_B8G8R8A8_SRGB | sys::VkFormat::FORMAT_R8G8B8A8_SRGB
    ) {
        return None;
    }
    super::super::utils::vk_to_format(candidate.format)
}

pub(super) fn matches_preference(
    candidate: sys::KnownSurfaceFormat,
    preference: SurfaceFormatPreference,
) -> bool {
    let srgb_encoded =
        candidate.color_space == sys::VkColorSpaceKHR::COLOR_SPACE_SRGB_NONLINEAR_KHR;
    match preference {
        // Srgb falls back to the UNORM selection; see module docs.
        SurfaceFormatPreference::Auto
        | SurfaceFormatPreference::NonSrgb
        | SurfaceFormatPreference::Srgb => {
            srgb_encoded
                && matches!(
                    candidate.format,
                    sys::VkFormat::FORMAT_B8G8R8A8_UNORM | sys::VkFormat::FORMAT_R8G8B8A8_UNORM
                )
        }
        SurfaceFormatPreference::Hdr => {
            candidate.format == sys::VkFormat::FORMAT_R16G16B16A16_SFLOAT
                && candidate.color_space
                    == sys::VkColorSpaceKHR::COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT
        }
    }
}

/// First selectable preference match, then first selectable `Auto` match,
/// then first selectable format. No selectable format is an error rather
/// than a guessed format the scratch copy cannot use.
pub(super) fn select_surface_format(
    formats: &[sys::SurfaceFormat],
    preference: SurfaceFormatPreference,
) -> Result<sys::KnownSurfaceFormat> {
    let selectable = || {
        formats
            .iter()
            .filter_map(|f| f.known())
            .filter(|f| selectable_texture_format(*f).is_some())
    };
    selectable()
        .find(|f| matches_preference(*f, preference))
        .or_else(|| selectable().find(|f| matches_preference(*f, SurfaceFormatPreference::Auto)))
        .or_else(|| selectable().next())
        .context("surface reports no format usable as a swapchain/scratch format")
}

/// An explicit mode the surface lacks is an error.
pub(super) fn select_composite_alpha(
    supported: sys::CompositeAlpha,
    requested: SurfaceAlphaMode,
) -> Result<sys::CompositeAlpha> {
    let require = |flag: sys::CompositeAlpha| {
        supported
            .contains(flag)
            .then_some(flag)
            .with_context(|| format!("surface does not support {requested:?} composite alpha"))
    };
    match requested {
        SurfaceAlphaMode::Opaque => require(sys::CompositeAlpha::OPAQUE),
        SurfaceAlphaMode::PreMultiplied => require(sys::CompositeAlpha::PRE_MULTIPLIED),
        SurfaceAlphaMode::Auto => [
            sys::CompositeAlpha::OPAQUE,
            sys::CompositeAlpha::PRE_MULTIPLIED,
            sys::CompositeAlpha::POST_MULTIPLIED,
            sys::CompositeAlpha::INHERIT,
        ]
        .into_iter()
        .find(|flag| supported.contains(*flag))
        .context("surface reports no composite alpha mode"),
    }
}

/// `Mailbox` and `Auto` fall back to FIFO where mailbox is unsupported, per
/// the public [`PresentMode`] contract; `Immediate` (and FIFO itself, which
/// Vulkan guarantees) is an error when unreported.
pub(super) fn pick_vk_present_mode(
    requested: PresentMode,
    present_modes: &[sys::Reported<sys::VkPresentModeKHR>],
) -> Result<sys::VkPresentModeKHR> {
    let reported =
        |mode: sys::VkPresentModeKHR| present_modes.contains(&sys::Reported::Known(mode));
    let vk_target = match requested {
        PresentMode::Fifo => sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR,
        PresentMode::Immediate => sys::VkPresentModeKHR::PRESENT_MODE_IMMEDIATE_KHR,
        PresentMode::Mailbox | PresentMode::Auto => {
            if reported(sys::VkPresentModeKHR::PRESENT_MODE_MAILBOX_KHR) {
                sys::VkPresentModeKHR::PRESENT_MODE_MAILBOX_KHR
            } else {
                sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR
            }
        }
    };
    if !reported(vk_target) {
        anyhow::bail!("Requested present mode {requested:?} is not supported by this surface");
    }
    Ok(vk_target)
}

/// Usage requested for swapchain images. Color-attachment (graphics path)
/// and transfer-dst (scratch copy) are required and error when unsupported;
/// storage is included only when supported, and swapchain images are
/// registered as storage textures only then.
pub(super) fn swapchain_usage(
    capabilities: &sys::VkSurfaceCapabilitiesKHR,
) -> Result<sys::ImageUsage> {
    let supported = sys::ImageUsage::from_raw(capabilities.supportedUsageFlags);
    let required = sys::ImageUsage::COLOR_ATTACHMENT | sys::ImageUsage::TRANSFER_DST;
    anyhow::ensure!(
        supported.contains(required),
        "surface swapchain usage {supported:?} lacks required {required:?}"
    );
    let mut usage = required;
    if supported.contains(sys::ImageUsage::STORAGE) {
        usage |= sys::ImageUsage::STORAGE;
    }
    Ok(usage)
}

#[cfg(test)]
mod tests {
    use super::{pick_vk_present_mode, select_surface_format, selectable_texture_format};
    use crate::backend::vulkan::sys;
    use crate::types::{PresentMode, SurfaceFormatPreference, TextureFormat};

    fn modes(modes: &[sys::VkPresentModeKHR]) -> Vec<sys::Reported<sys::VkPresentModeKHR>> {
        modes.iter().copied().map(sys::Reported::Known).collect()
    }

    #[test]
    fn mailbox_and_auto_fall_back_to_fifo() {
        let fifo_only = modes(&[sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR]);
        for requested in [PresentMode::Mailbox, PresentMode::Auto, PresentMode::Fifo] {
            assert_eq!(
                pick_vk_present_mode(requested, &fifo_only).ok(),
                Some(sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR)
            );
        }
        let with_mailbox = modes(&[
            sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR,
            sys::VkPresentModeKHR::PRESENT_MODE_MAILBOX_KHR,
        ]);
        for requested in [PresentMode::Mailbox, PresentMode::Auto] {
            assert_eq!(
                pick_vk_present_mode(requested, &with_mailbox).ok(),
                Some(sys::VkPresentModeKHR::PRESENT_MODE_MAILBOX_KHR)
            );
        }
    }

    #[test]
    fn immediate_unsupported_is_an_error() {
        let fifo_only = modes(&[sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR]);
        assert!(pick_vk_present_mode(PresentMode::Immediate, &fifo_only).is_err());
        let with_immediate = modes(&[
            sys::VkPresentModeKHR::PRESENT_MODE_FIFO_KHR,
            sys::VkPresentModeKHR::PRESENT_MODE_IMMEDIATE_KHR,
        ]);
        assert_eq!(
            pick_vk_present_mode(PresentMode::Immediate, &with_immediate).ok(),
            Some(sys::VkPresentModeKHR::PRESENT_MODE_IMMEDIATE_KHR)
        );
    }

    fn surface_format(
        format: sys::VkFormat,
        color_space: sys::VkColorSpaceKHR,
    ) -> sys::SurfaceFormat {
        sys::SurfaceFormat {
            format: sys::Reported::Known(format),
            color_space: sys::Reported::Known(color_space),
        }
    }

    #[test]
    fn srgb_formats_are_never_selected() {
        let srgb_nonlinear = sys::VkColorSpaceKHR::COLOR_SPACE_SRGB_NONLINEAR_KHR;
        let formats = [
            surface_format(sys::VkFormat::FORMAT_B8G8R8A8_SRGB, srgb_nonlinear),
            surface_format(sys::VkFormat::FORMAT_B8G8R8A8_UNORM, srgb_nonlinear),
        ];
        for preference in [
            SurfaceFormatPreference::Auto,
            SurfaceFormatPreference::NonSrgb,
            SurfaceFormatPreference::Srgb,
        ] {
            let selected = select_surface_format(&formats, preference)
                .unwrap_or_else(|error| panic!("selection failed: {error}"));
            assert_eq!(selected.format, sys::VkFormat::FORMAT_B8G8R8A8_UNORM);
            assert_eq!(
                selectable_texture_format(selected),
                Some(TextureFormat::Bgra8Unorm)
            );
        }
        // Only sRGB reported: creation must fail, not guess.
        assert!(select_surface_format(&formats[..1], SurfaceFormatPreference::Auto).is_err());
    }

    #[test]
    fn auto_requires_srgb_nonlinear_color_space() {
        let formats = [
            surface_format(
                sys::VkFormat::FORMAT_R8G8B8A8_UNORM,
                sys::VkColorSpaceKHR::COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT,
            ),
            surface_format(
                sys::VkFormat::FORMAT_B8G8R8A8_UNORM,
                sys::VkColorSpaceKHR::COLOR_SPACE_SRGB_NONLINEAR_KHR,
            ),
        ];
        let selected = select_surface_format(&formats, SurfaceFormatPreference::Auto)
            .unwrap_or_else(|error| panic!("selection failed: {error}"));
        assert_eq!(selected.format, sys::VkFormat::FORMAT_B8G8R8A8_UNORM);
    }
}
