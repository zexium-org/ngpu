//! Driver-reported enumerations. Values written by the driver are kept as `i32` and
//! validated through `from_raw`; an enumerant unknown to the registry becomes
//! `Unknown` instead of an invalid Rust enum value.

use vulkane::raw::bindings::{VkColorSpaceKHR, VkFormat, VkPresentModeKHR};

/// Registry enum with a checked conversion from `i32`.
pub trait VkEnum: Copy {
    fn from_raw_value(value: i32) -> Option<Self>;
    fn raw_value(self) -> i32;
}

macro_rules! impl_vk_enum {
    ($($ty:ty),*) => {$(
        impl VkEnum for $ty {
            fn from_raw_value(value: i32) -> Option<Self> {
                <$ty>::from_raw(value)
            }

            fn raw_value(self) -> i32 {
                self as i32
            }
        }
    )*};
}

impl_vk_enum!(VkFormat, VkColorSpaceKHR, VkPresentModeKHR);

/// Enumerant reported by the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reported<E> {
    Known(E),
    Unknown(i32),
}

impl<E: VkEnum> Reported<E> {
    pub fn from_raw(value: i32) -> Self {
        E::from_raw_value(value).map_or(Self::Unknown(value), Self::Known)
    }

    pub fn raw(self) -> i32 {
        match self {
            Self::Known(known) => known.raw_value(),
            Self::Unknown(value) => value,
        }
    }

    pub const fn known(self) -> Option<E> {
        match self {
            Self::Known(known) => Some(known),
            Self::Unknown(_) => None,
        }
    }
}

/// `VkSurfaceFormatKHR` with validated enumerations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceFormat {
    pub format: Reported<VkFormat>,
    pub color_space: Reported<VkColorSpaceKHR>,
}

/// Surface format whose enumerations are both known to the registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KnownSurfaceFormat {
    pub format: VkFormat,
    pub color_space: VkColorSpaceKHR,
}

impl SurfaceFormat {
    pub const fn known(self) -> Option<KnownSurfaceFormat> {
        match (self.format, self.color_space) {
            (Reported::Known(format), Reported::Known(color_space)) => Some(KnownSurfaceFormat {
                format,
                color_space,
            }),
            _ => None,
        }
    }
}

/// Layout of `VkSurfaceFormatKHR` with integer fields.
#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct RawSurfaceFormat {
    pub(super) format: i32,
    pub(super) color_space: i32,
}

impl From<RawSurfaceFormat> for SurfaceFormat {
    fn from(raw: RawSurfaceFormat) -> Self {
        Self {
            format: Reported::from_raw(raw.format),
            color_space: Reported::from_raw(raw.color_space),
        }
    }
}

const _: () = {
    assert!(
        size_of::<RawSurfaceFormat>() == size_of::<vulkane::raw::bindings::VkSurfaceFormatKHR>()
    );
    assert!(
        align_of::<RawSurfaceFormat>() == align_of::<vulkane::raw::bindings::VkSurfaceFormatKHR>()
    );
    assert!(size_of::<VkPresentModeKHR>() == size_of::<i32>());
};
