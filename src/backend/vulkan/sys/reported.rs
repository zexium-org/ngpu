//! Driver-written enumerations stay `i32` until `from_raw` validates them;
//! unknown enumerants become `Unknown`, never invalid enum values.

use vulkane::raw::bindings::{VkColorSpaceKHR, VkFormat, VkPresentModeKHR};

pub trait VkEnum: Copy {
    fn from_raw_value(value: i32) -> Option<Self>;
}

macro_rules! impl_vk_enum {
    ($($ty:ty),*) => {$(
        impl VkEnum for $ty {
            fn from_raw_value(value: i32) -> Option<Self> {
                <$ty>::from_raw(value)
            }
        }
    )*};
}

impl_vk_enum!(VkFormat, VkColorSpaceKHR, VkPresentModeKHR);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reported<E> {
    Known(E),
    Unknown(i32),
}

impl<E: VkEnum> Reported<E> {
    pub fn from_raw(value: i32) -> Self {
        E::from_raw_value(value).map_or(Self::Unknown(value), Self::Known)
    }

    pub const fn known(self) -> Option<E> {
        match self {
            Self::Known(known) => Some(known),
            Self::Unknown(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceFormat {
    pub format: Reported<VkFormat>,
    pub color_space: Reported<VkColorSpaceKHR>,
}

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
