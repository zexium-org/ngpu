//! Opaque backend resource handles.
//!
//! Each handle kind is a distinct newtype over [`NonZeroU64`], so handles of
//! different kinds cannot be interchanged and the zero value is
//! unrepresentable. Allocation starts at 1 and increments via
//! `alloc(&mut next)`.
//! `SwapchainImageHandle` wraps the swapchain image index plus one, so
//! index 0 is representable.

use std::fmt;
use std::num::NonZeroU64;

/// Allocating handle form. The `index` form (swapchain image
/// index plus one) has no `alloc`: indices come from the backend,
/// so no dead allocator exists to suppress.
macro_rules! handle {
    ($(#[$meta:meta])* index $name:ident) => {
        handle_base!($(#[$meta])* $name);
    };
    ($(#[$meta:meta])* $name:ident) => {
        handle_base!($(#[$meta])* $name);
        impl $name {
            /// Hands out `*next` and advances it to the following value.
            ///
            /// # Panics
            ///
            /// Panics if `*next` is `u64::MAX`, i.e. the handle space is
            /// exhausted.
            pub const fn alloc(next: &mut Self) -> Self {
                let handle = *next;
                *next = Self::from_raw(
                    handle
                        .raw()
                        .checked_add(1)
                        .expect("handle space exhausted"),
                );
                handle
            }
        }
    };
}

macro_rules! handle_base {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(NonZeroU64);

        impl $name {
            /// Wraps a raw handle value.
            ///
            /// # Panics
            ///
            /// Panics if `raw` is zero.
            pub const fn from_raw(raw: u64) -> Self {
                match NonZeroU64::new(raw) {
                    Some(value) => Self(value),
                    None => panic!("handle raw value must be non-zero"),
                }
            }

            /// Returns the raw handle value, which is never zero.
            pub const fn raw(self) -> u64 {
                self.0.get()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.raw())
            }
        }
    };
}

handle!(TextureHandle);
handle!(SamplerHandle);
handle!(
    /// Opaque BLAS/TLAS handle.
    AccelerationStructureHandle
);
handle!(DeviceHandle);
handle!(ContextHandle);
handle!(BufferHandle);
handle!(ShaderHandle);
handle!(PipelineHandle);
handle!(ComputePipelineHandle);
handle!(RayTracingPipelineHandle);
handle!(RenderTargetHandle);
#[cfg(feature = "graphics")]
handle!(SurfaceHandle);
#[cfg(feature = "graphics")]
handle!(index SwapchainImageHandle);
