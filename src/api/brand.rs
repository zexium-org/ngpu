//! Device-identity branding (generativity) and capability tokens.
//!
//! A fresh invariant brand lifetime `'d` is issued exactly once per
//! device by [`super::Device::with`]. Every resource created from
//! that device carries `'d`, so resources of two devices cannot be
//! mixed: the invariant `PhantomData<fn(&'d ()) -> &'d ()>` prevents
//! unifying two brands by shrinking to a common shorter lifetime.
//!
//! The erased form of every branded type uses `'static` as its
//! brand (e.g. `Buffer<'static>`); erased values are produced by
//! [`super::Device::new`] or explicit `erase()` calls and must pass
//! one runtime identity check (`try_brand`) before re-entering
//! branded code. Runtime identity checks remain on erased paths
//! only; branded paths need none because the brand proves identity.
//!
//! Mixing two brands does not compile:
//!
//! ```compile_fail
//! use ngpu::api::{Buffer, CommandEncoder};
//! fn mix<'a, 'b>(encoder: &mut CommandEncoder<'a>, buffer: &Buffer<'b>) {
//!     encoder.write_buffer(buffer, 0, &[0]);
//! }
//! ```
//!
//! Invariance: two distinct brands cannot be unified by shrinking
//! to a common lifetime.
//!
//! ```compile_fail
//! use ngpu::api::Buffer;
//! fn same<'x>(_a: Buffer<'x>, _b: Buffer<'x>) {}
//! fn unify<'a, 'b>(a: Buffer<'a>, b: Buffer<'b>) { same(a, b); }
//! ```
//!
//! The brand cannot escape its closure:
//!
//! ```compile_fail
//! use ngpu::api::{Device, Runtime};
//! fn escape(runtime: Runtime) -> Device<'static> {
//!     Device::with(runtime, |device, _queue| device).unwrap()
//! }
//! ```

use std::marker::PhantomData;

/// Invariant brand marker carried by branded types. Zero-sized.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Brand<'d>(PhantomData<fn(&'d ()) -> &'d ()>);

impl Brand<'_> {
    pub(crate) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl std::fmt::Debug for Brand<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Brand")
    }
}

/// Capability token whose `check` runs at creation on the erased
/// path. Tokens only composed into another token (e.g.
/// `RayQueryCap` into `AccelCap`) use the plain form: they have no
/// `check` of their own, so no dead code exists to suppress.
macro_rules! capability {
    ($(#[$meta:meta])* checked $name:ident) => {
        capability_base!($(#[$meta])* $name);
        impl $name<'_> {
            pub(crate) fn check(self, runtime: &crate::runtime::Runtime) -> super::Result<()> {
                if self.device == runtime.bindless_device_id() {
                    Ok(())
                } else {
                    Err(crate::error::NgpuError::Validation(
                        "capability token was issued by a different device".to_owned(),
                    ))
                }
            }
        }
    };
    ($(#[$meta:meta])* $name:ident) => {
        capability_base!($(#[$meta])* $name);
    };
}

macro_rules! capability_base {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct $name<'d> {
            _brand: Brand<'d>,
            /// Issuing device identity. The brand proves identity
            /// on branded paths; this is checked once at creation
            /// so an erased (`'static`) token cannot authorize a
            /// different erased device.
            device: u64,
        }

        impl<'d> $name<'d> {
            pub(crate) const fn new(device: u64) -> Self {
                Self {
                    _brand: Brand::new(),
                    device,
                }
            }

        }
    };
}

capability!(
    /// Proof the device supports inline ray queries
    /// (`RuntimeFeatures::RAY_QUERY`), from
    /// [`super::Device::require_ray_query`]. Branded: a token from
    /// one device cannot authorize creation on another.
    RayQueryCap
);
capability!(
    /// Proof the device supports ray-tracing pipelines
    /// (`RuntimeFeatures::RAY_TRACING_PIPELINES`), from
    /// [`super::Device::require_ray_tracing_pipelines`].
    checked RayTracingPipelinesCap
);
capability!(
    /// Proof the device supports mesh shaders
    /// (`RuntimeFeatures::MESH_SHADERS`), from
    /// [`super::Device::require_mesh_shaders`].
    checked MeshShadersCap
);
capability!(
    /// Proof the device supports external texture import
    /// (`RuntimeFeatures::EXTERNAL_TEXTURE`), from
    /// [`super::Device::require_external_texture`].
    checked ExternalTextureCap
);
capability!(
    /// Proof the device supports acceleration structures.
    ///
    /// Ray query, ray-tracing pipelines, or both
    /// (`RAY_QUERY | RAY_TRACING_PIPELINES`), from
    /// [`super::Device::require_accel`], or composed from either
    /// single-capability token via `From`.
    checked AccelCap
);

impl<'d> From<RayQueryCap<'d>> for AccelCap<'d> {
    fn from(cap: RayQueryCap<'d>) -> Self {
        Self::new(cap.device)
    }
}

impl<'d> From<RayTracingPipelinesCap<'d>> for AccelCap<'d> {
    fn from(cap: RayTracingPipelinesCap<'d>) -> Self {
        Self::new(cap.device)
    }
}
