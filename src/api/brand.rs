//! Device-identity branding (generativity) and capability tokens.
//!
//! A fresh invariant brand lifetime `'d` is issued exactly once per
//! device by [`super::device::Device::with`]. Every resource created from
//! that device carries `'d`, so resources of two devices cannot be
//! mixed: the invariant `PhantomData<fn(&'d ()) -> &'d ()>` prevents
//! unifying two brands by shrinking to a common shorter lifetime.
//!
//! There is no erased form: [`super::device::Device::with`] is the only
//! entry point, branded values cannot escape its closure, and no
//! runtime device-identity check exists anywhere in the API.
//!
//! Mixing two brands does not compile:
//!
//! ```compile_fail
//! use ngpu::api::resource::Buffer;
//! use ngpu::api::encoder::CommandEncoder;
//! fn mix<'a, 'b>(encoder: &mut CommandEncoder<'a>, buffer: &Buffer<'b>) {
//!     encoder.write_buffer(buffer, 0, &[0]);
//! }
//! ```
//!
//! Invariance: two distinct brands cannot be unified by shrinking
//! to a common lifetime.
//!
//! ```compile_fail
//! use ngpu::api::resource::Buffer;
//! fn same<'x>(_a: Buffer<'x>, _b: Buffer<'x>) {}
//! fn unify<'a, 'b>(a: Buffer<'a>, b: Buffer<'b>) { same(a, b); }
//! ```
//!
//! The brand cannot escape its closure:
//!
//! ```compile_fail
//! use ngpu::api::device::{Device, Runtime};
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

/// Capability token: proof, minted once by a `Device::capability_*`
/// query, that the branded device supports a feature. Generation
/// APIs require the token, so feature support is never re-checked
/// at creation; the brand makes a token from another device
/// unusable here at compile time.
macro_rules! capability {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct $name<'d> {
            _brand: Brand<'d>,
        }

        impl<'d> $name<'d> {
            pub(crate) const fn new() -> Self {
                Self { _brand: Brand::new() }
            }
        }
    };
}

capability!(
    /// Proof the device supports inline ray queries
    /// (`RuntimeFeatures::RAY_QUERY`), from
    /// [`super::device::Device::capability_ray_query`]. Branded: a token from
    /// one device cannot authorize creation on another.
    RayQueryCap
);
capability!(
    /// Proof the device supports amplification (task) shaders
    /// (`RuntimeFeatures::AMPLIFICATION_SHADERS`), from
    /// [`super::device::Device::capability_amplification`].
    AmplificationCap
);
capability!(
    /// Proof the device supports ray-tracing pipelines
    /// (`RuntimeFeatures::RAY_TRACING_PIPELINES`), from
    /// [`super::device::Device::capability_ray_tracing_pipelines`].
    RayTracingPipelinesCap
);
capability!(
    /// Proof the device supports mesh shaders
    /// (`RuntimeFeatures::MESH_SHADERS`), from
    /// [`super::device::Device::capability_mesh_shaders`].
    MeshShadersCap
);
capability!(
    /// Proof the device supports external texture import
    /// (`RuntimeFeatures::EXTERNAL_TEXTURE`), from
    /// [`super::device::Device::capability_external_texture`].
    ExternalTextureCap
);
capability!(
    /// Proof the device supports acceleration structures.
    ///
    /// Ray query, ray-tracing pipelines, or both
    /// (`RAY_QUERY | RAY_TRACING_PIPELINES`), from
    /// [`super::device::Device::capability_accel`], or composed from either
    /// single-capability token via `From`.
    AccelCap
);

impl<'d> From<RayQueryCap<'d>> for AccelCap<'d> {
    fn from(_cap: RayQueryCap<'d>) -> Self {
        Self::new()
    }
}

impl<'d> From<RayTracingPipelinesCap<'d>> for AccelCap<'d> {
    fn from(_cap: RayTracingPipelinesCap<'d>) -> Self {
        Self::new()
    }
}

mod ray_query_sealed {
    pub trait Sealed {}
}

/// Optional ray-query proof for compute-pipeline creation.
///
/// Either `()` (no ray query; a shader declaring an
/// acceleration-structure slot is rejected) or a [`RayQueryCap`]
/// (ray query allowed). The choice is a type, so creation has one
/// entry point and the capability cannot be forgotten or forged.
pub trait RayQueryProof<'d>: ray_query_sealed::Sealed {
    /// Whether acceleration-structure slots are allowed.
    const ALLOWED: bool;
}

impl ray_query_sealed::Sealed for () {}
impl RayQueryProof<'_> for () {
    const ALLOWED: bool = false;
}

impl ray_query_sealed::Sealed for RayQueryCap<'_> {}
impl<'d> RayQueryProof<'d> for RayQueryCap<'d> {
    const ALLOWED: bool = true;
}
