//! Pipeline binding signatures (stage 8).
//!
//! A signature is a tuple of typed [`BindlessId`]s, e.g.
//! `(BindlessId<'static, ScatteredCategory, ReadWriteAccess>,
//! BindlessId<'static, BroadcastCategory, ReadAccess>)`. Creation checks the
//! signature once against the shader's declared slots and bakes the
//! proof into [`ComputePipeline<'static, Sig>`](super::ComputePipeline);
//! typed `set_bindings` then records without category/access
//! branches. Device identity is proven by the brand `'d`;
//! surface-lease expiry remains a runtime fact, still validated. `AnySignature` is the
//! erased form: slots are validated at record time as before.

use super::resource::{AccessMarker, BindlessId, CategoryMarker};
use crate::types::{ResourceAccess, ResourceCategory};

mod sealed {
    pub trait Sealed {}
}

/// Erased signature: no compile-time slot proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AnySignature;
impl sealed::Sealed for AnySignature {}

/// A tuple of typed bindless ids matching a shader's slots in order.
pub trait PipelineSignature<'d>: sealed::Sealed {
    /// True when creation proved the slots (typed signatures).
    const PROVEN: bool;
    /// Declared `(category, access)` per slot; `None` only for the
    /// erased signature, which cannot be proven at creation.
    const SLOTS: &'static [Option<(ResourceCategory, ResourceAccess)>];
    /// The binding tuple accepted by typed `set_bindings`.
    type Bindings;
    /// Erase a binding tuple for recording.
    fn erase_kind(bindings: Self::Bindings) -> Vec<BindlessId<'d>>;
}

impl<'d> PipelineSignature<'d> for AnySignature {
    const PROVEN: bool = false;
    const SLOTS: &'static [Option<(ResourceCategory, ResourceAccess)>] = &[];
    type Bindings = Vec<BindlessId<'d>>;
    fn erase_kind(bindings: Self::Bindings) -> Vec<BindlessId<'d>> {
        bindings
    }
}

macro_rules! signature_tuple {
    ($($c:ident $a:ident $v:ident),+) => {
        impl<'d, $($c: CategoryMarker, $a: AccessMarker),+> sealed::Sealed
            for ($(BindlessId<'d, $c, $a>,)+) {}
        impl<'d, $($c: CategoryMarker, $a: AccessMarker),+> PipelineSignature<'d>
            for ($(BindlessId<'d, $c, $a>,)+)
        {
            const PROVEN: bool = true;
    const SLOTS: &'static [Option<(ResourceCategory, ResourceAccess)>] = &[
                $(match ($c::CATEGORY, $a::ACCESS) {
                    (Some(category), Some(access)) => Some((category, access)),
                    _ => None,
                }),+
            ];
            type Bindings = Self;
            fn erase_kind(bindings: Self::Bindings) -> Vec<BindlessId<'d>> {
                let ($($v,)+) = bindings;
                vec![$($v.erase_kind()),+]
            }
        }
    };
}

signature_tuple!(C0 A0 v0);
signature_tuple!(C0 A0 v0, C1 A1 v1);
signature_tuple!(C0 A0 v0, C1 A1 v1, C2 A2 v2);
signature_tuple!(C0 A0 v0, C1 A1 v1, C2 A2 v2, C3 A3 v3);
signature_tuple!(C0 A0 v0, C1 A1 v1, C2 A2 v2, C3 A3 v3, C4 A4 v4);
signature_tuple!(C0 A0 v0, C1 A1 v1, C2 A2 v2, C3 A3 v3, C4 A4 v4, C5 A5 v5);
signature_tuple!(C0 A0 v0, C1 A1 v1, C2 A2 v2, C3 A3 v3, C4 A4 v4, C5 A5 v5, C6 A6 v6);
signature_tuple!(C0 A0 v0, C1 A1 v1, C2 A2 v2, C3 A3 v3, C4 A4 v4, C5 A5 v5, C6 A6 v6, C7 A7 v7);
