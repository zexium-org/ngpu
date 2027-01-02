//! Pipeline binding signatures.
//!
//! A signature is a tuple of typed [`BindlessId`]s, e.g.
//! `(BindlessId<'d, ScatteredCategory, ReadWriteAccess>,
//! BindlessId<'d, BroadcastCategory, ReadAccess>)`. Creation checks the
//! signature once against the shader's declared slots and bakes the
//! proof into the pipeline type (`ComputePipeline<'d, Sig>`,
//! `RenderPipeline<'d, N, Sig>`, ...); `set_bindings` then records
//! without category/access branches on every pass kind. Device
//! identity is proven by the brand `'d`, and surface ids carry their
//! frame borrow in the type. `AnySignature` is the explicit erased
//! form: slots are validated at record time as before.
//!
//! One `set_bindings` entry serves both forms: its argument type is
//! `Sig::Bindings`, a tuple of typed ids for a proven signature and
//! a slice of erased ids for `AnySignature`.

use super::resource::{
    AccessMarker, AnyAccess, AnyCategory, BindlessId, CategoryMarker, FrameBindlessId,
};
use crate::types::{ResourceAccess, ResourceCategory};
use std::borrow::Cow;

mod sealed {
    pub trait Sealed {}
}

/// Erased signature: no compile-time slot proof. Always written
/// explicitly; there is no default signature.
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
    /// The binding argument accepted by `set_bindings`: `'a` is the
    /// argument borrow, `'f` the frame borrow of the ids.
    type Bindings<'a, 'f>
    where
        'd: 'a,
        'f: 'a;
    /// Erase a binding argument for recording.
    fn erase_kind<'a, 'f>(
        bindings: Self::Bindings<'a, 'f>,
    ) -> Cow<'a, [FrameBindlessId<'d, 'f, AnyCategory, AnyAccess>]>;
}

impl<'d> PipelineSignature<'d> for AnySignature {
    const PROVEN: bool = false;
    const SLOTS: &'static [Option<(ResourceCategory, ResourceAccess)>] = &[];
    type Bindings<'a, 'f>
        = &'a [FrameBindlessId<'d, 'f, AnyCategory, AnyAccess>]
    where
        'd: 'a,
        'f: 'a;
    fn erase_kind<'a, 'f>(
        bindings: Self::Bindings<'a, 'f>,
    ) -> Cow<'a, [FrameBindlessId<'d, 'f, AnyCategory, AnyAccess>]> {
        Cow::Borrowed(bindings)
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
            type Bindings<'x, 'f> = ($(FrameBindlessId<'d, 'f, $c, $a>,)+)
            where
                'd: 'x,
                'f: 'x;
            fn erase_kind<'x, 'f>(
                bindings: Self::Bindings<'x, 'f>,
            ) -> Cow<'x, [FrameBindlessId<'d, 'f, AnyCategory, AnyAccess>]> {
                let ($($v,)+) = bindings;
                Cow::Owned(vec![$($v.erase_kind()),+])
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
