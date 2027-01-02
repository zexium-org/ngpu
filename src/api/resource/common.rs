use super::super::brand::Brand;
use super::super::error::Result;
use super::kind::{AccessMarker, AnyAccess, AnyCategory, CategoryMarker};
use crate::backend::{BarrierResource, GpuBackend, SharedBackend};
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::types::{ResourceAccess, ResourceCategory};
use std::marker::PhantomData;

pub fn backend_of(runtime: &Runtime) -> &SharedBackend {
    &runtime.inner.backend
}

/// Bindless resource id: slot and [`ResourceCategory`].
///
/// `'d` is the device brand: an id from another device cannot be
/// recorded here, so no runtime identity check exists. `'f` is a
/// frame borrow for surface-image ids (`'static` for ordinary
/// resources): a surface id can only be recorded into an encoder
/// carrying the same frame borrow, and that encoder's
/// [`CommandBuffer`](super::super::encoder::CommandBuffer) must be submitted
/// before the frame can present, because presenting moves the
/// frame while the borrow is live. No lease or expiry check
/// remains; the borrow checker is the whole mechanism.
///
/// `set_bindings` validates category/access at record time (errors
/// at [`CommandEncoder::finish`](super::super::encoder::CommandEncoder::finish)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameBindlessId<'d, 'f, C: CategoryMarker, A: AccessMarker> {
    /// Backend bindless slot; independent space per category.
    index: u32,
    category: ResourceCategory,
    /// Descriptor kind the slot holds (SRV vs UAV); validated against
    /// the shader parameter type at `set_bindings`.
    access: ResourceAccess,
    _marker: PhantomData<(C, A)>,
    _frame: PhantomData<&'f ()>,
    _brand: Brand<'d>,
}

/// Ordinary bindless id: no frame borrow (`'static`).
pub type BindlessId<'d, C, A> = FrameBindlessId<'d, 'static, C, A>;

impl<'d, 'f, C: CategoryMarker, A: AccessMarker> FrameBindlessId<'d, 'f, C, A> {
    /// Issue an id from a resource.
    pub(crate) fn issue(
        runtime: &Runtime,
        category: ResourceCategory,
        access: ResourceAccess,
        index: u32,
        resource: Option<BarrierResource>,
    ) -> Self {
        // Declare-miss validation resolves slots through the runtime registry;
        // registering only when it is on keeps `BindlessId` (and normal mode)
        // free of the resource handle. Samplers/accel pass `None`: they cannot
        // be named by `declare_uses`, so they are never misses.
        if let Some(resource) = resource
            && runtime
                .validation()
                .contains(crate::validation_env::Validation::DECLARE)
        {
            runtime.register_bindless_resource(category, index, resource);
        }
        Self {
            index,
            category,
            access,
            _marker: PhantomData,
            _frame: PhantomData,
            _brand: Brand::new(),
        }
    }

    /// Raw slot number, crate-internal only: recording paths turn
    /// ids into backend indices here. No public accessor exists;
    /// push constants take the id itself as a
    /// [`PushWord`](crate::types::PushWord).
    #[must_use]
    pub(crate) const fn index(self) -> u32 {
        self.index
    }

    #[must_use]
    /// Runtime category of this id.
    pub const fn category(self) -> ResourceCategory {
        self.category
    }

    #[must_use]
    /// Runtime access of this id.
    pub const fn access(self) -> ResourceAccess {
        self.access
    }

    /// Re-type an id whose category/access were just established
    /// by the issuing resource kind.
    pub(in super::super) fn retype<C2: CategoryMarker, A2: AccessMarker>(
        self,
    ) -> FrameBindlessId<'d, 'f, C2, A2> {
        debug_assert!(C2::CATEGORY.is_none_or(|c| c == self.category));
        debug_assert!(A2::ACCESS.is_none_or(|a| a == self.access));
        FrameBindlessId {
            index: self.index,
            category: self.category,
            access: self.access,
            _marker: PhantomData,
            _frame: PhantomData,
            _brand: Brand::new(),
        }
    }

    /// Erase category/access proof for heterogeneous binding lists,
    /// keeping the device brand and frame borrow. The erased-kind
    /// `set_bindings` path validates kind at record time.
    #[must_use]
    pub fn erase_kind(self) -> FrameBindlessId<'d, 'f, AnyCategory, AnyAccess> {
        self.retype()
    }

    /// Validate slot category/access against the shader slot.
    /// `expected` `None` skips validation. Device identity and
    /// frame lifetime are proven by `'d`/`'f`, never checked here.
    pub(in super::super) fn validate(
        self,
        slot: usize,
        expected: Option<(ResourceCategory, ResourceAccess)>,
    ) -> Result<()> {
        if let Some((expected_category, expected_access)) = expected {
            if expected_category != self.category {
                return Err(NgpuError::Validation(format!(
                    "bindless id kind mismatch at slot {slot}: shader expects {}, got {}",
                    expected_category.name(),
                    self.category.name()
                )));
            }
            if !self.access.satisfies(expected_access) {
                return Err(NgpuError::Validation(format!(
                    "bindless id access mismatch at slot {slot}: shader expects {} \
                     but id is {}; `Scattered<T>` needs a Write/ReadWrite (UAV) id, \
                     `BufRO<T>` a Read (SRV) id",
                    expected_access.name(),
                    self.access.name()
                )));
            }
        }
        Ok(())
    }
}

impl<C: CategoryMarker, A: AccessMarker> crate::types::push_sealed::Sealed
    for FrameBindlessId<'_, '_, C, A>
{
}

impl<C: CategoryMarker + Copy, A: AccessMarker + Copy> crate::types::PushWord
    for FrameBindlessId<'_, '_, C, A>
{
    fn into_word(self) -> u32 {
        self.index
    }
}

/// Backend resource destroyed on drop.
///
/// While the backend lock is held elsewhere, destruction defers to the
/// next backend operation, closure exit, or shutdown, so any thread/drop
/// order is deadlock-free. GPU retirement is the backend's own deferral.
pub(super) struct Owned<H: Copy> {
    pub(super) runtime: Runtime,
    pub(super) handle: H,
    destroy: fn(&dyn GpuBackend, H),
    /// `Some` for owning buffers/textures: forgotten from trackers at
    /// destroy-request time so a reused handle inherits no stale usage.
    ///
    /// `None` for borrowed textures (owner retires them; forgetting on a
    /// borrowed clone's drop would skip a needed barrier) and samplers.
    barrier: Option<BarrierResource>,
}

impl<H: Copy> Owned<H> {
    pub(super) fn new(
        runtime: &Runtime,
        handle: H,
        destroy: fn(&dyn GpuBackend, H),
        barrier: Option<BarrierResource>,
    ) -> Self {
        Self {
            runtime: runtime.clone(),
            handle,
            destroy,
            barrier,
        }
    }
}

impl<H: Copy> Drop for Owned<H> {
    fn drop(&mut self) {
        if let Some(resource) = self.barrier {
            self.runtime.forget_barrier_resource(resource);
        }
        (self.destroy)(&*self.runtime.inner.backend, self.handle);
    }
}
