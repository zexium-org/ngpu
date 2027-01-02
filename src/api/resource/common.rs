use super::super::brand::Brand;
use super::super::{Device, Result};
use super::kind::{AccessMarker, AnyAccess, AnyCategory, CategoryMarker};
use crate::backend::{BarrierResource, GpuBackend, SharedBackend};
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::sync::RwLockExt;
use crate::types::{ResourceAccess, ResourceCategory};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock, RwLockReadGuard};

pub fn backend_of(runtime: &Runtime) -> &SharedBackend {
    &runtime.inner.backend
}

/// Runtime device-identity check. Retained for the erased
/// (`'static`) path, where values of different devices share the
/// brand; on branded paths the brand already proves identity and
/// this always passes. Callers serve both paths through one
/// signature, so the check lives here once.
pub(in super::super) fn check_same_runtime(
    expected: &Runtime,
    actual: &Runtime,
    what: &str,
) -> Result<()> {
    if Arc::ptr_eq(&expected.inner, &actual.inner) {
        Ok(())
    } else {
        Err(NgpuError::Validation(format!(
            "{what} was created on a different device"
        )))
    }
}

/// Bindless resource id: slot, [`ResourceCategory`], device, lease.
///
/// `set_bindings` validates at record time (errors at
/// [`CommandEncoder::finish`](super::super::CommandEncoder::finish)); submit
/// revalidates expiry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindlessId<'d, C: CategoryMarker = AnyCategory, A: AccessMarker = AnyAccess> {
    /// Backend bindless slot; independent space per category.
    index: u32,
    category: ResourceCategory,
    /// Descriptor kind the slot holds (SRV vs UAV); validated against
    /// the shader parameter type at `set_bindings`.
    access: ResourceAccess,
    /// Issuing device (`Runtime::bindless_device_id`).
    device: u64,
    /// Expirable lease token; 0 means never expires.
    lease: u64,
    /// Lease generation at issue; expiry advances it, so reused slots
    /// never match old ids.
    generation: u64,
    _marker: PhantomData<(C, A)>,
    _brand: Brand<'d>,
}

impl<'d, C: CategoryMarker, A: AccessMarker> BindlessId<'d, C, A> {
    /// Issue an id from a resource; `None` if its lease already expired.
    pub(super) fn issue(
        runtime: &Runtime,
        category: ResourceCategory,
        access: ResourceAccess,
        index: u32,
        lease: Option<&Arc<TextureLease>>,
        resource: Option<BarrierResource>,
    ) -> Option<Self> {
        let (lease_token, generation) = match lease {
            Some(lease) => {
                if !lease.is_valid() {
                    return None;
                }
                runtime.register_bindless_lease(
                    lease.token,
                    &(Arc::clone(lease) as Arc<dyn std::any::Any + Send + Sync>),
                );
                (lease.token, lease.generation())
            }
            None => (0, 0),
        };
        // Declare-miss validation resolves slots through the runtime registry;
        // registering only when it is on keeps `BindlessId` (and normal mode)
        // free of the resource handle. Samplers/accel pass `None`: they cannot
        // be named by `declare_uses`, so they are never misses. After the lease
        // check, so an expired lease cannot overwrite a reused slot's entry.
        if let Some(resource) = resource
            && runtime
                .validation()
                .contains(crate::validation_env::Validation::DECLARE)
        {
            runtime.register_bindless_resource(category, index, resource);
        }
        Some(Self {
            index,
            category,
            access,
            device: runtime.bindless_device_id(),
            lease: lease_token,
            generation,
            _marker: PhantomData,
            _brand: Brand::new(),
        })
    }

    /// Raw slot number for push constants.
    ///
    /// This bypasses validation: the caller must guarantee issuing device and resource
    /// lifetime, or a reused slot silently references another resource. Prefer passing
    /// the id itself to `set_bindings`.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.index
    }

    #[must_use]
    pub const fn category(self) -> ResourceCategory {
        self.category
    }

    #[must_use]
    pub const fn access(self) -> ResourceAccess {
        self.access
    }

    /// Re-type an id whose category/access were just established
    /// by the issuing resource kind.
    pub(in super::super) fn retype<C2: CategoryMarker, A2: AccessMarker>(
        self,
    ) -> BindlessId<'d, C2, A2> {
        debug_assert!(C2::CATEGORY.is_none_or(|c| c == self.category));
        debug_assert!(A2::ACCESS.is_none_or(|a| a == self.access));
        BindlessId {
            index: self.index,
            category: self.category,
            access: self.access,
            device: self.device,
            lease: self.lease,
            generation: self.generation,
            _marker: PhantomData,
            _brand: Brand::new(),
        }
    }

    /// Erase category/access proof for heterogeneous binding lists,
    /// keeping the device brand. The erased `set_bindings` path
    /// validates kind at record time.
    #[must_use]
    pub fn erase_kind(self) -> BindlessId<'d> {
        self.retype()
    }

    /// Erase the device brand (and category/access proof): the
    /// `'static` form, checked at runtime wherever it is used.
    /// Re-enter branded code with [`Self::try_brand`].
    #[must_use]
    pub const fn erase(self) -> BindlessId<'static> {
        BindlessId {
            index: self.index,
            category: self.category,
            access: self.access,
            device: self.device,
            lease: self.lease,
            generation: self.generation,
            _marker: PhantomData,
            _brand: Brand::new(),
        }
    }
}

impl<C: CategoryMarker, A: AccessMarker> BindlessId<'static, C, A> {
    /// Re-enter branded code: one runtime identity check against
    /// `device`, then the id carries that device's brand.
    ///
    /// # Errors
    /// The id was issued by a different device.
    pub fn try_brand<'d>(self, device: &Device<'d>) -> Result<BindlessId<'d, C, A>> {
        if self.device != device.runtime().bindless_device_id() {
            return Err(NgpuError::Validation(
                "bindless id was created on a different device".to_owned(),
            ));
        }
        Ok(BindlessId {
            index: self.index,
            category: self.category,
            access: self.access,
            device: self.device,
            lease: self.lease,
            generation: self.generation,
            _marker: PhantomData,
            _brand: Brand::new(),
        })
    }
}

impl<C: CategoryMarker, A: AccessMarker> BindlessId<'_, C, A> {
    /// Validate device, slot category, and lease generation.
    ///
    /// `expected` `None` skips only category validation. Returns the lease so the
    /// recording can hold it until submission.
    pub(in super::super) fn validate(
        self,
        runtime: &Runtime,
        slot: usize,
        expected: Option<(ResourceCategory, ResourceAccess)>,
    ) -> Result<Option<Arc<TextureLease>>> {
        if self.device != runtime.bindless_device_id() {
            return Err(NgpuError::Validation(
                "bindless id was created on a different device".to_owned(),
            ));
        }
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
        if self.lease == 0 {
            return Ok(None);
        }
        let lease = runtime
            .bindless_lease(self.lease)
            .and_then(|lease| lease.downcast::<TextureLease>().ok())
            .filter(|lease| lease.generation() == self.generation && lease.is_valid())
            .ok_or_else(TextureLease::expired)?;
        Ok(Some(lease))
    }
}

/// Lifetime of a texture expirable by its owner (e.g. swapchain image).
///
/// Submit/host-write hold the read lock into the backend, so expiry
/// cannot race them; `Queue::submit` revalidates just before submitting.
pub(in super::super) struct TextureLease {
    valid: RwLock<bool>,
    /// Registry key; process-unique, never 0.
    token: u64,
    /// Advances on each expiry; issued ids carry their issue-time value.
    generation: AtomicU64,
}

/// Lease token counter; 0 reserved for "no lease".
static NEXT_LEASE_TOKEN: AtomicU64 = AtomicU64::new(1);

impl TextureLease {
    #[cfg_attr(
        not(feature = "graphics"),
        expect(dead_code, reason = "surface leases are only created with graphics")
    )]
    pub(in super::super) fn new() -> Arc<Self> {
        Arc::new(Self {
            valid: RwLock::new(true),
            token: NEXT_LEASE_TOKEN.fetch_add(1, Ordering::Relaxed),
            generation: AtomicU64::new(0),
        })
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    #[cfg_attr(
        not(feature = "graphics"),
        expect(
            dead_code,
            reason = "surface leases are only invalidated with graphics"
        )
    )]
    pub(in super::super) fn invalidate(&self) {
        *self.valid.write_unpoisoned() = false;
        // Advance generation to expire all issued ids, even if the slot is reused.
        self.generation.fetch_add(1, Ordering::AcqRel);
    }

    pub(in super::super) fn is_valid(&self) -> bool {
        *self.valid.read_unpoisoned()
    }

    pub(in super::super) fn check(&self) -> Result<()> {
        if self.is_valid() {
            Ok(())
        } else {
            Err(Self::expired())
        }
    }

    pub(in super::super) fn lock_valid(&self) -> Result<RwLockReadGuard<'_, bool>> {
        let guard = self.valid.read_unpoisoned();
        if *guard {
            Ok(guard)
        } else {
            Err(Self::expired())
        }
    }

    fn expired() -> NgpuError {
        NgpuError::Validation(
            "surface texture is no longer valid after present, resize, or surface destruction"
                .to_owned(),
        )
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
    pub(super) fn check_runtime(&self, runtime: &Runtime, what: &str) -> Result<()> {
        check_same_runtime(runtime, &self.runtime, what)
    }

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
