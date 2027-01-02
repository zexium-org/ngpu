use super::super::brand::Brand;
use super::super::{Device, Result};
use super::common::{BindlessId, Owned, backend_of};
use super::kind::{AccelCategory, ReadAccess, SamplerCategory};
use crate::handles::SamplerHandle;
use crate::runtime::{Runtime, SlotPolicy};
use crate::types::{AddressMode, CompareFunction, FilterMode, ResourceAccess, ResourceCategory};
use std::sync::{Arc, Weak};

pub struct ShaderDesc<'a> {
    pub label: Option<&'a str>,
    pub source: &'a str,
    /// Rust-defined GPU types injected into the source.
    pub gpu_types: &'a [crate::slang::GpuType<'a>],
}

struct SamplerShared {
    owned: Owned<SamplerHandle>,
    id: Option<u32>,
}

/// Interning key over every [`crate::types::SamplerDesc`] field;
/// floats key on their bits so equality is exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(in super::super) struct SamplerKey {
    address_mode_u: AddressMode,
    address_mode_v: AddressMode,
    address_mode_w: AddressMode,
    mag_filter: FilterMode,
    min_filter: FilterMode,
    mipmap_filter: FilterMode,
    anisotropy_bits: u32,
    compare: Option<CompareFunction>,
    lod_min_bits: u32,
    lod_max_bits: u32,
}

impl SamplerKey {
    /// Destructuring makes a new descriptor field a compile error
    /// here instead of a silent interning collision.
    pub(in super::super) const fn from_desc(desc: &crate::types::SamplerDesc) -> Self {
        let crate::types::SamplerDesc {
            address_mode_u,
            address_mode_v,
            address_mode_w,
            mag_filter,
            min_filter,
            mipmap_filter,
            anisotropy,
            compare,
            lod,
        } = *desc;
        Self {
            address_mode_u,
            address_mode_v,
            address_mode_w,
            mag_filter,
            min_filter,
            mipmap_filter,
            anisotropy_bits: anisotropy.get().to_bits(),
            compare,
            lod_min_bits: lod.min().to_bits(),
            lod_max_bits: lod.max().to_bits(),
        }
    }
}

/// Weak sampler reference for the device interning cache: the
/// sampler is recreated once every strong clone is dropped.
pub(in super::super) struct WeakSampler(Weak<SamplerShared>);

impl WeakSampler {
    pub(in super::super) fn upgrade<'d>(&self) -> Option<Sampler<'d>> {
        self.0.upgrade().map(|shared| Sampler {
            shared,
            _brand: Brand::new(),
        })
    }

    pub(in super::super) fn is_alive(&self) -> bool {
        self.0.strong_count() > 0
    }
}

/// GPU sampler; clones share one resource.
#[derive(Clone)]
pub struct Sampler<'d> {
    shared: Arc<SamplerShared>,
    _brand: Brand<'d>,
}

impl<'d> Sampler<'d> {
    pub(in super::super) fn create_with_policy(
        runtime: &Runtime,
        desc: &crate::types::SamplerDesc,
        policy: SlotPolicy,
    ) -> Result<Self> {
        let backend = backend_of(runtime);
        let handle = runtime.create_with_slot_policy(
            policy,
            |_| 1,
            || backend.create_sampler(runtime.inner.handle, desc),
        )?;
        let id = backend.sampler_bindless_index(handle);
        Ok(Self {
            _brand: Brand::new(),
            shared: Arc::new(SamplerShared {
                owned: Owned::new(
                    runtime,
                    handle,
                    |backend, handle| backend.destroy_sampler(handle),
                    None,
                ),
                id,
            }),
        })
    }

    pub(in super::super) fn downgrade(&self) -> WeakSampler {
        WeakSampler(Arc::downgrade(&self.shared))
    }

    /// Erase the device brand: the `'static` form, checked at
    /// runtime wherever it is used. Re-enter branded code with
    /// [`Sampler::try_brand`].
    #[must_use]
    pub fn erase(self) -> Sampler<'static> {
        Sampler {
            shared: self.shared,
            _brand: Brand::new(),
        }
    }

    #[must_use]
    pub fn bindless_id(&self) -> Option<BindlessId<'d, SamplerCategory, ReadAccess>> {
        self.shared.id.and_then(|index| {
            BindlessId::issue(
                &self.shared.owned.runtime,
                ResourceCategory::Sampler,
                ResourceAccess::Read,
                index,
                None,
                None,
            )
        })
    }
}

impl<'d> crate::accel::AccelerationStructure<'d> {
    #[must_use]
    pub fn bindless_id(&self) -> Option<BindlessId<'d, AccelCategory, ReadAccess>> {
        // An unbuilt structure has undefined contents; issuing an id would
        // let a shader trace against it. Record a build first.
        if !self.is_gpu_built() {
            return None;
        }
        self.handle(ResourceAccess::Read).and_then(|handle| {
            BindlessId::issue(
                self.runtime(),
                ResourceCategory::Accel,
                ResourceAccess::Read,
                handle.index(),
                None,
                None,
            )
        })
    }
}

impl Sampler<'static> {
    /// Re-enter branded code: one runtime identity check against
    /// `device`, then the sampler carries that device's brand.
    ///
    /// # Errors
    /// The sampler was created on a different device.
    pub fn try_brand<'d>(self, device: &Device<'d>) -> Result<Sampler<'d>> {
        self.shared
            .owned
            .check_runtime(device.runtime(), "sampler")?;
        Ok(Sampler {
            shared: self.shared,
            _brand: Brand::new(),
        })
    }
}
