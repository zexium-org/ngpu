use super::super::brand::Brand;
use super::super::error::Result;
use super::common::{BindlessId, Owned, backend_of};
use super::kind::{ReadAccess, SamplerCategory};
use crate::handles::SamplerHandle;
use crate::runtime::{Runtime, SlotPolicy};
use crate::types::{AddressMode, CompareFunction, FilterMode, ResourceAccess, ResourceCategory};
use std::sync::{Arc, Weak};

struct SamplerShared {
    owned: Owned<SamplerHandle>,
    id: Option<u32>,
}

/// Interning key over every [`crate::types::SamplerDesc`] field
/// except `label`, which is creation-time naming, not identity;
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
    pub(in super::super) const fn from_desc(desc: &crate::types::SamplerDesc<'_>) -> Self {
        let crate::types::SamplerDesc {
            label: _,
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
        desc: &crate::types::SamplerDesc<'_>,
        policy: SlotPolicy,
    ) -> Result<Self> {
        let backend = backend_of(runtime);
        let handle = runtime.create_with_slot_policy(
            policy,
            |_| 1,
            || backend.create_sampler(runtime.inner.handle, desc),
        )?;
        if let Some(label) = desc.label {
            backend.set_sampler_debug_name(handle, label);
        }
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

    #[must_use]
    /// Sampler read id; `None` only for an unassigned slot.
    pub fn bindless_id(&self) -> Option<BindlessId<'d, SamplerCategory, ReadAccess>> {
        self.shared.id.map(|index| {
            BindlessId::issue(
                &self.shared.owned.runtime,
                ResourceCategory::Sampler,
                ResourceAccess::Read,
                index,
                None,
            )
        })
    }
}
