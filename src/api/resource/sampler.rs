use super::super::Result;
use super::common::{BindlessId, Owned, backend_of};
use super::kind::{AccelCategory, ReadAccess, SamplerCategory};
use crate::runtime::{Runtime, SlotPolicy};
use crate::types::{ResourceAccess, ResourceCategory};
use std::sync::Arc;

pub struct ShaderDesc<'a> {
    pub label: Option<&'a str>,
    pub source: &'a str,
    /// Rust-defined GPU types injected into the source.
    pub gpu_types: &'a [crate::slang::GpuType<'a>],
}

struct SamplerShared {
    owned: Owned,
    id: Option<u32>,
}

/// GPU sampler; clones share one resource.
#[derive(Clone)]
pub struct Sampler {
    shared: Arc<SamplerShared>,
}

impl Sampler {
    pub(in super::super) fn create(
        runtime: &Runtime,
        desc: &crate::types::SamplerDesc,
    ) -> Result<Self> {
        Self::create_with_policy(runtime, desc, SlotPolicy::Wait)
    }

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

    #[must_use]
    pub fn bindless_id(&self) -> Option<BindlessId<SamplerCategory, ReadAccess>> {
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

impl crate::accel::AccelerationStructure {
    #[must_use]
    pub fn bindless_id(&self) -> Option<BindlessId<AccelCategory, ReadAccess>> {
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
