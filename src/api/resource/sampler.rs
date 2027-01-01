use super::super::Result;
use super::common::{BindlessId, Owned, backend_of};
use crate::runtime::Runtime;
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
        let backend = backend_of(runtime);
        let handle = backend
            .create_sampler(runtime.inner.handle, desc)
            .map_err(crate::error::NgpuError::from_backend)?;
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
    pub fn bindless_id(&self) -> Option<BindlessId> {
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
    pub fn bindless_id(&self) -> Option<BindlessId> {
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
