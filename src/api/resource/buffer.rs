use super::super::Result;
use super::common::{BindlessId, Owned, backend_of};
use crate::backend::BarrierResource;
use crate::error::NgpuError;
use crate::runtime::{Runtime, SlotPolicy};
use crate::types::{BufferFlags, BufferKind, ResourceAccess, ResourceCategory};
use std::sync::Arc;

pub struct BufferDesc<'a> {
    pub label: Option<&'a str>,
    /// Bytes (nonzero).
    pub size: u64,
    pub kind: BufferKind,
    /// Structured-buffer element stride.
    pub element_stride: Option<u32>,
    pub flags: BufferFlags,
}

#[derive(Debug, Clone)]
pub struct BufferInitDesc<'a> {
    pub label: Option<&'a str>,
    /// Initial contents (nonempty); size is the contents length.
    pub contents: &'a [u8],
    pub kind: BufferKind,
    /// Structured-buffer element stride.
    pub element_stride: Option<u32>,
    pub flags: BufferFlags,
}

struct BufferShared {
    owned: Owned,
    size: u64,
    kind: BufferKind,
    flags: BufferFlags,
    uav: Option<u32>,
    srv: Option<u32>,
    cbv: Option<u32>,
}

/// GPU buffer; clones share one resource.
#[derive(Clone)]
pub struct Buffer {
    shared: Arc<BufferShared>,
}

impl Buffer {
    pub(in super::super) fn create(runtime: &Runtime, desc: &BufferDesc<'_>) -> Result<Self> {
        Self::create_with_policy(runtime, desc, SlotPolicy::Wait)
    }

    pub(in super::super) fn create_with_policy(
        runtime: &Runtime,
        desc: &BufferDesc<'_>,
        policy: SlotPolicy,
    ) -> Result<Self> {
        if desc.size == 0 {
            return Err(NgpuError::Validation(
                "buffer size must be non-zero".to_owned(),
            ));
        }
        tracing::trace!(label = ?desc.label, size = desc.size, "creating buffer");
        let backend = backend_of(runtime);
        // DX12 scattered buffers hold UAV+SRV descriptors in the
        // unified heap; every other category takes one slot.
        let scattered = desc.kind == BufferKind::Scattered;
        let handle = runtime.create_with_slot_policy(
            policy,
            |category| {
                if scattered && category == crate::error::SlotCategory::CbvSrvUav {
                    2
                } else {
                    1
                }
            },
            || {
                backend.create_buffer(
                    runtime.inner.handle,
                    desc.size,
                    desc.kind,
                    desc.element_stride,
                    desc.flags,
                )
            },
        )?;
        let (uav, srv, cbv) = match desc.kind {
            BufferKind::Broadcast => (None, None, backend.buffer_bindless_index(handle)),
            BufferKind::Scattered => (
                backend.buffer_bindless_index(handle),
                backend.buffer_bindless_srv_index(handle),
                None,
            ),
        };
        Ok(Self {
            shared: Arc::new(BufferShared {
                owned: Owned::new(
                    runtime,
                    handle,
                    |backend, handle| backend.destroy_buffer(handle),
                    Some(BarrierResource::Buffer(handle)),
                ),
                size: desc.size,
                kind: desc.kind,
                flags: desc.flags,
                uav,
                srv,
                cbv,
            }),
        })
    }

    pub(in super::super) fn raw(&self) -> u64 {
        self.shared.owned.handle
    }

    pub(in super::super) fn check_runtime(&self, runtime: &Runtime) -> Result<()> {
        self.shared.owned.check_runtime(runtime, "buffer")
    }

    pub(in super::super) fn keepalive(&self) -> super::super::encoder::Keepalive {
        Arc::clone(&self.shared) as super::super::encoder::Keepalive
    }

    pub(in super::super) fn check_range(&self, offset: u64, len: u64) -> Result<()> {
        match offset.checked_add(len) {
            Some(end) if end <= self.shared.size => Ok(()),
            _ => Err(NgpuError::Validation(format!(
                "buffer range {offset}+{len} exceeds size {}",
                self.shared.size
            ))),
        }
    }

    /// Size in bytes.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.shared.size
    }

    #[must_use]
    pub fn kind(&self) -> BufferKind {
        self.shared.kind
    }

    /// Creation flags.
    #[must_use]
    pub fn flags(&self) -> BufferFlags {
        self.shared.flags
    }

    /// Bindless id for `access`; `None` for invalid combinations.
    /// `Read` is SRV (`Broadcast` CBV); `Write`/`ReadWrite` are UAV.
    #[must_use]
    pub fn bindless_id(&self, access: ResourceAccess) -> Option<BindlessId> {
        let (category, index) = match (self.shared.kind, access) {
            (BufferKind::Broadcast, ResourceAccess::Read) => {
                (ResourceCategory::Broadcast, self.shared.cbv)
            }
            (BufferKind::Broadcast, ResourceAccess::Write | ResourceAccess::ReadWrite) => {
                return None;
            }
            (BufferKind::Scattered, ResourceAccess::Read) => {
                (ResourceCategory::Scattered, self.shared.srv)
            }
            (BufferKind::Scattered, ResourceAccess::Write | ResourceAccess::ReadWrite) => {
                (ResourceCategory::Scattered, self.shared.uav)
            }
        };
        index.and_then(|index| {
            BindlessId::issue(
                &self.shared.owned.runtime,
                category,
                access,
                index,
                None,
                Some(BarrierResource::Buffer(self.raw())),
            )
        })
    }
}
