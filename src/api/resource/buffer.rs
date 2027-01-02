use super::super::brand::Brand;
use super::super::{Device, Result};
use super::common::{BindlessId, Owned, backend_of};
use super::kind::{
    AnyBufferKind, BroadcastCategory, BroadcastKind, BufferKindMarker, ReadAccess, ReadWriteAccess,
    ScatteredCategory, ScatteredKind, WriteAccess,
};
use crate::backend::BarrierResource;
use crate::error::NgpuError;
use crate::handles::BufferHandle;
use crate::runtime::{Runtime, SlotPolicy};
use crate::types::{
    BufferKind, BufferKindDesc, BufferUsage, MemoryPlacement, ResourceAccess, ResourceCategory,
};
use crate::use_stamp::{StampGuard, UseStamp};
use std::marker::PhantomData;
use std::sync::Arc;

pub struct BufferDesc<'a> {
    pub label: Option<&'a str>,
    /// Bytes.
    pub size: std::num::NonZeroU64,
    /// Kind, element stride, and placement; invalid combinations
    /// (CPU placement on a broadcast buffer, placement flag mixes)
    /// cannot be expressed.
    pub kind: BufferKindDesc,
    pub usage: BufferUsage,
}

#[derive(Debug, Clone)]
pub struct BufferInitDesc<'a> {
    pub label: Option<&'a str>,
    /// Initial contents (nonempty); size is the contents length.
    pub contents: &'a [u8],
    pub kind: BufferKindDesc,
    pub usage: BufferUsage,
}

struct BufferShared {
    owned: Owned<BufferHandle>,
    size: u64,
    kind: BufferKindDesc,
    usage: BufferUsage,
    uav: Option<u32>,
    srv: Option<u32>,
    cbv: Option<u32>,
    /// Reuse-tracking use record, pool-managed buffers only.
    stamp: Option<Arc<UseStamp>>,
}

/// GPU buffer; clones share one resource. `K` proves the kind:
/// only legal `bindless_id` forms exist on typed buffers.
#[derive(Clone)]
pub struct Buffer<'d, K: BufferKindMarker = AnyBufferKind> {
    shared: Arc<BufferShared>,
    _marker: PhantomData<K>,
    _brand: Brand<'d>,
}

impl<'d, K: BufferKindMarker> Buffer<'d, K> {
    const fn from_shared(shared: Arc<BufferShared>) -> Self {
        Self {
            shared,
            _marker: PhantomData,
            _brand: Brand::new(),
        }
    }

    /// Erase kind proof for heterogeneous collections, keeping
    /// the device brand.
    #[must_use]
    pub fn erase_kind(self) -> Buffer<'d> {
        Buffer::from_shared(self.shared)
    }

    /// Erase the device brand (and kind proof): the `'static`
    /// form, checked at runtime wherever it is used. Re-enter
    /// branded code with [`Buffer::try_brand`].
    #[must_use]
    pub fn erase(self) -> Buffer<'static> {
        Buffer::from_shared(self.shared)
    }
}

impl<K: BufferKindMarker> Buffer<'static, K> {
    /// Re-enter branded code: one runtime identity check against
    /// `device`, then the buffer carries that device's brand.
    ///
    /// # Errors
    /// The buffer was created on a different device.
    pub fn try_brand<'d>(self, device: &Device<'d>) -> Result<Buffer<'d, K>> {
        self.check_runtime(device.runtime())?;
        Ok(Buffer::from_shared(self.shared))
    }
}

impl Buffer<'_> {
    pub(in super::super) fn create(runtime: &Runtime, desc: &BufferDesc<'_>) -> Result<Self> {
        Self::create_with(runtime, desc, None, SlotPolicy::Wait)
    }

    pub(in super::super) fn create_with_policy(
        runtime: &Runtime,
        desc: &BufferDesc<'_>,
        policy: SlotPolicy,
    ) -> Result<Self> {
        Self::create_with(runtime, desc, None, policy)
    }

    /// Pool creation; `stamp` tracks recording/submission use.
    pub(in super::super) fn create_stamped(
        runtime: &Runtime,
        desc: &BufferDesc<'_>,
        stamp: Arc<UseStamp>,
    ) -> Result<Self> {
        Self::create_with(runtime, desc, Some(stamp), SlotPolicy::Wait)
    }

    fn create_with(
        runtime: &Runtime,
        desc: &BufferDesc<'_>,
        stamp: Option<Arc<UseStamp>>,
        policy: SlotPolicy,
    ) -> Result<Self> {
        tracing::trace!(label = ?desc.label, size = desc.size.get(), "creating buffer");
        let backend = backend_of(runtime);
        // DX12 scattered buffers hold UAV+SRV descriptors in the
        // unified heap; every other category takes one slot.
        let scattered = desc.kind.kind() == BufferKind::Scattered;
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
                    desc.size.get(),
                    desc.kind.kind(),
                    desc.kind.element_stride().map(std::num::NonZeroU32::get),
                    desc.kind.flags(desc.usage),
                )
            },
        )?;
        let (uav, srv, cbv) = match desc.kind.kind() {
            BufferKind::Broadcast => (None, None, backend.buffer_bindless_index(handle)),
            BufferKind::Scattered => (
                backend.buffer_bindless_index(handle),
                backend.buffer_bindless_srv_index(handle),
                None,
            ),
        };
        Ok(Self::from_shared(Arc::new(BufferShared {
            owned: Owned::new(
                runtime,
                handle,
                |backend, handle| backend.destroy_buffer(handle),
                Some(BarrierResource::Buffer(handle)),
            ),
            size: desc.size.get(),
            kind: desc.kind,
            usage: desc.usage,
            uav,
            srv,
            cbv,
            stamp,
        })))
    }
}

impl<'d, K: BufferKindMarker> Buffer<'d, K> {
    pub(in super::super) fn raw(&self) -> BufferHandle {
        self.shared.owned.handle
    }

    pub(in super::super) fn check_runtime(&self, runtime: &Runtime) -> Result<()> {
        self.shared.owned.check_runtime(runtime, "buffer")
    }

    /// Guard marking this recording as using a pool-managed buffer.
    pub(in super::super) fn stamp_guard(&self) -> Option<StampGuard> {
        self.shared.stamp.as_ref().map(UseStamp::acquire)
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
        self.shared.kind.kind()
    }

    /// Creation descriptor kind (stride and placement included).
    #[must_use]
    pub fn kind_desc(&self) -> BufferKindDesc {
        self.shared.kind
    }

    /// Scattered placement; `None` for broadcast buffers.
    #[must_use]
    pub fn placement(&self) -> Option<MemoryPlacement> {
        match self.shared.kind {
            BufferKindDesc::Broadcast { .. } => None,
            BufferKindDesc::Scattered { placement, .. } => Some(placement),
        }
    }

    /// Creation usage.
    #[must_use]
    pub fn usage(&self) -> BufferUsage {
        self.shared.usage
    }

    /// Bindless id for `access`; `None` for invalid combinations.
    /// `Read` is SRV (`Broadcast` CBV); `Write`/`ReadWrite` are UAV.
    #[must_use]
    pub fn bindless_id(&self, access: ResourceAccess) -> Option<BindlessId<'d>> {
        let (category, index) = match (self.shared.kind.kind(), access) {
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

impl<'d> Buffer<'d> {
    /// Prove scattered kind once; `None` for broadcast buffers.
    #[must_use]
    pub fn into_scattered(self) -> Option<Buffer<'d, ScatteredKind>> {
        (self.kind() == BufferKind::Scattered).then(|| Buffer::from_shared(self.shared))
    }

    /// Prove broadcast kind once; `None` for scattered buffers.
    #[must_use]
    pub fn into_broadcast(self) -> Option<Buffer<'d, BroadcastKind>> {
        (self.kind() == BufferKind::Broadcast).then(|| Buffer::from_shared(self.shared))
    }
}

impl<'d> Buffer<'d, ScatteredKind> {
    /// SRV id; `None` only if no slot is assigned.
    #[must_use]
    pub fn read_id(&self) -> Option<BindlessId<'d, ScatteredCategory, ReadAccess>> {
        self.bindless_id(ResourceAccess::Read)
            .map(super::common::BindlessId::retype)
    }

    /// UAV write id; `None` only if no slot is assigned.
    #[must_use]
    pub fn write_id(&self) -> Option<BindlessId<'d, ScatteredCategory, WriteAccess>> {
        self.bindless_id(ResourceAccess::Write)
            .map(super::common::BindlessId::retype)
    }

    /// UAV read-write id; `None` only if no slot is assigned.
    #[must_use]
    pub fn read_write_id(&self) -> Option<BindlessId<'d, ScatteredCategory, ReadWriteAccess>> {
        self.bindless_id(ResourceAccess::ReadWrite)
            .map(super::common::BindlessId::retype)
    }
}

impl<'d> Buffer<'d, BroadcastKind> {
    /// CBV id; `None` only if no slot is assigned. Broadcast
    /// buffers have no write id: that form does not exist.
    #[must_use]
    pub fn read_id(&self) -> Option<BindlessId<'d, BroadcastCategory, ReadAccess>> {
        self.bindless_id(ResourceAccess::Read)
            .map(super::common::BindlessId::retype)
    }
}
