use super::super::brand::Brand;
use super::super::error::Result;
use super::common::{BindlessId, Owned, backend_of};
use super::kind::{
    AnyAccess, AnyBufferKind, AnyCategory, BroadcastCategory, BroadcastKind, BufferKindMarker,
    ReadAccess, ReadWriteAccess, ScatteredCategory, ScatteredKind, WriteAccess,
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

/// Buffer creation descriptor, typed by kind marker `K`.
///
/// Creating from it yields `Buffer<'d, K>`, so the kind proof
/// needs no runtime re-check. `K = AnyBufferKind` is the explicit
/// erased form, whose `kind` is the runtime [`BufferKindDesc`].
pub struct BufferDesc<'a, K: BufferKindMarker> {
    /// Optional debug label, applied to the backend buffer object
    /// (Vulkan debug-utils name, DX12 `SetName`, Metal `label`) so
    /// validation messages and GPU captures identify it.
    pub label: Option<&'a str>,
    /// Bytes.
    pub size: std::num::NonZeroU64,
    /// Kind fields for `K` (stride/placement for scattered,
    /// placement for broadcast); invalid combinations (CPU
    /// placement on a broadcast buffer, placement flag mixes)
    /// cannot be expressed.
    pub kind: K,
    /// Usage flags.
    pub usage: BufferUsage,
}

impl<K: BufferKindMarker> BufferDesc<'_, K> {
    /// Erase the kind proof, keeping every field.
    #[must_use]
    pub fn erase_kind(&self) -> BufferDesc<'_, AnyBufferKind> {
        BufferDesc {
            label: self.label,
            size: self.size,
            kind: AnyBufferKind(self.kind.erased()),
            usage: self.usage,
        }
    }
}

impl BufferDesc<'_, ScatteredKind> {
    /// Descriptor for `count` elements of `T`; size and element
    /// stride derive from `T`, so they cannot disagree. Set
    /// `label` on the returned descriptor if needed.
    ///
    /// # Errors
    /// Size overflows or the element stride is out of range.
    pub fn of<T: crate::buffer::StructuredBufferElement>(
        count: std::num::NonZeroU64,
        placement: MemoryPlacement,
        usage: BufferUsage,
    ) -> Result<Self> {
        let stride = u64::try_from(T::gpu_element_stride())
            .map_err(|e| NgpuError::Validation(e.to_string()))?;
        let size = count
            .get()
            .checked_mul(stride)
            .and_then(std::num::NonZeroU64::new)
            .ok_or_else(|| NgpuError::Validation("buffer size overflow".to_owned()))?;
        let element_stride = u32::try_from(T::gpu_element_stride())
            .ok()
            .and_then(std::num::NonZeroU32::new)
            .ok_or_else(|| NgpuError::Validation("element stride out of range".to_owned()))?;
        Ok(Self {
            label: None,
            size,
            kind: ScatteredKind {
                element_stride: Some(element_stride),
                placement,
            },
            usage,
        })
    }
}

impl BufferDesc<'_, BroadcastKind> {
    /// Descriptor for a broadcast (uniform) buffer holding one
    /// `T`; size derives from `T`. Set `label` on the returned
    /// descriptor if needed.
    ///
    /// # Errors
    /// The element stride is zero or out of range.
    pub fn of<T: crate::buffer::StructuredBufferElement>(
        placement: crate::types::BroadcastPlacement,
        usage: BufferUsage,
    ) -> Result<Self> {
        let size = std::num::NonZeroU64::new(
            u64::try_from(T::gpu_element_stride())
                .map_err(|e| NgpuError::Validation(e.to_string()))?,
        )
        .ok_or_else(|| NgpuError::Validation("element stride is zero".to_owned()))?;
        Ok(Self {
            label: None,
            size,
            kind: BroadcastKind { placement },
            usage,
        })
    }
}

/// Buffer creation with initial contents, typed by kind marker
/// `K` like [`BufferDesc`].
#[derive(Debug, Clone)]
pub struct BufferInitDesc<'a, K: BufferKindMarker> {
    /// Optional debug label, applied to the backend buffer object
    /// like [`BufferDesc::label`].
    pub label: Option<&'a str>,
    /// Initial contents (nonempty); size is the contents length.
    pub contents: &'a [u8],
    /// Kind fields for `K`.
    pub kind: K,
    /// Usage flags.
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
pub struct Buffer<'d, K: BufferKindMarker> {
    shared: Arc<BufferShared>,
    _marker: PhantomData<K>,
    _brand: Brand<'d>,
}

impl<K: BufferKindMarker> Clone for Buffer<'_, K> {
    fn clone(&self) -> Self {
        Self::from_shared(Arc::clone(&self.shared))
    }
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
    pub fn erase_kind(self) -> Buffer<'d, AnyBufferKind> {
        Buffer::from_shared(self.shared)
    }

    /// Re-type to marker `L` without a runtime check. Callers
    /// inside the API use this only where the kind was already
    /// established by the descriptor that created the buffer
    /// (pool checkout keyed on the erased kind descriptor).
    pub(in super::super) fn cast_kind<L: BufferKindMarker>(self) -> Buffer<'d, L> {
        Buffer::from_shared(self.shared)
    }
}

impl<K: BufferKindMarker> Buffer<'_, K> {
    pub(in super::super) fn create_with_policy(
        runtime: &Runtime,
        desc: &BufferDesc<'_, K>,
        policy: SlotPolicy,
    ) -> Result<Self> {
        Self::create_with(runtime, &desc.erase_kind(), None, policy)
    }

    /// Pool creation; `stamp` tracks recording/submission use.
    pub(in super::super) fn create_stamped(
        runtime: &Runtime,
        desc: &BufferDesc<'_, K>,
        policy: SlotPolicy,
        stamp: Arc<UseStamp>,
    ) -> Result<Self> {
        Self::create_with(runtime, &desc.erase_kind(), Some(stamp), policy)
    }

    fn create_with(
        runtime: &Runtime,
        desc: &BufferDesc<'_, AnyBufferKind>,
        stamp: Option<Arc<UseStamp>>,
        policy: SlotPolicy,
    ) -> Result<Self> {
        tracing::trace!(label = ?desc.label, size = desc.size.get(), "creating buffer");
        let backend = backend_of(runtime);
        // DX12 scattered buffers hold UAV+SRV descriptors in the
        // unified heap; every other category takes one slot.
        let scattered = desc.kind.0.kind() == BufferKind::Scattered;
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
                    desc.kind.0.kind(),
                    desc.kind.0.element_stride().map(std::num::NonZeroU32::get),
                    desc.kind.0.flags(desc.usage),
                )
            },
        )?;
        if let Some(label) = desc.label {
            backend.set_buffer_debug_name(handle, label);
        }
        let (uav, srv, cbv) = match desc.kind.0.kind() {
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
            kind: desc.kind.0,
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

    /// Guard marking this recording as using a pool-managed buffer.
    pub(in super::super) fn stamp_guard(&self) -> Option<StampGuard> {
        self.shared.stamp.as_ref().map(UseStamp::acquire)
    }

    pub(in super::super) fn keepalive(&self) -> super::super::encoder_impl::Keepalive {
        Arc::clone(&self.shared) as super::super::encoder_impl::Keepalive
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
    /// Runtime kind of this buffer.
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
    pub fn bindless_id(
        &self,
        access: ResourceAccess,
    ) -> Option<BindlessId<'d, AnyCategory, AnyAccess>> {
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
        index.map(|index| {
            BindlessId::issue(
                &self.shared.owned.runtime,
                category,
                access,
                index,
                Some(BarrierResource::Buffer(self.raw())),
            )
        })
    }
}

impl<'d> Buffer<'d, ScatteredKind> {
    /// Prove scattered kind once; `None` for broadcast buffers.
    #[must_use]
    pub fn try_from_erased(buffer: Buffer<'d, AnyBufferKind>) -> Option<Self> {
        (buffer.kind() == BufferKind::Scattered).then(|| Buffer::from_shared(buffer.shared))
    }
}

impl<'d> Buffer<'d, BroadcastKind> {
    /// Prove broadcast kind once; `None` for scattered buffers.
    #[must_use]
    pub fn try_from_erased(buffer: Buffer<'d, AnyBufferKind>) -> Option<Self> {
        (buffer.kind() == BufferKind::Broadcast).then(|| Buffer::from_shared(buffer.shared))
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
