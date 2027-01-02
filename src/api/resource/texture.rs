use super::super::brand::{Brand, ExternalTextureCap};
use super::super::error::Result;
use super::common::{BindlessId, FrameBindlessId, Owned, backend_of};
use super::kind::{
    AnyAccess, AnyCategory, AnyTextureKind, DirectInterpolatedKind, DirectKind, InterpolatedKind,
    ReadAccess, ReadWriteAccess, StorageImageCategory, TextureCategory, TextureKindMarker,
    WriteAccess,
};
use crate::backend::{BarrierResource, GpuBackend, TextureExtent, TextureRegion};
use crate::error::NgpuError;
use crate::handles::TextureHandle;
use crate::runtime::{Runtime, SlotPolicy};
use crate::types::{
    Extent2D, ExternalTextureDesc, MipLevels, ResourceAccess, ResourceCategory, TextureFlags,
    TextureFormat, TextureKind,
};
use crate::use_stamp::{StampGuard, UseStamp};
use std::marker::PhantomData;
use std::sync::Arc;

/// Texture creation descriptor, typed by kind marker `K`:
/// creating from it yields `Texture<'d, K>`. `K = AnyTextureKind`
/// is the explicit erased form, whose `kind` is the runtime
/// [`TextureKindDesc`](crate::api::resource::TextureKindDesc).
pub struct TextureDesc<'a, K: TextureKindMarker> {
    /// Optional label.
    pub label: Option<&'a str>,
    /// Base-level extent.
    pub extent: Extent2D,
    /// Kind fields for `K`, with its format subset: storage kinds
    /// cannot carry an sRGB format, which has no typed
    /// UAV/storage view.
    pub kind: K,
    /// Usage flags.
    pub flags: TextureFlags,
    /// Mip level count.
    pub mip_levels: MipLevels,
}

impl<K: TextureKindMarker> TextureDesc<'_, K> {
    /// Erase the kind proof, keeping every field.
    #[must_use]
    pub fn erase_kind(&self) -> TextureDesc<'_, AnyTextureKind> {
        TextureDesc {
            label: self.label,
            extent: self.extent,
            kind: AnyTextureKind(self.kind.erased()),
            flags: self.flags,
            mip_levels: self.mip_levels,
        }
    }
}

/// Tightly packed texture rectangle (no row padding), in `mip_level` dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDataLayout {
    /// Target mip level (0 is largest).
    pub mip_level: u32,
    /// Rectangle x offset.
    pub x: u32,
    /// Rectangle y offset.
    pub y: u32,
    /// Rectangle width.
    pub width: u32,
    /// Rectangle height.
    pub height: u32,
}

struct TextureSlots {
    /// Storage (UAV) slots by mip level; empty if sampled-only.
    storage: Vec<u32>,
    /// Sampled (SRV) slot covering all mip levels.
    sampled: Option<u32>,
}

impl TextureSlots {
    fn query(
        backend: &dyn GpuBackend,
        handle: TextureHandle,
        kind: TextureKind,
        mip_levels: u32,
    ) -> Self {
        let has_storage = matches!(kind, TextureKind::Direct | TextureKind::DirectInterpolated);
        let storage = if has_storage {
            (0..mip_levels)
                .map_while(|mip_level| backend.texture_bindless_index(handle, mip_level))
                .collect()
        } else {
            Vec::new()
        };
        let sampled = match kind {
            TextureKind::Interpolated => backend.texture_bindless_index(handle, 0),
            TextureKind::DirectInterpolated => backend.texture_bindless_sampled_index(handle),
            TextureKind::Direct => None,
        };
        Self { storage, sampled }
    }
}

impl From<&TextureDataLayout> for TextureRegion {
    fn from(layout: &TextureDataLayout) -> Self {
        Self {
            mip_level: layout.mip_level,
            x: layout.x,
            y: layout.y,
            width: layout.width,
            height: layout.height,
        }
    }
}

struct TextureShared {
    owned: Owned<TextureHandle>,
    width: u32,
    height: u32,
    mip_levels: u32,
    format: TextureFormat,
    kind: TextureKind,
    flags: TextureFlags,
    slots: TextureSlots,
    /// Owner of a borrowed texture (render target/surface), kept alive.
    _parent: Option<super::super::encoder_impl::Keepalive>,
    /// Reuse-tracking use record, pool-managed textures only.
    stamp: Option<Arc<UseStamp>>,
}

/// GPU texture; clones share one resource. `K` proves the kind:
/// only legal `bindless_id` forms exist on typed textures.
pub struct Texture<'d, K: TextureKindMarker> {
    shared: Arc<TextureShared>,
    _marker: PhantomData<K>,
    _brand: Brand<'d>,
}

impl<K: TextureKindMarker> Clone for Texture<'_, K> {
    fn clone(&self) -> Self {
        Self::from_shared(Arc::clone(&self.shared))
    }
}

impl<'d, K: TextureKindMarker> Texture<'d, K> {
    const fn from_shared(shared: Arc<TextureShared>) -> Self {
        Self {
            shared,
            _marker: PhantomData,
            _brand: Brand::new(),
        }
    }

    /// Erase kind proof for heterogeneous collections, keeping
    /// the device brand.
    #[must_use]
    pub fn erase_kind(self) -> Texture<'d, AnyTextureKind> {
        Texture::from_shared(self.shared)
    }

    /// Re-type to marker `L` without a runtime check; see
    /// `Buffer::cast_kind` for the contract.
    pub(in super::super) fn cast_kind<L: TextureKindMarker>(self) -> Texture<'d, L> {
        Texture::from_shared(self.shared)
    }
}

impl<'d, K: TextureKindMarker> Texture<'d, K> {
    pub(in super::super) fn create_with_policy(
        runtime: &Runtime,
        desc: &TextureDesc<'_, K>,
        policy: SlotPolicy,
    ) -> Result<Self> {
        Self::create_with(runtime, &desc.erase_kind(), None, policy)
    }

    /// Pool creation; `stamp` tracks recording/submission use.
    pub(in super::super) fn create_stamped(
        runtime: &Runtime,
        desc: &TextureDesc<'_, K>,
        policy: SlotPolicy,
        stamp: Arc<UseStamp>,
    ) -> Result<Self> {
        Self::create_with(runtime, &desc.erase_kind(), Some(stamp), policy)
    }

    fn create_with(
        runtime: &Runtime,
        desc: &TextureDesc<'_, AnyTextureKind>,
        stamp: Option<Arc<UseStamp>>,
        policy: SlotPolicy,
    ) -> Result<Self> {
        // sRGB storage textures cannot be expressed: storage kinds
        // carry StorageFormat, which excludes sRGB (no typed UAV view
        // on any backend). The surface compute-scratch texture is
        // created inside the backends and exposed via `borrowed`.
        let full_chain = crate::texture::full_mip_chain_len(
            desc.extent.width().get(),
            desc.extent.height().get(),
        );
        let mip_levels = match desc.mip_levels {
            MipLevels::Full => full_chain,
            MipLevels::Count(count) => count.get(),
        };
        if mip_levels > full_chain {
            return Err(NgpuError::Validation(format!(
                "mip_levels {mip_levels} exceeds the full chain of {full_chain} for {}x{}",
                desc.extent.width().get(),
                desc.extent.height().get()
            )));
        }
        tracing::trace!(label = ?desc.label, mip_levels, "creating texture");
        let backend = backend_of(runtime);
        let extent = TextureExtent {
            width: desc.extent.width().get(),
            height: desc.extent.height().get(),
            mip_levels,
        };
        // Storage slots are per mip; the sampled slot covers all
        // mips. DX12 counts both in the unified heap.
        let (storage_slots, sampled_slots) = match desc.kind.0.kind() {
            TextureKind::Interpolated => (0, 1),
            TextureKind::Direct => (mip_levels, 0),
            TextureKind::DirectInterpolated => (mip_levels, 1),
        };
        let pooled = stamp.is_some();
        let handle = runtime.create_with_slot_policy(
            policy,
            |category| match category {
                crate::error::SlotCategory::StorageImage => storage_slots.max(1),
                crate::error::SlotCategory::CbvSrvUav => (storage_slots + sampled_slots).max(1),
                _ => 1,
            },
            || {
                if pooled {
                    backend.create_texture_pooled(
                        runtime.inner.handle,
                        extent,
                        desc.kind.0.format(),
                        desc.kind.0.kind(),
                        desc.flags,
                    )
                } else {
                    backend.create_texture(
                        runtime.inner.handle,
                        extent,
                        desc.kind.0.format(),
                        desc.kind.0.kind(),
                        desc.flags,
                    )
                }
            },
        )?;
        if let Some(label) = desc.label {
            backend.set_texture_debug_name(handle, label);
        }
        let slots = TextureSlots::query(&**backend, handle, desc.kind.0.kind(), mip_levels);
        Ok(Self::from_shared(Arc::new(TextureShared {
            owned: Owned::new(
                runtime,
                handle,
                |backend, handle| backend.destroy_texture(handle),
                Some(BarrierResource::Texture(handle)),
            ),
            width: desc.extent.width().get(),
            height: desc.extent.height().get(),
            mip_levels,
            format: desc.kind.0.format(),
            kind: desc.kind.0.kind(),
            flags: desc.flags,
            slots,
            _parent: None,
            stamp,
        })))
    }

    /// Import an external image as sampled textures, one per plane.
    /// Each releases only the import reference; source lifetime stays
    /// with the caller.
    pub(in super::super) fn import_planes_with_policy<const PLANES: usize>(
        runtime: &Runtime,
        // Capability proven by the token; no feature check here.
        _cap: ExternalTextureCap<'d>,
        desc: &ExternalTextureDesc<'_, PLANES>,
        policy: SlotPolicy,
    ) -> Result<[Texture<'d, InterpolatedKind>; PLANES]> {
        // The plane count is a const generic; only the portable
        // upper bound remains a runtime check, because PLANES is
        // caller-chosen.
        if PLANES == 0 || PLANES > crate::video::MAX_PLANES {
            return Err(NgpuError::Validation(format!(
                "external texture needs 1..={} planes, got {PLANES}",
                crate::video::MAX_PLANES
            )));
        }
        let planes = u32::try_from(PLANES).unwrap_or(u32::MAX);
        let handles = runtime.create_with_slot_policy(
            policy,
            |_| planes.max(1),
            || backend_of(runtime).import_external_texture(runtime.inner.handle, &desc.as_import()),
        )?;
        let owned = |handle: TextureHandle| {
            Owned::new(
                runtime,
                handle,
                |backend, handle| backend.destroy_texture(handle),
                Some(BarrierResource::Texture(handle)),
            )
        };
        if handles.len() != PLANES {
            for handle in handles {
                drop(owned(handle));
            }
            return Err(NgpuError::Validation(
                "backend returned a plane count different from the descriptor".to_owned(),
            ));
        }
        let backend = backend_of(runtime);
        let textures: Vec<Texture<'d, InterpolatedKind>> = handles
            .into_iter()
            .zip(desc.planes)
            .map(|(handle, plane)| {
                Texture::from_shared(Arc::new(TextureShared {
                    owned: owned(handle),
                    width: plane.width.get(),
                    height: plane.height.get(),
                    mip_levels: 1,
                    format: plane.format,
                    kind: TextureKind::Interpolated,
                    flags: TextureFlags::empty(),
                    slots: TextureSlots::query(&**backend, handle, TextureKind::Interpolated, 1),
                    _parent: None,
                    stamp: None,
                }))
            })
            .collect();
        // Length was checked against PLANES above.
        let textures: [Texture<'d, InterpolatedKind>; PLANES] =
            textures.try_into().map_err(|_| {
                NgpuError::Validation(
                    "backend returned a plane count different from the descriptor".to_owned(),
                )
            })?;
        Ok(textures)
    }

    /// Non-owning texture (swapchain/render-target color); drop does not
    /// destroy it, and `parent` keeps the owner alive.
    #[cfg(feature = "graphics")]
    pub(in super::super) fn borrowed(
        runtime: &Runtime,
        handle: TextureHandle,
        extent_format: (u32, u32, TextureFormat),
        (kind, flags): (TextureKind, TextureFlags),
        parent: Option<super::super::encoder_impl::Keepalive>,
    ) -> Texture<'d, AnyTextureKind> {
        Self::borrowed_kind(runtime, handle, extent_format, (kind, flags), parent)
    }

    /// Non-owning Direct texture (surface compute-scratch image):
    /// the kind is fixed here, so the `DirectKind` proof needs no
    /// runtime re-check at the call site.
    #[cfg(feature = "graphics")]
    pub(in super::super) fn borrowed_direct(
        runtime: &Runtime,
        handle: TextureHandle,
        extent_format: (u32, u32, TextureFormat),
        parent: Option<super::super::encoder_impl::Keepalive>,
    ) -> Texture<'d, DirectKind> {
        Self::borrowed_kind(
            runtime,
            handle,
            extent_format,
            (TextureKind::Direct, TextureFlags::empty()),
            parent,
        )
    }

    #[cfg(feature = "graphics")]
    fn borrowed_kind<L: TextureKindMarker>(
        runtime: &Runtime,
        handle: TextureHandle,
        (width, height, format): (u32, u32, TextureFormat),
        (kind, flags): (TextureKind, TextureFlags),
        parent: Option<super::super::encoder_impl::Keepalive>,
    ) -> Texture<'d, L> {
        let backend = backend_of(runtime);
        let slots = TextureSlots::query(&**backend, handle, kind, 1);
        Texture::from_shared(Arc::new(TextureShared {
            owned: Owned::new(runtime, handle, |_backend, _handle| {}, None),
            width,
            height,
            mip_levels: 1,
            format,
            kind,
            flags,
            slots,
            _parent: parent,
            stamp: None,
        }))
    }
}

impl<'d, K: TextureKindMarker> Texture<'d, K> {
    pub(in super::super) fn raw(&self) -> TextureHandle {
        self.shared.owned.handle
    }

    /// Guard marking this recording as using a pool-managed texture.
    pub(in super::super) fn stamp_guard(&self) -> Option<StampGuard> {
        self.shared.stamp.as_ref().map(UseStamp::acquire)
    }

    pub(in super::super) fn keepalive(&self) -> super::super::encoder_impl::Keepalive {
        Arc::clone(&self.shared) as super::super::encoder_impl::Keepalive
    }

    pub(in super::super) fn check_region(&self, region: &TextureDataLayout) -> Result<()> {
        let (level_width, level_height) = self.mip_extent(region.mip_level).ok_or_else(|| {
            NgpuError::Validation(format!(
                "mip_level {} is out of range for {} mip levels",
                region.mip_level, self.shared.mip_levels
            ))
        })?;
        let fits = |origin: u32, extent: u32, limit: u32| {
            origin.checked_add(extent).is_some_and(|end| end <= limit)
        };
        if region.width == 0
            || region.height == 0
            || !fits(region.x, region.width, level_width)
            || !fits(region.y, region.height, level_height)
        {
            return Err(NgpuError::Validation(format!(
                "texture region {region:?} is empty or exceeds {level_width}x{level_height} at mip {}",
                region.mip_level
            )));
        }
        Ok(())
    }

    pub(in super::super) fn region_bytes(&self, region: &TextureDataLayout) -> u64 {
        u64::from(region.width)
            * u64::from(region.height)
            * u64::from(self.shared.format.bytes_per_pixel())
    }

    #[must_use]
    /// Base-level width.
    pub fn width(&self) -> u32 {
        self.shared.width
    }

    #[must_use]
    /// Base-level height.
    pub fn height(&self) -> u32 {
        self.shared.height
    }

    #[must_use]
    /// Mip level count.
    pub fn mip_levels(&self) -> u32 {
        self.shared.mip_levels
    }

    /// Dimensions of `mip_level`; `None` if the level does not exist.
    #[must_use]
    pub fn mip_extent(&self, mip_level: u32) -> Option<(u32, u32)> {
        (mip_level < self.shared.mip_levels).then(|| {
            (
                (self.shared.width >> mip_level).max(1),
                (self.shared.height >> mip_level).max(1),
            )
        })
    }

    #[must_use]
    /// Runtime format of this texture.
    pub fn format(&self) -> TextureFormat {
        self.shared.format
    }

    #[must_use]
    /// Runtime kind of this texture.
    pub fn kind(&self) -> TextureKind {
        self.shared.kind
    }

    /// Creation flags.
    #[must_use]
    pub fn flags(&self) -> TextureFlags {
        self.shared.flags
    }

    /// Bindless id for `access` at `mip_level`; `None` if invalid.
    ///
    /// `Interpolated` is read-only, `Direct` write-only; for
    /// `DirectInterpolated`, `Read` is sampler SRV, `Write`/`ReadWrite` UAV.
    /// SRV covers all mips (ignores `mip_level`); UAV is per-level.
    #[must_use]
    pub fn bindless_id(
        &self,
        access: ResourceAccess,
        mip_level: u32,
    ) -> Option<BindlessId<'d, AnyCategory, AnyAccess>> {
        self.bindless_id_frame(access, mip_level)
    }

    /// [`Self::bindless_id`] carrying frame borrow `'f` (surface
    /// images): the id can only be recorded into an encoder with
    /// the same frame borrow, whose buffer must submit before the
    /// frame presents. No lease or expiry check remains.
    pub(in super::super) fn bindless_id_frame<'f>(
        &self,
        access: ResourceAccess,
        mip_level: u32,
    ) -> Option<FrameBindlessId<'d, 'f, AnyCategory, AnyAccess>> {
        let storage = || {
            usize::try_from(mip_level)
                .ok()
                .and_then(|level| self.shared.slots.storage.get(level).copied())
        };
        // Category follows the returned descriptor, not the texture kind:
        // sampled SRV is Texture, storage UAV is StorageImage.
        let (category, index) = match (self.shared.kind, access) {
            (TextureKind::Interpolated, ResourceAccess::Write | ResourceAccess::ReadWrite)
            | (TextureKind::Direct, ResourceAccess::Read) => return None,
            (TextureKind::Interpolated | TextureKind::DirectInterpolated, ResourceAccess::Read) => {
                (ResourceCategory::Texture, self.shared.slots.sampled)
            }
            (
                TextureKind::Direct | TextureKind::DirectInterpolated,
                ResourceAccess::Write | ResourceAccess::ReadWrite,
            ) => (ResourceCategory::StorageImage, storage()),
        };
        index.map(|index| {
            FrameBindlessId::issue(
                &self.shared.owned.runtime,
                category,
                access,
                index,
                Some(BarrierResource::Texture(self.raw())),
            )
        })
    }
}

impl<'d> Texture<'d, InterpolatedKind> {
    /// Prove interpolated kind once.
    #[must_use]
    pub fn try_from_erased(texture: Texture<'d, AnyTextureKind>) -> Option<Self> {
        (texture.kind() == TextureKind::Interpolated).then(|| Texture::from_shared(texture.shared))
    }

    /// Sampled SRV id covering all mips. `None` only for an
    /// unassigned slot. No write form exists.
    #[must_use]
    pub fn read_id(&self) -> Option<BindlessId<'d, TextureCategory, ReadAccess>> {
        self.bindless_id(ResourceAccess::Read, 0)
            .map(super::common::BindlessId::retype)
    }
}

impl<'d> Texture<'d, DirectKind> {
    /// Prove direct kind once.
    #[must_use]
    pub fn try_from_erased(texture: Texture<'d, AnyTextureKind>) -> Option<Self> {
        (texture.kind() == TextureKind::Direct).then(|| Texture::from_shared(texture.shared))
    }

    /// Storage UAV id for `mip_level`; `None` only for an
    /// out-of-range level or unassigned slot.
    #[must_use]
    pub fn write_id(
        &self,
        mip_level: u32,
    ) -> Option<BindlessId<'d, StorageImageCategory, WriteAccess>> {
        self.bindless_id(ResourceAccess::Write, mip_level)
            .map(super::common::BindlessId::retype)
    }

    /// Storage UAV read-write id for `mip_level`.
    #[must_use]
    pub fn read_write_id(
        &self,
        mip_level: u32,
    ) -> Option<BindlessId<'d, StorageImageCategory, ReadWriteAccess>> {
        self.bindless_id(ResourceAccess::ReadWrite, mip_level)
            .map(super::common::BindlessId::retype)
    }
}

impl<'d> Texture<'d, DirectInterpolatedKind> {
    /// Prove direct+interpolated kind once.
    #[must_use]
    pub fn try_from_erased(texture: Texture<'d, AnyTextureKind>) -> Option<Self> {
        (texture.kind() == TextureKind::DirectInterpolated)
            .then(|| Texture::from_shared(texture.shared))
    }

    /// Sampled SRV id covering all mips.
    #[must_use]
    pub fn read_id(&self) -> Option<BindlessId<'d, TextureCategory, ReadAccess>> {
        self.bindless_id(ResourceAccess::Read, 0)
            .map(super::common::BindlessId::retype)
    }

    /// Storage UAV id for `mip_level`.
    #[must_use]
    pub fn write_id(
        &self,
        mip_level: u32,
    ) -> Option<BindlessId<'d, StorageImageCategory, WriteAccess>> {
        self.bindless_id(ResourceAccess::Write, mip_level)
            .map(super::common::BindlessId::retype)
    }

    /// Storage UAV read-write id for `mip_level`.
    #[must_use]
    pub fn read_write_id(
        &self,
        mip_level: u32,
    ) -> Option<BindlessId<'d, StorageImageCategory, ReadWriteAccess>> {
        self.bindless_id(ResourceAccess::ReadWrite, mip_level)
            .map(super::common::BindlessId::retype)
    }
}
