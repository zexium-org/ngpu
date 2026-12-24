//! Reference-counted GPU resources; backend resource destroyed at last reference.

use super::Result;
use crate::backend::{BarrierResource, GpuBackend, SharedBackend, TextureExtent, TextureRegion};
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::runtime::RuntimeFeatures;
use crate::sync::RwLockExt;
use crate::types::{
    BufferFlags, BufferKind, ExternalTextureDesc, ResourceAccess, ResourceCategory, TextureFlags,
    TextureFormat, TextureKind,
};
use crate::use_stamp::{StampGuard, UseStamp};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock, RwLockReadGuard};

pub fn backend_of(runtime: &Runtime) -> &SharedBackend {
    &runtime.inner.backend
}

pub(super) fn check_same_runtime(expected: &Runtime, actual: &Runtime, what: &str) -> Result<()> {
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
/// [`CommandEncoder::finish`](super::CommandEncoder::finish)); submit
/// revalidates expiry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindlessId {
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
}

impl BindlessId {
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

    /// Validate device, slot category, and lease generation.
    ///
    /// `expected` `None` skips only category validation. Returns the lease so the
    /// recording can hold it until submission.
    pub(super) fn validate(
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
pub(super) struct TextureLease {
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
    pub(super) fn new() -> Arc<Self> {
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
    pub(super) fn invalidate(&self) {
        *self.valid.write_unpoisoned() = false;
        // Advance generation to expire all issued ids, even if the slot is reused.
        self.generation.fetch_add(1, Ordering::AcqRel);
    }

    pub(super) fn is_valid(&self) -> bool {
        *self.valid.read_unpoisoned()
    }

    pub(super) fn check(&self) -> Result<()> {
        if self.is_valid() {
            Ok(())
        } else {
            Err(Self::expired())
        }
    }

    pub(super) fn lock_valid(&self) -> Result<RwLockReadGuard<'_, bool>> {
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
struct Owned {
    runtime: Runtime,
    handle: u64,
    destroy: fn(&dyn GpuBackend, u64),
    /// `Some` for owning buffers/textures: forgotten from trackers at
    /// destroy-request time so a reused handle inherits no stale usage.
    ///
    /// `None` for borrowed textures (owner retires them; forgetting on a
    /// borrowed clone's drop would skip a needed barrier) and samplers.
    barrier: Option<BarrierResource>,
}

impl Owned {
    fn check_runtime(&self, runtime: &Runtime, what: &str) -> Result<()> {
        check_same_runtime(runtime, &self.runtime, what)
    }

    fn new(
        runtime: &Runtime,
        handle: u64,
        destroy: fn(&dyn GpuBackend, u64),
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

impl Drop for Owned {
    fn drop(&mut self) {
        if let Some(resource) = self.barrier {
            self.runtime.forget_barrier_resource(resource);
        }
        (self.destroy)(&*self.runtime.inner.backend, self.handle);
    }
}

#[derive(Debug, Clone)]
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
    pub(super) fn create(runtime: &Runtime, desc: &BufferDesc<'_>) -> Result<Self> {
        if desc.size == 0 {
            return Err(NgpuError::Validation(
                "buffer size must be non-zero".to_owned(),
            ));
        }
        tracing::trace!(label = ?desc.label, size = desc.size, "creating buffer");
        let backend = backend_of(runtime);
        let handle = backend
            .create_buffer(
                runtime.inner.handle,
                desc.size,
                desc.kind,
                desc.element_stride,
                desc.flags,
            )
            .map_err(crate::error::NgpuError::from_backend)?;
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

    pub(super) fn raw(&self) -> u64 {
        self.shared.owned.handle
    }

    pub(super) fn check_runtime(&self, runtime: &Runtime) -> Result<()> {
        self.shared.owned.check_runtime(runtime, "buffer")
    }

    pub(super) fn keepalive(&self) -> super::encoder::Keepalive {
        Arc::clone(&self.shared) as super::encoder::Keepalive
    }

    pub(super) fn check_range(&self, offset: u64, len: u64) -> Result<()> {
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

#[derive(Debug, Clone)]
pub struct TextureDesc<'a> {
    pub label: Option<&'a str>,
    /// Width in pixels (nonzero).
    pub width: u32,
    /// Height in pixels (nonzero).
    pub height: u32,
    /// sRGB formats are sampled/render only: combining one with a storage
    /// kind (`Direct`/`DirectInterpolated`) is a validation error, since
    /// sRGB has no typed UAV/storage view.
    pub format: TextureFormat,
    pub kind: TextureKind,
    pub flags: TextureFlags,
    /// Mip levels; 0 means full chain to 1x1. Above the full count is invalid.
    pub mip_levels: u32,
}

/// Tightly packed texture rectangle (no row padding), in `mip_level` dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDataLayout {
    /// Target mip level (0 is largest).
    pub mip_level: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

struct TextureSlots {
    /// Storage (UAV) slots by mip level; empty if sampled-only.
    storage: Vec<u32>,
    /// Sampled (SRV) slot covering all mip levels.
    sampled: Option<u32>,
}

impl TextureSlots {
    fn query(backend: &dyn GpuBackend, handle: u64, kind: TextureKind, mip_levels: u32) -> Self {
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
    owned: Owned,
    width: u32,
    height: u32,
    mip_levels: u32,
    format: TextureFormat,
    kind: TextureKind,
    flags: TextureFlags,
    slots: TextureSlots,
    /// Owner of a borrowed texture (render target/surface), kept alive.
    _parent: Option<super::encoder::Keepalive>,
    /// Expirable lifetime, surface images only.
    lease: Option<Arc<TextureLease>>,
    /// Reuse-tracking use record, pool-managed textures only.
    stamp: Option<Arc<UseStamp>>,
}

/// GPU texture; clones share one resource.
#[derive(Clone)]
pub struct Texture {
    shared: Arc<TextureShared>,
}

impl Texture {
    pub(super) fn create(runtime: &Runtime, desc: &TextureDesc<'_>) -> Result<Self> {
        Self::create_with(runtime, desc, None)
    }

    /// Pool creation; `stamp` tracks recording/submission use.
    pub(super) fn create_stamped(
        runtime: &Runtime,
        desc: &TextureDesc<'_>,
        stamp: Arc<UseStamp>,
    ) -> Result<Self> {
        Self::create_with(runtime, desc, Some(stamp))
    }

    fn create_with(
        runtime: &Runtime,
        desc: &TextureDesc<'_>,
        stamp: Option<Arc<UseStamp>>,
    ) -> Result<Self> {
        // sRGB formats have no typed UAV/storage view: DX12 creating one
        // (R8G8B8A8_UNORM_SRGB) is a debug-layer error that removes the
        // device, and Vulkan/Metal storage images likewise cannot carry
        // sRGB encoding. Reject on every backend before any native call.
        // The surface compute-scratch texture is created inside the
        // backends (and exposed via `borrowed`), so it never passes here.
        if desc.format.is_srgb()
            && matches!(
                desc.kind,
                TextureKind::Direct | TextureKind::DirectInterpolated
            )
        {
            return Err(NgpuError::Validation(format!(
                "sRGB texture format {:?} cannot be used with {:?} (storage/UAV): \
                 sRGB formats have no typed storage view; use the non-sRGB UNORM \
                 format for storage and convert in the shader, or Interpolated \
                 for sampled sRGB",
                desc.format, desc.kind
            )));
        }
        if desc.width == 0 || desc.height == 0 {
            return Err(NgpuError::Validation(
                "texture extent must be non-zero".to_owned(),
            ));
        }
        let full_chain = crate::texture::full_mip_chain_len(desc.width, desc.height);
        let mip_levels = if desc.mip_levels == 0 {
            full_chain
        } else {
            desc.mip_levels
        };
        if mip_levels > full_chain {
            return Err(NgpuError::Validation(format!(
                "mip_levels {mip_levels} exceeds the full chain of {full_chain} for {}x{}",
                desc.width, desc.height
            )));
        }
        tracing::trace!(label = ?desc.label, mip_levels, "creating texture");
        let backend = backend_of(runtime);
        let extent = TextureExtent {
            width: desc.width,
            height: desc.height,
            mip_levels,
        };
        let created = if stamp.is_some() {
            backend.create_texture_pooled(
                runtime.inner.handle,
                extent,
                desc.format,
                desc.kind,
                desc.flags,
            )
        } else {
            backend.create_texture(
                runtime.inner.handle,
                extent,
                desc.format,
                desc.kind,
                desc.flags,
            )
        };
        let handle = created.map_err(crate::error::NgpuError::from_backend)?;
        if let Some(label) = desc.label {
            backend.set_texture_debug_name(handle, label);
        }
        let slots = TextureSlots::query(&**backend, handle, desc.kind, mip_levels);
        Ok(Self {
            shared: Arc::new(TextureShared {
                owned: Owned::new(
                    runtime,
                    handle,
                    |backend, handle| backend.destroy_texture(handle),
                    Some(BarrierResource::Texture(handle)),
                ),
                width: desc.width,
                height: desc.height,
                mip_levels,
                format: desc.format,
                kind: desc.kind,
                flags: desc.flags,
                slots,
                _parent: None,
                lease: None,
                stamp,
            }),
        })
    }

    /// Import an external image as sampled textures, one per plane.
    /// Each releases only the import reference; source lifetime stays
    /// with the caller.
    pub(super) fn import_planes(
        runtime: &Runtime,
        desc: &ExternalTextureDesc<'_>,
    ) -> Result<Vec<Self>> {
        if !runtime
            .capabilities()
            .features
            .contains(RuntimeFeatures::EXTERNAL_TEXTURE)
        {
            return Err(NgpuError::Validation(
                "external texture import requires RuntimeFeatures::EXTERNAL_TEXTURE".to_owned(),
            ));
        }
        if desc.planes.is_empty()
            || desc.planes.len() > crate::video::MAX_PLANES
            || desc.planes.iter().any(|p| p.width == 0 || p.height == 0)
        {
            return Err(NgpuError::Validation(format!(
                "external texture needs 1..={} non-empty planes",
                crate::video::MAX_PLANES
            )));
        }
        let handles = backend_of(runtime)
            .import_external_texture(runtime.inner.handle, desc)
            .map_err(NgpuError::from_backend)?;
        let owned = |handle: u64| {
            Owned::new(
                runtime,
                handle,
                |backend, handle| backend.destroy_texture(handle),
                Some(BarrierResource::Texture(handle)),
            )
        };
        if handles.len() != desc.planes.len() {
            for handle in handles {
                drop(owned(handle));
            }
            return Err(NgpuError::Validation(
                "backend returned a plane count different from the descriptor".to_owned(),
            ));
        }
        let backend = backend_of(runtime);
        Ok(handles
            .into_iter()
            .zip(desc.planes)
            .map(|(handle, plane)| Self {
                shared: Arc::new(TextureShared {
                    owned: owned(handle),
                    width: plane.width,
                    height: plane.height,
                    mip_levels: 1,
                    format: plane.format,
                    kind: TextureKind::Interpolated,
                    flags: TextureFlags::empty(),
                    slots: TextureSlots::query(&**backend, handle, TextureKind::Interpolated, 1),
                    _parent: None,
                    lease: None,
                    stamp: None,
                }),
            })
            .collect())
    }

    /// Non-owning texture (swapchain/render-target color); drop does not
    /// destroy it, and `parent` keeps the owner alive.
    #[cfg(feature = "graphics")]
    pub(super) fn borrowed(
        runtime: &Runtime,
        handle: u64,
        (width, height, format): (u32, u32, TextureFormat),
        (kind, flags): (TextureKind, TextureFlags),
        parent: Option<super::encoder::Keepalive>,
        lease: Option<Arc<TextureLease>>,
    ) -> Self {
        let backend = backend_of(runtime);
        let slots = TextureSlots::query(&**backend, handle, kind, 1);
        Self {
            shared: Arc::new(TextureShared {
                owned: Owned::new(runtime, handle, |_backend, _handle| {}, None),
                width,
                height,
                mip_levels: 1,
                format,
                kind,
                flags,
                slots,
                _parent: parent,
                lease,
                stamp: None,
            }),
        }
    }

    pub(super) fn raw(&self) -> u64 {
        self.shared.owned.handle
    }

    pub(super) fn check_runtime(&self, runtime: &Runtime) -> Result<()> {
        self.shared.owned.check_runtime(runtime, "texture")?;
        self.shared
            .lease
            .as_ref()
            .map_or_else(|| Ok(()), |lease| lease.check())
    }

    pub(super) fn lease(&self) -> Option<Arc<TextureLease>> {
        self.shared.lease.clone()
    }

    /// Guard marking this recording as using a pool-managed texture.
    pub(super) fn stamp_guard(&self) -> Option<StampGuard> {
        self.shared.stamp.as_ref().map(UseStamp::acquire)
    }

    pub(super) fn lock_lease(&self) -> Result<Option<RwLockReadGuard<'_, bool>>> {
        self.shared
            .lease
            .as_ref()
            .map_or_else(|| Ok(None), |lease| lease.lock_valid().map(Some))
    }

    pub(super) fn keepalive(&self) -> super::encoder::Keepalive {
        Arc::clone(&self.shared) as super::encoder::Keepalive
    }

    pub(super) fn check_region(&self, region: &TextureDataLayout) -> Result<()> {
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

    pub(super) fn region_bytes(&self, region: &TextureDataLayout) -> u64 {
        u64::from(region.width)
            * u64::from(region.height)
            * u64::from(self.shared.format.bytes_per_pixel())
    }

    #[must_use]
    pub fn width(&self) -> u32 {
        self.shared.width
    }

    #[must_use]
    pub fn height(&self) -> u32 {
        self.shared.height
    }

    #[must_use]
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
    pub fn format(&self) -> TextureFormat {
        self.shared.format
    }

    #[must_use]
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
    pub fn bindless_id(&self, access: ResourceAccess, mip_level: u32) -> Option<BindlessId> {
        if self
            .shared
            .lease
            .as_ref()
            .is_some_and(|lease| !lease.is_valid())
        {
            return None;
        }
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
        index.and_then(|index| {
            BindlessId::issue(
                &self.shared.owned.runtime,
                category,
                access,
                index,
                self.shared.lease.as_ref(),
                Some(BarrierResource::Texture(self.raw())),
            )
        })
    }
}

#[derive(Debug, Clone, Copy)]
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
    pub(super) fn create(runtime: &Runtime, desc: &crate::types::SamplerDesc) -> Result<Self> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::Device;

    const THREADS: usize = 8;
    const BUFFERS_PER_THREAD: usize = 100;

    fn desc() -> BufferDesc<'static> {
        BufferDesc {
            label: None,
            size: 256,
            kind: BufferKind::Scattered,
            element_stride: Some(4),
            flags: BufferFlags::empty(),
        }
    }

    fn texture_desc(format: TextureFormat, kind: TextureKind) -> TextureDesc<'static> {
        TextureDesc {
            label: None,
            width: 4,
            height: 4,
            format,
            kind,
            flags: TextureFlags::empty(),
            mip_levels: 1,
        }
    }

    /// sRGB + storage kind is rejected before the backend sees it (a typed
    /// sRGB UAV removes the DX12 device); sampled sRGB and storage UNORM
    /// stay legal.
    #[test]
    fn srgb_storage_texture_is_a_validation_error() -> Result<()> {
        let runtime = (*crate::test_support::mock_runtime()).clone();
        let (device, _queue) = Device::new(runtime.clone())?;
        let mut kept = Vec::new();
        for format in [TextureFormat::Rgba8UnormSrgb, TextureFormat::Bgra8UnormSrgb] {
            for kind in [TextureKind::Direct, TextureKind::DirectInterpolated] {
                let Err(error) = device.create_texture(&texture_desc(format, kind)) else {
                    return Err(NgpuError::Validation(format!(
                        "{format:?} + {kind:?} was not rejected"
                    )));
                };
                assert!(
                    matches!(&error, NgpuError::Validation(message) if message.contains("sRGB")),
                    "{format:?} + {kind:?}: unexpected error {error:?}"
                );
            }
            kept.push(device.create_texture(&texture_desc(format, TextureKind::Interpolated))?);
        }
        for format in [TextureFormat::Rgba8Unorm, TextureFormat::Bgra8Unorm] {
            for kind in [TextureKind::Direct, TextureKind::DirectInterpolated] {
                kept.push(device.create_texture(&texture_desc(format, kind))?);
            }
        }
        // Only the six legal creations reached the backend.
        assert_eq!(kept.len(), 6);
        runtime.with_mock_backend(|mock| assert_eq!(mock.texture_count(), 6))?;
        Ok(())
    }

    /// Dropping inside `with_mock_backend` defers destroy until closure exit.
    #[test]
    fn drop_inside_with_mock_backend_defers_destroy_until_closure_returns() -> Result<()> {
        let runtime = (*crate::test_support::mock_runtime()).clone();
        let (device, _queue) = Device::new(runtime.clone())?;
        let buffer = device.create_buffer(&desc())?;
        let texture = device.create_texture(&TextureDesc {
            label: None,
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            kind: TextureKind::Direct,
            flags: TextureFlags::empty(),
            mip_levels: 1,
        })?;
        runtime.with_mock_backend(|mock| {
            assert_eq!(mock.buffer_count(), 1);
            assert_eq!(mock.texture_count(), 1);
            drop(buffer);
            drop(texture);
            assert_eq!(mock.buffer_count(), 1);
            assert_eq!(mock.texture_count(), 1);
        })?;
        runtime.with_mock_backend(|mock| {
            assert_eq!(mock.buffer_count(), 0);
            assert_eq!(mock.texture_count(), 0);
        })?;
        Ok(())
    }

    /// Drop while another thread holds the backend lock must not block.
    #[test]
    fn drop_while_backend_lock_held_on_another_thread_does_not_block() -> Result<()> {
        let runtime = (*crate::test_support::mock_runtime()).clone();
        let (device, _queue) = Device::new(runtime.clone())?;
        let buffer = device.create_buffer(&desc())?;
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let holder = {
            let runtime = runtime.clone();
            std::thread::spawn(move || {
                runtime.with_mock_backend(|_mock| {
                    entered_tx.send(()).expect("entered signal");
                    release_rx.recv().expect("release signal");
                })
            })
        };
        entered_rx.recv().expect("lock holder entered");
        drop(buffer);
        release_tx.send(()).expect("release lock holder");
        holder.join().expect("lock holder panicked")?;
        runtime.with_mock_backend(|mock| assert_eq!(mock.buffer_count(), 0))?;
        Ok(())
    }

    /// Concurrent creation and cross-thread drop of buffers.
    #[test]
    fn concurrent_buffer_create_and_cross_thread_drop() -> Result<()> {
        let (device, _queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let device = device.clone();
                std::thread::spawn(move || -> Result<Vec<Buffer>> {
                    let mut kept = Vec::new();
                    for index in 0..BUFFERS_PER_THREAD {
                        let buffer = device.create_buffer(&desc())?;
                        if index % 2 == 0 {
                            kept.push(buffer);
                        }
                    }
                    Ok(kept)
                })
            })
            .collect();
        let mut kept = Vec::new();
        for handle in handles {
            kept.extend(handle.join().expect("worker thread panicked")?);
        }
        assert_eq!(kept.len(), THREADS * BUFFERS_PER_THREAD / 2);
        let ids: Vec<_> = kept
            .iter()
            .filter_map(|buffer| buffer.bindless_id(ResourceAccess::ReadWrite))
            .collect();
        let unique: std::collections::HashSet<_> = ids.iter().collect();
        assert_eq!(unique.len(), ids.len(), "live buffers share a bindless id");
        drop(kept);
        device.create_buffer(&desc())?;
        Ok(())
    }
}
