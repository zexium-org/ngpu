//! Ray-tracing acceleration structures (BLAS/TLAS) for inline `RayQuery`.

use crate::api::brand::{AccelCap, Brand};
use crate::backend::{GpuAccelCreate, SharedBackend};
use crate::error::Result;
use crate::handles::AccelerationStructureHandle;
use crate::runtime::{Runtime, SlotPolicy};
use crate::sync::MutexExt;
use crate::types::{ResourceAccess, ResourceCategory, ResourceHandle};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

struct AccelInner {
    device: Runtime,
    backend: SharedBackend,
    handle: AccelerationStructureHandle,
    bindless: Option<u32>,
    /// BLASes this TLAS still needs on the GPU. Empty for BLAS objects.
    held_blases: Mutex<Vec<Arc<Self>>>,
    /// Set when a BLAS/TLAS build is recorded into an encoder.
    gpu_built: AtomicBool,
}

impl Drop for AccelInner {
    fn drop(&mut self) {
        {
            let backend = &self.backend;
            backend.destroy_acceleration_structure(self.handle);
        }
    }
}

/// BLAS or TLAS; clones share one object. Teardown on last drop defers
/// past in-flight work; a TLAS retains its BLASes.
#[derive(Clone)]
pub struct AnyAccelerationStructure<'d> {
    inner: Arc<AccelInner>,
    pub(crate) handle: AccelerationStructureHandle,
    pub(crate) kind: AccelKind,
    _brand: Brand<'d>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Acceleration structure level: bottom (geometry) or top (instances).
pub enum AccelKind {
    /// Bottom-level: triangle geometry.
    Blas,
    /// Top-level: instances of BLASes.
    Tlas,
}

/// 24-bit `InstanceCustomIndex`; values above `0x00FF_FFFF` cannot be
/// constructed, so record-time masking is unnecessary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct InstanceCustomIndex(u32);

impl InstanceCustomIndex {
    /// Largest representable index, `0x00FF_FFFF` (24 bits).
    pub const MAX: u32 = 0x00FF_FFFF;
    /// Index `0`.
    pub const ZERO: Self = Self(0);

    #[must_use]
    /// `Some` when `value` fits in 24 bits, else `None`.
    pub const fn try_new(value: u32) -> Option<Self> {
        if value <= Self::MAX {
            Some(Self(value))
        } else {
            None
        }
    }

    #[must_use]
    /// The index value, at most [`Self::MAX`].
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl TryFrom<u32> for InstanceCustomIndex {
    type Error = crate::error::NgpuError;

    fn try_from(value: u32) -> Result<Self> {
        Self::try_new(value).ok_or_else(|| {
            crate::error::NgpuError::Validation(format!(
                "instance custom index {value} exceeds 24-bit maximum {}",
                Self::MAX
            ))
        })
    }
}

/// BLAS build state: allocated, no build recorded yet.
pub struct Unbuilt;
/// BLAS/TLAS build state: a build was recorded into an encoder.
/// Record-time only; it does not prove submission or completion.
pub struct AccelRecorded;

/// Triangle BLAS with build-state proof `S` (`Unbuilt` or
/// `AccelRecorded`; no default). Erase state to
/// [`AnyAccelerationStructure`] for heterogeneous storage.
#[derive(Clone)]
pub struct Blas<'d, S> {
    inner: AnyAccelerationStructure<'d>,
    _state: std::marker::PhantomData<S>,
}

/// TLAS with build-state proof `S` (`Unbuilt` or `AccelRecorded`).
#[derive(Clone)]
pub struct Tlas<'d, S> {
    inner: AnyAccelerationStructure<'d>,
    _state: std::marker::PhantomData<S>,
}

macro_rules! accel_wrapper {
    ($name:ident, $kind:expr) => {
        impl<'d, S> $name<'d, S> {
            pub(crate) fn from_inner(inner: AnyAccelerationStructure<'d>) -> Self {
                debug_assert_eq!(inner.kind, $kind);
                Self {
                    inner,
                    _state: std::marker::PhantomData,
                }
            }

            /// Erase kind and build-state proof, keeping the brand.
            #[must_use]
            pub fn erase_state(self) -> AnyAccelerationStructure<'d> {
                self.inner
            }

            #[must_use]
            /// Whether this is a BLAS or a TLAS (fixed by the wrapper type).
            pub const fn kind(&self) -> AccelKind {
                $kind
            }

            pub(crate) const fn as_erased(&self) -> &AnyAccelerationStructure<'d> {
                &self.inner
            }

            pub(crate) fn into_recorded(self) -> $name<'d, AccelRecorded> {
                $name::from_inner(self.inner)
            }
        }
    };
}
accel_wrapper!(Blas, AccelKind::Blas);
accel_wrapper!(Tlas, AccelKind::Tlas);

impl<'d> Blas<'d, Unbuilt> {
    /// Allocate an empty triangle BLAS; record a build to obtain
    /// `Blas<'d, AccelRecorded>`, the only form a TLAS instance accepts.
    ///
    /// # Errors
    /// Adapter lacks support, sizes are invalid, or slots are
    /// exhausted under the given policy.
    pub(crate) fn triangles(
        device: &Runtime,
        policy: SlotPolicy,
        cap: AccelCap<'d>,
        desc: &BlasDesc<'_>,
    ) -> Result<Self> {
        Ok(Self::from_inner(
            AnyAccelerationStructure::blas_triangles_with_policy(device, cap, desc, policy)?,
        ))
    }

    /// Adopt an erased BLAS as unbuilt (conservative: a recorded build
    /// must be re-recorded to regain the proof). `None` for a TLAS.
    #[must_use]
    pub fn try_from_erased(inner: AnyAccelerationStructure<'d>) -> Option<Self> {
        (inner.kind == AccelKind::Blas).then(|| Self::from_inner(inner))
    }
}

impl<'d> Blas<'d, AccelRecorded> {
    /// Adopt an erased BLAS whose build was already recorded through
    /// the erased path. `None` for a TLAS or an unbuilt BLAS.
    #[must_use]
    pub fn try_from_erased(inner: AnyAccelerationStructure<'d>) -> Option<Self> {
        (inner.kind == AccelKind::Blas && inner.is_gpu_built()).then(|| Self::from_inner(inner))
    }
}

impl<'d> Tlas<'d, Unbuilt> {
    /// Allocate an empty TLAS.
    ///
    /// # Errors
    /// Adapter lacks support, or slots are exhausted under the
    /// given policy.
    pub(crate) fn new(
        device: &Runtime,
        policy: SlotPolicy,
        cap: AccelCap<'d>,
        desc: &TlasDesc<'_>,
    ) -> Result<Self> {
        Ok(Self::from_inner(
            AnyAccelerationStructure::tlas_with_policy(device, cap, desc, policy)?,
        ))
    }

    /// Adopt an erased TLAS as unbuilt. `None` for a BLAS.
    #[must_use]
    pub fn try_from_erased(inner: AnyAccelerationStructure<'d>) -> Option<Self> {
        (inner.kind == AccelKind::Tlas).then(|| Self::from_inner(inner))
    }
}

impl<'d> Tlas<'d, AccelRecorded> {
    /// Adopt an erased TLAS whose build was already recorded.
    /// `None` for a BLAS or an unbuilt TLAS.
    #[must_use]
    pub fn try_from_erased(inner: AnyAccelerationStructure<'d>) -> Option<Self> {
        (inner.kind == AccelKind::Tlas && inner.is_gpu_built()).then(|| Self::from_inner(inner))
    }
}

impl<S> std::fmt::Debug for Blas<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Blas").finish_non_exhaustive()
    }
}

impl<S> std::fmt::Debug for Tlas<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tlas").finish_non_exhaustive()
    }
}

/// BLAS creation descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlasDesc<'a> {
    /// Optional debug label, recorded in tracing at creation.
    pub label: Option<&'a str>,
    /// Triangle capacity the BLAS is sized for; builds must not exceed it.
    pub max_triangles: std::num::NonZeroU32,
    /// Vertex capacity the BLAS is sized for; builds must not exceed it.
    pub max_vertices: std::num::NonZeroU32,
    /// Vertex stride in bytes (at least 12, multiple of 4).
    pub vertex_stride: u32,
}

/// TLAS creation descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlasDesc<'a> {
    /// Optional debug label, recorded in tracing at creation.
    pub label: Option<&'a str>,
    /// Instance capacity the TLAS is sized for; builds must not exceed it.
    pub max_instances: std::num::NonZeroU32,
}

/// One TLAS instance over a build-proven BLAS; no record-time
/// kind or built check remains on this path.
#[derive(Clone, Copy)]
pub struct AccelInstance<'d, 'a> {
    /// Build-recorded BLAS this instance places.
    pub blas: &'a Blas<'d, AccelRecorded>,
    /// Row-major 3×4 affine transform (same layout as DXR / Vulkan instance desc).
    pub transform: [f32; 12],
    /// 8-bit visibility mask (`0xFF` to hit everything).
    pub mask: u8,
    /// 24-bit index shaders read back for this instance.
    pub custom_index: InstanceCustomIndex,
}

impl<'d> AnyAccelerationStructure<'d> {
    pub(crate) fn runtime(&self) -> &Runtime {
        &self.inner.device
    }

    pub(crate) fn keepalive(&self) -> crate::api::Keepalive {
        Arc::clone(&self.inner) as crate::api::Keepalive
    }

    /// Allocate an empty triangle BLAS sized for `max_triangles` (indexed or not).
    ///
    /// # Errors
    /// Adapter lacks support or sizes are invalid.
    pub(crate) fn blas_triangles_with_policy(
        device: &Runtime,
        // Capability proven by the token; no feature check here.
        _cap: AccelCap<'d>,
        desc: &BlasDesc<'_>,
        policy: SlotPolicy,
    ) -> Result<Self> {
        let (max_triangles, max_vertices, vertex_stride) =
            (desc.max_triangles, desc.max_vertices, desc.vertex_stride);
        tracing::trace!(label = ?desc.label, "creating BLAS");
        if !(vertex_stride >= 12 && vertex_stride.is_multiple_of(4)) {
            return Err(crate::error::NgpuError::Validation(
                "invalid BLAS sizing".to_string(),
            ));
        }
        let (handle, bindless) = {
            let backend = &device.inner.backend;
            let handle = device.create_with_slot_policy(
                policy,
                |_| 1,
                || {
                    backend.create_acceleration_structure(
                        device.inner.handle,
                        &GpuAccelCreate::BlasTriangles {
                            max_triangles: max_triangles.get(),
                            max_vertices: max_vertices.get(),
                            vertex_stride,
                        },
                    )
                },
            )?;
            let bindless = backend.accel_bindless_index(handle);
            (handle, bindless)
        };
        Ok(Self {
            inner: Arc::new(AccelInner {
                device: device.clone(),
                backend: Arc::clone(&device.inner.backend),
                handle,
                bindless,
                held_blases: Mutex::new(Vec::new()),
                gpu_built: AtomicBool::new(false),
            }),
            handle,
            kind: AccelKind::Blas,
            _brand: Brand::new(),
        })
    }

    /// Allocate an empty TLAS that can hold up to `max_instances` BLAS instances.
    ///
    /// # Errors
    /// Adapter lacks support.
    pub(crate) fn tlas_with_policy(
        device: &Runtime,
        _cap: AccelCap<'d>,
        desc: &TlasDesc<'_>,
        policy: SlotPolicy,
    ) -> Result<Self> {
        let max_instances = desc.max_instances;
        tracing::trace!(label = ?desc.label, "creating TLAS");
        let (handle, bindless) = {
            let backend = &device.inner.backend;
            let handle = device.create_with_slot_policy(
                policy,
                |_| 1,
                || {
                    backend.create_acceleration_structure(
                        device.inner.handle,
                        &GpuAccelCreate::Tlas {
                            max_instances: max_instances.get(),
                        },
                    )
                },
            )?;
            let bindless = backend.accel_bindless_index(handle);
            (handle, bindless)
        };
        Ok(Self {
            inner: Arc::new(AccelInner {
                device: device.clone(),
                backend: Arc::clone(&device.inner.backend),
                handle,
                bindless,
                held_blases: Mutex::new(Vec::new()),
                gpu_built: AtomicBool::new(false),
            }),
            handle,
            kind: AccelKind::Tlas,
            _brand: Brand::new(),
        })
    }

    pub(crate) fn handle(&self, _access: ResourceAccess) -> Option<ResourceHandle> {
        self.inner
            .bindless
            .map(|index| ResourceHandle::new(ResourceCategory::Accel, index))
    }

    pub(crate) fn mark_gpu_built(&self) {
        self.inner.gpu_built.store(true, Ordering::Release);
    }

    /// Whether a GPU build was recorded. Record-time only: it does not
    /// prove the recording was submitted or has completed.
    pub(crate) fn is_gpu_built(&self) -> bool {
        self.inner.gpu_built.load(Ordering::Acquire)
    }

    pub(crate) fn retain_erased_blases(&self, blases: &[Self]) {
        if self.kind != AccelKind::Tlas {
            return;
        }
        let mut held = self.inner.held_blases.lock_unpoisoned();
        held.clear();
        held.extend(blases.iter().map(|blas| Arc::clone(&blas.inner)));
    }
}

impl<'d> AnyAccelerationStructure<'d> {
    /// Bindless id for slot binding; `None` until a build has been
    /// recorded (an unbuilt structure has undefined contents) or
    /// when no slot is assigned. The typed `Blas`/`Tlas` in
    /// `AccelRecorded` state issue the same id without the runtime
    /// built check.
    #[must_use]
    pub fn bindless_id(
        &self,
    ) -> Option<
        crate::api::resource::BindlessId<
            'd,
            crate::api::resource::AccelCategory,
            crate::api::resource::ReadAccess,
        >,
    > {
        if !self.is_gpu_built() {
            return None;
        }
        self.handle(ResourceAccess::Read).map(|handle| {
            crate::api::resource::BindlessId::issue(
                self.runtime(),
                ResourceCategory::Accel,
                ResourceAccess::Read,
                handle.index(),
                None,
            )
        })
    }
}

macro_rules! recorded_bindless_id {
    ($name:ident) => {
        impl<'d> $name<'d, AccelRecorded> {
            /// Bindless id for slot binding; `None` only when no
            /// slot is assigned. The build-state proof replaces
            /// the erased form's runtime built check, so no
            /// `erase_state()` is needed to bind.
            #[must_use]
            pub fn bindless_id(
                &self,
            ) -> Option<
                crate::api::resource::BindlessId<
                    'd,
                    crate::api::resource::AccelCategory,
                    crate::api::resource::ReadAccess,
                >,
            > {
                self.inner.handle(ResourceAccess::Read).map(|handle| {
                    crate::api::resource::BindlessId::issue(
                        self.inner.runtime(),
                        ResourceCategory::Accel,
                        ResourceAccess::Read,
                        handle.index(),
                        None,
                    )
                })
            }
        }
    };
}
recorded_bindless_id!(Blas);
recorded_bindless_id!(Tlas);
