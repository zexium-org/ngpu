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

struct AccelerationStructureInner {
    device: Runtime,
    backend: SharedBackend,
    handle: AccelerationStructureHandle,
    bindless: Option<u32>,
    /// BLASes this TLAS still needs on the GPU. Empty for BLAS objects.
    held_blases: Mutex<Vec<AccelerationStructure<'static>>>,
    /// Set when [`crate::api::CommandEncoder::build_acceleration_structure`] records a GPU build.
    gpu_built: AtomicBool,
}

impl Drop for AccelerationStructureInner {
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
pub struct AccelerationStructure<'d> {
    inner: Arc<AccelerationStructureInner>,
    pub(crate) handle: AccelerationStructureHandle,
    pub(crate) kind: AccelKind,
    _brand: Brand<'d>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccelKind {
    Blas,
    Tlas,
}

/// One TLAS instance recorded by [`crate::api::CommandEncoder::build_acceleration_structure`].
#[derive(Clone, Copy)]
pub struct AccelInstance<'a, 'd> {
    pub blas: &'a AccelerationStructure<'d>,
    /// Row-major 3×4 affine transform (same layout as DXR / Vulkan instance desc).
    pub transform: [f32; 12],
    /// 8-bit visibility mask (`0xFF` to hit everything).
    pub mask: u8,
    pub custom_index: InstanceCustomIndex,
}

/// 24-bit `InstanceCustomIndex`; values above `0x00FF_FFFF` cannot be
/// constructed, so record-time masking is unnecessary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct InstanceCustomIndex(u32);

impl InstanceCustomIndex {
    pub const MAX: u32 = 0x00FF_FFFF;
    pub const ZERO: Self = Self(0);

    #[must_use]
    pub const fn try_new(value: u32) -> Option<Self> {
        if value <= Self::MAX {
            Some(Self(value))
        } else {
            None
        }
    }

    #[must_use]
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
pub struct Recorded;

/// Triangle BLAS with build-state proof `S` (`Unbuilt` by default).
/// Erase to [`AccelerationStructure<'static>`] for heterogeneous storage.
#[derive(Clone)]
pub struct Blas<'d, S = Unbuilt> {
    inner: AccelerationStructure<'d>,
    _state: std::marker::PhantomData<S>,
}

/// TLAS with build-state proof `S` (`Unbuilt` by default).
#[derive(Clone)]
pub struct Tlas<'d, S = Unbuilt> {
    inner: AccelerationStructure<'d>,
    _state: std::marker::PhantomData<S>,
}

macro_rules! accel_wrapper {
    ($name:ident, $kind:expr) => {
        impl<'d, S> $name<'d, S> {
            pub(crate) fn from_inner(inner: AccelerationStructure<'d>) -> Self {
                debug_assert_eq!(inner.kind, $kind);
                Self {
                    inner,
                    _state: std::marker::PhantomData,
                }
            }

            /// Erase kind and build-state proof, keeping the brand.
            #[must_use]
            pub fn erase_state(self) -> AccelerationStructure<'d> {
                self.inner
            }

            /// Erase the device brand (and kind/state proof): the
            /// `'static` form, checked at runtime wherever used.
            #[must_use]
            pub fn erase(self) -> AccelerationStructure<'static> {
                self.inner.erase()
            }

            #[must_use]
            pub const fn kind(&self) -> AccelKind {
                $kind
            }

            /// Bindless identity for slot binding.
            #[must_use]
            pub fn handle(&self, access: ResourceAccess) -> Option<ResourceHandle> {
                self.inner.handle(access)
            }

            pub(crate) const fn as_erased(&self) -> &AccelerationStructure<'d> {
                &self.inner
            }

            pub(crate) fn into_recorded(self) -> $name<'d, Recorded> {
                $name::from_inner(self.inner)
            }
        }
    };
}
accel_wrapper!(Blas, AccelKind::Blas);
accel_wrapper!(Tlas, AccelKind::Tlas);

impl<'d> Blas<'d, Unbuilt> {
    /// Allocate an empty triangle BLAS; record a build to obtain
    /// `Blas<'static, Recorded>`, the only form a TLAS instance accepts.
    ///
    /// # Errors
    /// Operation fails.
    pub fn triangles(
        device: &Runtime,
        cap: AccelCap<'d>,
        max_triangles: std::num::NonZeroU32,
        max_vertices: std::num::NonZeroU32,
        vertex_stride: u32,
    ) -> Result<Self> {
        Ok(Self::from_inner(AccelerationStructure::blas_triangles(
            device,
            cap,
            max_triangles,
            max_vertices,
            vertex_stride,
        )?))
    }

    /// Adopt an erased BLAS as unbuilt (conservative: a recorded build
    /// must be re-recorded to regain the proof). `None` for a TLAS.
    #[must_use]
    pub fn try_from_erased(inner: AccelerationStructure<'d>) -> Option<Self> {
        (inner.kind == AccelKind::Blas).then(|| Self::from_inner(inner))
    }
}

impl<'d> Blas<'d, Recorded> {
    /// Adopt an erased BLAS whose build was already recorded through
    /// the erased path. `None` for a TLAS or an unbuilt BLAS.
    #[must_use]
    pub fn try_from_erased(inner: AccelerationStructure<'d>) -> Option<Self> {
        (inner.kind == AccelKind::Blas && inner.is_gpu_built()).then(|| Self::from_inner(inner))
    }
}

impl<'d> Tlas<'d, Unbuilt> {
    /// Allocate an empty TLAS.
    ///
    /// # Errors
    /// Operation fails.
    pub fn new(
        device: &Runtime,
        cap: AccelCap<'d>,
        max_instances: std::num::NonZeroU32,
    ) -> Result<Self> {
        Ok(Self::from_inner(AccelerationStructure::tlas(
            device,
            cap,
            max_instances,
        )?))
    }

    /// Adopt an erased TLAS as unbuilt. `None` for a BLAS.
    #[must_use]
    pub fn try_from_erased(inner: AccelerationStructure<'d>) -> Option<Self> {
        (inner.kind == AccelKind::Tlas).then(|| Self::from_inner(inner))
    }
}

impl<'d> Tlas<'d, Recorded> {
    /// Adopt an erased TLAS whose build was already recorded.
    /// `None` for a BLAS or an unbuilt TLAS.
    #[must_use]
    pub fn try_from_erased(inner: AccelerationStructure<'d>) -> Option<Self> {
        (inner.kind == AccelKind::Tlas && inner.is_gpu_built()).then(|| Self::from_inner(inner))
    }
}

/// One TLAS instance over a build-proven BLAS; no record-time
/// kind or built check remains on this path.
#[derive(Clone, Copy)]
pub struct TypedAccelInstance<'a, 'd> {
    pub blas: &'a Blas<'d, Recorded>,
    /// Row-major 3×4 affine transform (same layout as DXR / Vulkan instance desc).
    pub transform: [f32; 12],
    /// 8-bit visibility mask (`0xFF` to hit everything).
    pub mask: u8,
    pub custom_index: InstanceCustomIndex,
}

impl<'d> AccelerationStructure<'d> {
    pub(crate) fn runtime(&self) -> &Runtime {
        &self.inner.device
    }

    /// Erase the device brand: the `'static` form, checked at
    /// runtime wherever it is used.
    #[must_use]
    pub fn erase(self) -> AccelerationStructure<'static> {
        AccelerationStructure {
            inner: self.inner,
            handle: self.handle,
            kind: self.kind,
            _brand: Brand::new(),
        }
    }

    /// Allocate an empty triangle BLAS sized for `max_triangles` (indexed or not).
    ///
    /// # Errors
    /// Operation fails.
    pub fn blas_triangles(
        device: &Runtime,
        cap: AccelCap<'d>,
        max_triangles: std::num::NonZeroU32,
        max_vertices: std::num::NonZeroU32,
        vertex_stride: u32,
    ) -> Result<Self> {
        Self::blas_triangles_with_policy(
            device,
            cap,
            max_triangles,
            max_vertices,
            vertex_stride,
            SlotPolicy::Wait,
        )
    }

    pub(crate) fn blas_triangles_with_policy(
        device: &Runtime,
        // Capability proven by the token; no feature check here.
        cap: AccelCap<'d>,
        max_triangles: std::num::NonZeroU32,
        max_vertices: std::num::NonZeroU32,
        vertex_stride: u32,
        policy: SlotPolicy,
    ) -> Result<Self> {
        cap.check(device)?;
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
            inner: Arc::new(AccelerationStructureInner {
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
    /// Operation fails.
    pub fn tlas(
        device: &Runtime,
        cap: AccelCap<'d>,
        max_instances: std::num::NonZeroU32,
    ) -> Result<Self> {
        Self::tlas_with_policy(device, cap, max_instances, SlotPolicy::Wait)
    }

    pub(crate) fn tlas_with_policy(
        device: &Runtime,
        cap: AccelCap<'d>,
        max_instances: std::num::NonZeroU32,
        policy: SlotPolicy,
    ) -> Result<Self> {
        cap.check(device)?;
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
            inner: Arc::new(AccelerationStructureInner {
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

    /// Bindless identity for slot binding.
    #[must_use]
    pub fn handle(&self, _access: ResourceAccess) -> Option<ResourceHandle> {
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

    /// Keep the BLASes referenced by this TLAS alive for as long as `self` lives.
    pub(crate) fn retain_blases(&self, instances: &[AccelInstance<'_, 'd>]) {
        if self.kind != AccelKind::Tlas {
            return;
        }
        let mut held = self.inner.held_blases.lock_unpoisoned();
        held.clear();
        held.extend(instances.iter().map(|inst| inst.blas.clone().erase()));
    }

    pub(crate) fn retain_erased_blases(&self, blases: &[Self]) {
        if self.kind != AccelKind::Tlas {
            return;
        }
        let mut held = self.inner.held_blases.lock_unpoisoned();
        held.clear();
        held.extend(blases.iter().cloned().map(Self::erase));
    }
}
