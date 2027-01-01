//! Ray-tracing acceleration structures (BLAS/TLAS) for inline `RayQuery`.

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
    held_blases: Mutex<Vec<AccelerationStructure>>,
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
pub struct AccelerationStructure {
    inner: Arc<AccelerationStructureInner>,
    pub(crate) handle: AccelerationStructureHandle,
    pub(crate) kind: AccelKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccelKind {
    Blas,
    Tlas,
}

/// One TLAS instance recorded by [`crate::api::CommandEncoder::build_acceleration_structure`].
#[derive(Clone, Copy)]
pub struct AccelInstance<'a> {
    pub blas: &'a AccelerationStructure,
    /// Row-major 3×4 affine transform (same layout as DXR / Vulkan instance desc).
    pub transform: [f32; 12],
    /// 8-bit visibility mask (`0xFF` to hit everything).
    pub mask: u8,
    /// Lower 24 bits are `InstanceCustomIndex`.
    pub custom_index: u32,
}

impl AccelerationStructure {
    pub(crate) fn runtime(&self) -> &Runtime {
        &self.inner.device
    }

    /// Allocate an empty triangle BLAS sized for `max_triangles` (indexed or not).
    ///
    /// # Errors
    /// Operation fails.
    pub fn blas_triangles(
        device: &Runtime,
        max_triangles: u32,
        max_vertices: u32,
        vertex_stride: u32,
    ) -> Result<Self> {
        Self::blas_triangles_with_policy(
            device,
            max_triangles,
            max_vertices,
            vertex_stride,
            SlotPolicy::Wait,
        )
    }

    pub(crate) fn blas_triangles_with_policy(
        device: &Runtime,
        max_triangles: u32,
        max_vertices: u32,
        vertex_stride: u32,
        policy: SlotPolicy,
    ) -> Result<Self> {
        if !(device.capabilities().features.intersects(
            crate::runtime::RuntimeFeatures::RAY_QUERY
                | crate::runtime::RuntimeFeatures::RAY_TRACING_PIPELINES,
        )) {
            return Err(crate::error::NgpuError::Validation("this adapter does not support acceleration structures \
             (RAY_QUERY and RAY_TRACING_PIPELINES are both clear). \
             hint: skip AccelerationStructure::blas_triangles / tlas on this device, or pick an \
             adapter with RT (Vulkan VK_KHR_acceleration_structure, DXR, Metal supportsRaytracing). \
             Query device.capabilities().features.".to_string()));
        }
        if !(max_triangles > 0
            && max_vertices > 0
            && vertex_stride >= 12
            && vertex_stride.is_multiple_of(4))
        {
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
                            max_triangles,
                            max_vertices,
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
        })
    }

    /// Allocate an empty TLAS that can hold up to `max_instances` BLAS instances.
    ///
    /// # Errors
    /// Operation fails.
    pub fn tlas(device: &Runtime, max_instances: u32) -> Result<Self> {
        Self::tlas_with_policy(device, max_instances, SlotPolicy::Wait)
    }

    pub(crate) fn tlas_with_policy(
        device: &Runtime,
        max_instances: u32,
        policy: SlotPolicy,
    ) -> Result<Self> {
        if !(device.capabilities().features.intersects(
            crate::runtime::RuntimeFeatures::RAY_QUERY
                | crate::runtime::RuntimeFeatures::RAY_TRACING_PIPELINES,
        )) {
            return Err(crate::error::NgpuError::Validation("this adapter does not support acceleration structures \
             (RAY_QUERY and RAY_TRACING_PIPELINES are both clear). \
             hint: skip AccelerationStructure::blas_triangles / tlas on this device, or pick an \
             adapter with RT (Vulkan VK_KHR_acceleration_structure, DXR, Metal supportsRaytracing). \
             Query device.capabilities().features.".to_string()));
        }
        if max_instances == 0 {
            return Err(crate::error::NgpuError::Validation(
                "TLAS max_instances must be > 0".to_string(),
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
                        &GpuAccelCreate::Tlas { max_instances },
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
    pub(crate) fn retain_blases(&self, instances: &[AccelInstance<'_>]) {
        if self.kind != AccelKind::Tlas {
            return;
        }
        let mut held = self.inner.held_blases.lock_unpoisoned();
        held.clear();
        held.extend(instances.iter().map(|inst| inst.blas.clone()));
    }
}
