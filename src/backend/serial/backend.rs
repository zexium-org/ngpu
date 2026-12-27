//! [`SerialBackend`]: serializes a `GpuBackendMut` behind one mutex, with a
//! deferred-destroy FIFO outside that mutex.

use super::super::{
    AccelerationStructureHandle, Arc, BufferHandle, ComputePipelineHandle, ContextHandle,
    DeviceHandle, GpuBackendMut, MutexExt, RayTracingPipelineHandle, SamplerHandle, ShaderHandle,
    TextureHandle, run_context_destroy,
};
#[cfg(feature = "graphics")]
use super::super::{PipelineHandle, RenderTargetHandle, SurfaceHandle};
use super::gpu_backend::SharedBackend;
use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard, TryLockError};

/// The queue lives outside that mutex (enqueue never waits or deadlocks) and drains FIFO.
pub(super) enum DeferredDestroy {
    Device(DeviceHandle),
    Context(ContextHandle),
    Buffer(BufferHandle),
    ReadbackBuffer(BufferHandle),
    Shader(ShaderHandle),
    #[cfg(feature = "graphics")]
    Pipeline(PipelineHandle),
    #[cfg(feature = "graphics")]
    RenderTarget(RenderTargetHandle),
    Texture(TextureHandle),
    Sampler(SamplerHandle),
    AccelerationStructure(AccelerationStructureHandle),
    #[cfg(feature = "graphics")]
    Surface(SurfaceHandle),
    ComputePipeline(ComputePipelineHandle),
    RayTracingPipeline(RayTracingPipelineHandle),
}

/// Serializes a [`GpuBackendMut`] behind one mutex.
/// Destroys enqueue on a separate FIFO queue and drain when the mutex is free:
/// synchronously if possible, else before the next operation, after the holding
/// callback returns, or on drop, whichever comes first.
pub struct SerialBackend {
    pub(super) inner: Arc<Mutex<Box<dyn GpuBackendMut>>>,
    deferred_destroys: Mutex<VecDeque<DeferredDestroy>>,
}

impl SerialBackend {
    #[must_use]
    pub fn shared(backend: Box<dyn GpuBackendMut>) -> SharedBackend {
        Self::from_shared(Arc::new(Mutex::new(backend)))
    }

    #[must_use]
    pub fn from_shared(inner: Arc<Mutex<Box<dyn GpuBackendMut>>>) -> SharedBackend {
        Arc::new(Self {
            inner,
            deferred_destroys: Mutex::new(VecDeque::new()),
        })
    }

    pub(super) fn lock(&self) -> MutexGuard<'_, Box<dyn GpuBackendMut>> {
        self.drain_deferred_destroys(self.inner.lock_unpoisoned())
    }

    pub(super) fn enqueue_destroy(&self, destroy: DeferredDestroy) {
        self.deferred_destroys.lock_unpoisoned().push_back(destroy);
        self.try_drain_deferred_destroys();
    }

    pub(super) fn try_drain_deferred_destroys(&self) {
        match self.inner.try_lock() {
            Ok(guard) => drop(self.drain_deferred_destroys(guard)),
            Err(TryLockError::Poisoned(error)) => {
                drop(self.drain_deferred_destroys(error.into_inner()));
            }
            Err(TryLockError::WouldBlock) => {}
        }
    }

    /// Drain queued destroys FIFO, returning the guard so no destroy is overtaken.
    fn drain_deferred_destroys<'a>(
        &'a self,
        mut guard: MutexGuard<'a, Box<dyn GpuBackendMut>>,
    ) -> MutexGuard<'a, Box<dyn GpuBackendMut>> {
        loop {
            let Some(destroy) = self.deferred_destroys.lock_unpoisoned().pop_front() else {
                return guard;
            };
            match destroy {
                DeferredDestroy::Device(device) => guard.destroy_device(device),
                DeferredDestroy::Context(ctx) => {
                    let handle = guard.detach_context_for_destroy(ctx);
                    drop(guard);
                    if let Some(handle) = handle {
                        run_context_destroy(handle);
                    }
                    guard = self.inner.lock_unpoisoned();
                }
                DeferredDestroy::Buffer(buffer) => guard.destroy_buffer(buffer),
                DeferredDestroy::ReadbackBuffer(buffer) => guard.free_readback_buffer(buffer),
                DeferredDestroy::Shader(shader) => guard.destroy_shader(shader),
                #[cfg(feature = "graphics")]
                DeferredDestroy::Pipeline(pipeline) => guard.destroy_pipeline(pipeline),
                #[cfg(feature = "graphics")]
                DeferredDestroy::RenderTarget(target) => guard.destroy_render_target(target),
                DeferredDestroy::Texture(texture) => guard.destroy_texture(texture),
                DeferredDestroy::Sampler(sampler) => guard.destroy_sampler(sampler),
                DeferredDestroy::AccelerationStructure(accel) => {
                    guard.destroy_acceleration_structure(accel);
                }
                #[cfg(feature = "graphics")]
                DeferredDestroy::Surface(surface) => guard.destroy_surface(surface),
                DeferredDestroy::ComputePipeline(pipeline) => {
                    guard.destroy_compute_pipeline(pipeline);
                }
                DeferredDestroy::RayTracingPipeline(pipeline) => {
                    guard.destroy_ray_tracing_pipeline(pipeline);
                }
            }
        }
    }
}

impl Drop for SerialBackend {
    fn drop(&mut self) {
        if !self.deferred_destroys.lock_unpoisoned().is_empty() {
            drop(self.drain_deferred_destroys(self.inner.lock_unpoisoned()));
        }
    }
}
