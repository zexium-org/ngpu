//! Resource and pipeline creation entry point.

use super::Result;
use super::brand::{
    AccelCap, AmplificationCap, Brand, ExternalTextureCap, MeshShadersCap, RayQueryCap,
    RayTracingPipelinesCap,
};
use super::encoder::{CommandBuffer, CommandEncoder};
use super::pipeline::{ComputePipeline, ComputePipelineDesc, RayTracingPipeline};
use super::pipeline_cache::PipelineCache;
use super::queue::Queue;
use super::resource::{
    BroadcastKind, Buffer, BufferDesc, BufferInitDesc, InterpolatedKind, Sampler, SamplerKey,
    ScatteredKind, ShaderDesc, Texture, TextureDataLayout, TextureDesc, WeakSampler, backend_of,
};
use crate::accel::{AccelerationStructure, Blas, Tlas, Unbuilt};
use crate::error::NgpuError;
use crate::runtime::{Runtime, SlotPolicy};
use crate::shader::ShaderModule;
use crate::sync::MutexExt;
use crate::types::{ExternalTextureDesc, SamplerDesc};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Logical device; clones share one runtime.
///
/// Resource creation (`create_buffer`, `create_texture`,
/// `import_texture`, `create_sampler`, `create_blas`,
/// `create_tlas`, `create_render_target`) waits on bindless-slot
/// exhaustion: when every slot is live or awaiting GPU retirement,
/// it blocks until pending submissions retire and retries, failing
/// with [`crate::api::SlotExhausted`] only when no in-flight retirement
/// can free slots (destroy live resources instead). The
/// `try_create_*` forms never block and report exhaustion
/// immediately with `retry_after` hints. Indirect creation
/// (upload batches, texture pools, video import) inherits the
/// waiting behavior.
///
/// The waiting forms must not be called from submission-worker
/// threads or completion/signal callbacks: the retirement they wait
/// for may be queued behind the callback itself. Waiting has no
/// fairness guarantee; a blocked creator races other creators for
/// freed slots and may wait through several retirements.
#[derive(Clone)]
pub struct Device<'d> {
    runtime: Runtime,
    _brand: Brand<'d>,
    /// Lazily created, shared across clones.
    mip_pipeline: Arc<OnceLock<ComputePipeline<'d>>>,
    /// Interned samplers by descriptor, weakly held: an entry
    /// lives only while some clone of its sampler does.
    samplers: Arc<Mutex<HashMap<SamplerKey, WeakSampler>>>,
    /// Descriptor-keyed pipeline cache, shared across clones;
    /// retains nothing until the caller sets its capacity.
    pipeline_cache: PipelineCache<'d>,
}

impl<'d> Device<'d> {
    /// Create a device and its submission [`Queue`] from `runtime`,
    /// issuing a fresh brand `'d` for the closure: every resource
    /// created inside carries `'d`, and no branded value can escape
    /// the closure. This is the only entry point; mixing resources
    /// of two devices is a compile error inside it, and no runtime
    /// device-identity check exists.
    ///
    /// # Errors
    /// Submission-context creation fails.
    pub fn with<R>(
        runtime: Runtime,
        f: impl for<'brand> FnOnce(Device<'brand>, Queue<'brand>) -> R,
    ) -> Result<R> {
        let (device, queue) = Self::new_branded(runtime)?;
        Ok(f(device, queue))
    }

    fn new_branded<'e>(runtime: Runtime) -> Result<(Device<'e>, Queue<'e>)> {
        let context = runtime.create_context()?;
        Ok((
            Device {
                pipeline_cache: PipelineCache::new(runtime.clone()),
                runtime,
                _brand: Brand::new(),
                mip_pipeline: Arc::new(OnceLock::new()),
                samplers: Arc::new(Mutex::new(HashMap::new())),
            },
            Queue::new(context),
        ))
    }

    /// Unit-test fixture constructor. Not public API: branded
    /// values cannot escape `with` in real code, but unit tests
    /// build fixtures returning a device. Cross-device mixing in
    /// tests is a compile error only via distinct `with` brands;
    /// tests must not mix two fixtures.
    #[cfg(test)]
    pub(crate) fn new_for_test(runtime: Runtime) -> Result<(Device<'static>, Queue<'static>)> {
        Self::new_branded(runtime)
    }

    fn features(&self) -> crate::runtime::RuntimeFeatures {
        self.runtime.capabilities().features
    }

    /// Capability token for inline ray queries, if supported.
    #[must_use]
    pub fn require_ray_query(&self) -> Option<RayQueryCap<'d>> {
        self.features()
            .contains(crate::runtime::RuntimeFeatures::RAY_QUERY)
            .then(RayQueryCap::new)
    }

    /// Capability token for ray-tracing pipelines, if supported.
    #[must_use]
    pub fn require_ray_tracing_pipelines(&self) -> Option<RayTracingPipelinesCap<'d>> {
        self.features()
            .contains(crate::runtime::RuntimeFeatures::RAY_TRACING_PIPELINES)
            .then(RayTracingPipelinesCap::new)
    }

    /// Capability token for mesh shaders, if supported.
    #[must_use]
    pub fn require_mesh_shaders(&self) -> Option<MeshShadersCap<'d>> {
        self.features()
            .contains(crate::runtime::RuntimeFeatures::MESH_SHADERS)
            .then(MeshShadersCap::new)
    }

    /// Capability token for amplification (task) shaders, if supported.
    #[must_use]
    pub fn require_amplification(&self) -> Option<AmplificationCap<'d>> {
        self.features()
            .contains(crate::runtime::RuntimeFeatures::AMPLIFICATION_SHADERS)
            .then(AmplificationCap::new)
    }

    /// Capability token for external texture import, if supported.
    #[must_use]
    pub fn require_external_texture(&self) -> Option<ExternalTextureCap<'d>> {
        self.features()
            .contains(crate::runtime::RuntimeFeatures::EXTERNAL_TEXTURE)
            .then(ExternalTextureCap::new)
    }

    /// Capability token for acceleration structures: ray query,
    /// ray-tracing pipelines, or both.
    #[must_use]
    pub fn require_accel(&self) -> Option<AccelCap<'d>> {
        self.features()
            .intersects(
                crate::runtime::RuntimeFeatures::RAY_QUERY
                    | crate::runtime::RuntimeFeatures::RAY_TRACING_PIPELINES,
            )
            .then(AccelCap::new)
    }

    #[must_use]
    pub const fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// Create a buffer.
    ///
    /// # Errors
    /// `size` is 0 or backend creation fails.
    pub fn create_buffer(&self, desc: &BufferDesc<'_>) -> Result<Buffer<'d>> {
        Buffer::create(&self.runtime, desc)
    }

    /// Create a buffer without blocking on slot exhaustion; see
    /// [`Device`] for the waiting/try distinction.
    ///
    /// # Errors
    /// `size` is 0, slots are exhausted
    /// ([`crate::api::NgpuError::SlotExhausted`]), or backend creation
    /// fails.
    pub fn try_create_buffer(&self, desc: &BufferDesc<'_>) -> Result<Buffer<'d>> {
        Buffer::create_with_policy(&self.runtime, desc, SlotPolicy::Try)
    }

    /// Create a scattered buffer of `count` elements of `T`; size
    /// and element stride derive from `T`, so they cannot disagree.
    ///
    /// # Errors
    /// Size overflows or backend creation fails.
    pub fn create_buffer_of<T: crate::buffer::StructuredBufferElement>(
        &self,
        count: std::num::NonZeroU64,
        placement: crate::types::MemoryPlacement,
        usage: crate::types::BufferUsage,
    ) -> Result<Buffer<'d, ScatteredKind>> {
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
        self.create_buffer(&BufferDesc {
            label: None,
            size,
            kind: crate::types::BufferKindDesc::Scattered {
                element_stride: Some(element_stride),
                placement,
            },
            usage,
        })?
        .into_scattered()
        .ok_or_else(|| NgpuError::Validation("created buffer is not scattered".to_owned()))
    }

    /// Create a broadcast (uniform) buffer holding one `T`; size
    /// derives from `T`.
    ///
    /// # Errors
    /// Backend creation fails.
    pub fn create_broadcast_buffer_of<T: crate::buffer::StructuredBufferElement>(
        &self,
        placement: crate::types::BroadcastPlacement,
        usage: crate::types::BufferUsage,
    ) -> Result<Buffer<'d, BroadcastKind>> {
        let size = std::num::NonZeroU64::new(
            u64::try_from(T::gpu_element_stride())
                .map_err(|e| NgpuError::Validation(e.to_string()))?,
        )
        .ok_or_else(|| NgpuError::Validation("element stride is zero".to_owned()))?;
        self.create_buffer(&BufferDesc {
            label: None,
            size,
            kind: crate::types::BufferKindDesc::Broadcast { placement },
            usage,
        })?
        .into_broadcast()
        .ok_or_else(|| NgpuError::Validation("created buffer is not broadcast".to_owned()))
    }

    /// Create a buffer with initial contents, blocking until the
    /// upload completes; size is `contents.len()`.
    ///
    /// Synchronous: one submit + wait. Prefer
    /// [`UploadBatch::create_buffer_init`] to batch initial uploads
    /// into a submission.
    ///
    /// # Errors
    /// `contents` is empty, or creation/write fails.
    pub fn create_buffer_init_sync(&self, desc: &BufferInitDesc<'_>) -> Result<Buffer<'d>> {
        let size = std::num::NonZeroU64::new(
            u64::try_from(desc.contents.len()).map_err(|e| NgpuError::Validation(e.to_string()))?,
        )
        .ok_or_else(|| NgpuError::Validation("buffer contents must be non-empty".to_owned()))?;
        let buffer = self.create_buffer(&BufferDesc {
            label: desc.label,
            size,
            kind: desc.kind,
            usage: desc.usage,
        })?;
        let written = {
            let backend = backend_of(&self.runtime);
            backend.write_buffer(buffer.raw(), 0, desc.contents)
        };
        written.map_err(crate::error::NgpuError::from_backend)?;
        Ok(buffer)
    }

    /// Create a texture.
    ///
    /// # Errors
    /// Backend creation fails. (An sRGB storage texture cannot be
    /// expressed: storage kinds carry `StorageFormat`.)
    pub fn create_texture(&self, desc: &TextureDesc<'_>) -> Result<Texture<'d>> {
        Texture::create(&self.runtime, desc)
    }

    /// Create a texture without blocking on slot exhaustion; see
    /// [`Device`].
    ///
    /// # Errors
    /// As [`Self::create_texture`], plus
    /// [`crate::api::NgpuError::SlotExhausted`] instead of waiting.
    pub fn try_create_texture(&self, desc: &TextureDesc<'_>) -> Result<Texture<'d>> {
        Texture::create_with_policy(&self.runtime, desc, SlotPolicy::Try)
    }

    /// Import an external single-plane image as a sampled texture.
    ///
    /// When `desc.acquire` is set, this waits unboundedly for the
    /// producer to signal it; a producer that never signals blocks
    /// the import.
    ///
    /// # Errors
    /// `EXTERNAL_TEXTURE` unsupported or import fails.
    pub fn import_texture(
        &self,
        cap: ExternalTextureCap<'d>,
        desc: &ExternalTextureDesc<'_, 1>,
    ) -> Result<Texture<'d, InterpolatedKind>> {
        self.import_texture_with_policy(cap, desc, SlotPolicy::Wait)
    }

    /// Import an external image without blocking on slot
    /// exhaustion; see [`Device`].
    ///
    /// # Errors
    /// As [`Self::import_texture`], plus
    /// [`crate::api::NgpuError::SlotExhausted`] instead of waiting.
    pub fn try_import_texture(
        &self,
        cap: ExternalTextureCap<'d>,
        desc: &ExternalTextureDesc<'_, 1>,
    ) -> Result<Texture<'d, InterpolatedKind>> {
        self.import_texture_with_policy(cap, desc, SlotPolicy::Try)
    }

    fn import_texture_with_policy(
        &self,
        cap: ExternalTextureCap<'d>,
        desc: &ExternalTextureDesc<'_, 1>,
        policy: SlotPolicy,
    ) -> Result<Texture<'d, InterpolatedKind>> {
        // Exactly one plane is enforced by the descriptor type.
        let [texture] = Texture::import_planes_with_policy(&self.runtime, cap, desc, policy)?;
        texture
            .into_interpolated()
            .ok_or_else(|| NgpuError::Validation("imported texture is not interpolated".to_owned()))
    }

    /// Import an external image as one texture per plane.
    pub(crate) fn import_planes<const PLANES: usize>(
        &self,
        cap: ExternalTextureCap<'d>,
        desc: &ExternalTextureDesc<'_, PLANES>,
    ) -> Result<[Texture<'d>; PLANES]> {
        Texture::import_planes(&self.runtime, cap, desc)
    }

    /// Create a sampler, interned by descriptor: while any clone
    /// of an equal-descriptor sampler is alive, this returns that
    /// same sampler (same bindless slot) instead of allocating a
    /// new one. Once every clone drops, the next call recreates.
    ///
    /// # Errors
    /// Backend creation fails.
    pub fn create_sampler(&self, desc: &SamplerDesc) -> Result<Sampler<'d>> {
        self.create_sampler_with_policy(desc, SlotPolicy::Wait)
    }

    /// Create a sampler without blocking on slot exhaustion; see
    /// [`Device`]. An interned hit needs no new slot and succeeds
    /// even when slots are exhausted.
    ///
    /// # Errors
    /// Slots are exhausted ([`crate::api::NgpuError::SlotExhausted`]) or
    /// backend creation fails.
    pub fn try_create_sampler(&self, desc: &SamplerDesc) -> Result<Sampler<'d>> {
        self.create_sampler_with_policy(desc, SlotPolicy::Try)
    }

    fn create_sampler_with_policy(
        &self,
        desc: &SamplerDesc,
        policy: SlotPolicy,
    ) -> Result<Sampler<'d>> {
        let key = SamplerKey::from_desc(desc);
        let interned = self
            .samplers
            .lock_unpoisoned()
            .get(&key)
            .and_then(WeakSampler::upgrade);
        if let Some(sampler) = interned {
            return Ok(sampler);
        }
        // Create outside the lock: the waiting form may block on
        // slot retirement, and other creators must not queue
        // behind it. A racing creator of the same descriptor wins
        // the insert below; the loser's sampler drops unused.
        let created = Sampler::create_with_policy(&self.runtime, desc, policy)?;
        let mut samplers = self.samplers.lock_unpoisoned();
        let interned = samplers.get(&key).and_then(WeakSampler::upgrade);
        if let Some(sampler) = interned {
            drop(samplers);
            return Ok(sampler);
        }
        samplers.retain(|_, weak| weak.is_alive());
        samplers.insert(key, created.downgrade());
        drop(samplers);
        Ok(created)
    }

    /// Create a shader from Slang source.
    ///
    /// # Errors
    /// Compilation fails.
    pub fn create_shader(&self, desc: &ShaderDesc<'_>) -> Result<ShaderModule<'d>> {
        tracing::trace!(label = ?desc.label, "creating shader");
        ShaderModule::from_slang_with_gpu_types(&self.runtime, desc.source, desc.gpu_types)
    }

    /// Create a shader proven to provide stage `S`; pipeline
    /// descriptors only accept the matching staged module.
    ///
    /// # Errors
    /// Compilation fails, or the source declares no `S` entry point.
    pub fn create_shader_as<S: crate::shader::ShaderStage>(
        &self,
        desc: &ShaderDesc<'_>,
    ) -> Result<ShaderModule<'d, S>> {
        self.create_shader(desc)?.view()
    }

    /// Create a compute shader (`[ngpu_compute]` / `cs_main`).
    ///
    /// # Errors
    /// As [`Self::create_shader_as`].
    pub fn create_compute_shader(
        &self,
        desc: &ShaderDesc<'_>,
    ) -> Result<ShaderModule<'d, crate::shader::ComputeStage>> {
        self.create_shader_as(desc)
    }

    /// Create a vertex shader (`[ngpu_vertex]` / `vs_main`).
    ///
    /// # Errors
    /// As [`Self::create_shader_as`].
    pub fn create_vertex_shader(
        &self,
        desc: &ShaderDesc<'_>,
    ) -> Result<ShaderModule<'d, crate::shader::VertexStage>> {
        self.create_shader_as(desc)
    }

    /// Create a fragment shader (`[ngpu_fragment]` / `fs_main`).
    ///
    /// # Errors
    /// As [`Self::create_shader_as`].
    pub fn create_fragment_shader(
        &self,
        desc: &ShaderDesc<'_>,
    ) -> Result<ShaderModule<'d, crate::shader::FragmentStage>> {
        self.create_shader_as(desc)
    }

    /// Create a mesh shader (`[ngpu_mesh]` / `mesh_main`).
    ///
    /// # Errors
    /// As [`Self::create_shader_as`].
    pub fn create_mesh_shader(
        &self,
        desc: &ShaderDesc<'_>,
    ) -> Result<ShaderModule<'d, crate::shader::MeshStage>> {
        self.create_shader_as(desc)
    }

    /// Create an amplification shader (`[ngpu_amplification]` / `amp_main`).
    ///
    /// # Errors
    /// As [`Self::create_shader_as`].
    pub fn create_amplification_shader(
        &self,
        _cap: AmplificationCap<'d>,
        desc: &ShaderDesc<'_>,
    ) -> Result<ShaderModule<'d, crate::shader::AmplificationStage>> {
        self.create_shader_as(desc)
    }

    /// Create a ray-generation shader (`[ngpu_raygen]` / `rgen_main`).
    ///
    /// # Errors
    /// As [`Self::create_shader_as`].
    pub fn create_raygen_shader(
        &self,
        desc: &ShaderDesc<'_>,
    ) -> Result<ShaderModule<'d, crate::shader::RayGenStage>> {
        self.create_shader_as(desc)
    }

    /// Create a miss shader (`[ngpu_miss]` / `rmiss_main`).
    ///
    /// # Errors
    /// As [`Self::create_shader_as`].
    pub fn create_miss_shader(
        &self,
        desc: &ShaderDesc<'_>,
    ) -> Result<ShaderModule<'d, crate::shader::MissStage>> {
        self.create_shader_as(desc)
    }

    /// Create a closest-hit shader (`[ngpu_closesthit]` / `rchit_main`).
    ///
    /// # Errors
    /// As [`Self::create_shader_as`].
    pub fn create_closest_hit_shader(
        &self,
        desc: &ShaderDesc<'_>,
    ) -> Result<ShaderModule<'d, crate::shader::ClosestHitStage>> {
        self.create_shader_as(desc)
    }

    /// Create a compute pipeline.
    ///
    /// # Errors
    /// Pipeline creation fails.
    pub fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_, 'd>,
    ) -> Result<ComputePipeline<'d>> {
        ComputePipeline::create(&self.runtime, desc)
    }

    /// Create a compute pipeline whose shader uses inline ray
    /// queries. The capability is proven once by `cap`; the plain
    /// [`Self::create_compute_pipeline`] rejects accel-slot
    /// shaders so ray query cannot bypass the token.
    ///
    /// # Errors
    /// Pipeline creation fails.
    pub fn create_ray_query_compute_pipeline(
        &self,
        cap: RayQueryCap<'d>,
        desc: &ComputePipelineDesc<'_, 'd>,
    ) -> Result<ComputePipeline<'d>> {
        ComputePipeline::create_ray_query(&self.runtime, cap, desc)
    }

    /// Ray-query compute pipeline with a proven binding signature.
    ///
    /// # Errors
    /// Signature mismatch, unknown declared slot, or creation fails.
    pub fn create_ray_query_compute_pipeline_typed<Sig: super::PipelineSignature<'d>>(
        &self,
        cap: RayQueryCap<'d>,
        desc: &ComputePipelineDesc<'_, 'd>,
    ) -> Result<ComputePipeline<'d, Sig>> {
        ComputePipeline::create_ray_query_typed(&self.runtime, cap, desc)
    }

    /// Create a compute pipeline with a proven binding signature.
    /// The signature is checked once against the shader's declared
    /// slots; typed `set_bindings` then needs no kind validation.
    ///
    /// # Errors
    /// Signature mismatch, unknown declared slot, or creation fails.
    pub fn create_compute_pipeline_typed<Sig: super::PipelineSignature<'d>>(
        &self,
        desc: &ComputePipelineDesc<'_, 'd>,
    ) -> Result<ComputePipeline<'d, Sig>> {
        ComputePipeline::create_typed(&self.runtime, desc)
    }

    /// The device pipeline cache, shared across clones. It
    /// retains nothing until the caller sets a capacity:
    /// `device.pipeline_cache().set_capacity(n)`.
    #[must_use]
    pub fn pipeline_cache(&self) -> PipelineCache<'d> {
        self.pipeline_cache.clone()
    }

    /// Create a compute pipeline through the device
    /// [`PipelineCache`]; equal descriptors (label excluded)
    /// return the retained pipeline.
    ///
    /// # Errors
    /// Pipeline creation fails.
    pub fn create_compute_pipeline_cached(
        &self,
        desc: &ComputePipelineDesc<'_, 'd>,
    ) -> Result<ComputePipeline<'d>> {
        self.pipeline_cache.get_or_create_compute(desc)
    }

    /// Create a render pipeline through the device
    /// [`PipelineCache`]; equal descriptors return the retained
    /// pipeline.
    ///
    /// # Errors
    /// Stage linking or pipeline creation fails.
    #[cfg(feature = "graphics")]
    pub fn create_render_pipeline_cached(
        &self,
        desc: &super::pipeline::RenderPipelineDesc<'_, 'd>,
    ) -> Result<super::pipeline::RenderPipeline<'d>> {
        self.pipeline_cache.get_or_create_render(desc)
    }

    /// Create a render pipeline.
    ///
    /// # Errors
    /// Stage linking or pipeline creation fails.
    #[cfg(feature = "graphics")]
    pub fn create_render_pipeline(
        &self,
        desc: &super::pipeline::RenderPipelineDesc<'_, 'd>,
    ) -> Result<super::pipeline::RenderPipeline<'d>> {
        super::pipeline::RenderPipeline::create(&self.runtime, desc)
    }

    /// Create a mesh-shader pipeline.
    ///
    /// # Errors
    /// Adapter lacks support or creation fails.
    #[cfg(feature = "graphics")]
    pub fn create_mesh_pipeline(
        &self,
        cap: MeshShadersCap<'d>,
        desc: &super::pipeline::MeshPipelineDesc<'_, 'd>,
    ) -> Result<super::pipeline::MeshPipeline<'d>> {
        if desc.amplification.is_some() {
            return Err(NgpuError::Validation(
                "amplification stage requires create_mesh_pipeline_with_amplification                  with an AmplificationCap"
                    .to_owned(),
            ));
        }
        super::pipeline::MeshPipeline::create(&self.runtime, cap, desc)
    }

    /// Create a mesh-shader pipeline with an amplification stage.
    /// Both capabilities are proven once by their tokens.
    ///
    /// # Errors
    /// Adapter lacks support or creation fails.
    #[cfg(feature = "graphics")]
    pub fn create_mesh_pipeline_with_amplification(
        &self,
        cap: MeshShadersCap<'d>,
        _amplification_cap: AmplificationCap<'d>,
        desc: &super::pipeline::MeshPipelineDesc<'_, 'd>,
    ) -> Result<super::pipeline::MeshPipeline<'d>> {
        super::pipeline::MeshPipeline::create(&self.runtime, cap, desc)
    }

    /// Create a ray-tracing pipeline.
    ///
    /// # Errors
    /// Adapter lacks support or creation fails.
    pub fn create_ray_tracing_pipeline(
        &self,
        cap: RayTracingPipelinesCap<'d>,
        desc: &crate::rt_pipeline::RayTracingPipelineDesc<'_, 'd>,
    ) -> Result<RayTracingPipeline<'d>> {
        RayTracingPipeline::create(&self.runtime, cap, desc)
    }

    /// Create an offscreen render target.
    ///
    /// # Errors
    /// Backend creation fails.
    #[cfg(feature = "graphics")]
    pub fn create_render_target(
        &self,
        desc: &super::pipeline::RenderTargetDesc,
    ) -> Result<super::pipeline::RenderTarget<'d>> {
        super::pipeline::RenderTarget::create(&self.runtime, desc)
    }

    /// Create a render target with compile-time color count `N`.
    ///
    /// # Errors
    /// Backend creation fails.
    #[cfg(feature = "graphics")]
    pub fn create_render_target_n<const N: usize>(
        &self,
        desc: &super::pipeline::RenderTargetDescN<N>,
    ) -> Result<super::pipeline::RenderTargetN<'d, N>> {
        super::pipeline::RenderTargetN::create(&self.runtime, desc)
    }

    /// Create a render pipeline with compile-time color count `N`.
    ///
    /// # Errors
    /// Stage linking or pipeline creation fails.
    #[cfg(feature = "graphics")]
    pub fn create_render_pipeline_n<const N: usize>(
        &self,
        desc: &super::pipeline::RenderPipelineDescN<'_, 'd, N>,
    ) -> Result<super::pipeline::RenderPipelineN<'d, N>> {
        super::pipeline::RenderPipelineN::create(&self.runtime, desc)
    }

    /// Create a render target without blocking on slot exhaustion;
    /// see [`Device`].
    ///
    /// # Errors
    /// Slots are exhausted ([`crate::api::NgpuError::SlotExhausted`]) or
    /// backend creation fails.
    #[cfg(feature = "graphics")]
    pub fn try_create_render_target(
        &self,
        desc: &super::pipeline::RenderTargetDesc,
    ) -> Result<super::pipeline::RenderTarget<'d>> {
        super::pipeline::RenderTarget::create_with_policy(&self.runtime, desc, SlotPolicy::Try)
    }

    /// Create a triangle-mesh BLAS.
    ///
    /// # Errors
    /// Adapter lacks support or sizes are invalid.
    pub fn create_blas(
        &self,
        cap: AccelCap<'d>,
        max_triangles: std::num::NonZeroU32,
        max_vertices: std::num::NonZeroU32,
        vertex_stride: u32,
    ) -> Result<AccelerationStructure<'d>> {
        AccelerationStructure::blas_triangles(
            &self.runtime,
            cap,
            max_triangles,
            max_vertices,
            vertex_stride,
        )
    }

    /// Create a BLAS without blocking on slot exhaustion; see
    /// [`Device`].
    ///
    /// # Errors
    /// As [`Self::create_blas`], plus
    /// [`crate::api::NgpuError::SlotExhausted`] instead of waiting.
    pub fn try_create_blas(
        &self,
        cap: AccelCap<'d>,
        max_triangles: std::num::NonZeroU32,
        max_vertices: std::num::NonZeroU32,
        vertex_stride: u32,
    ) -> Result<AccelerationStructure<'d>> {
        AccelerationStructure::blas_triangles_with_policy(
            &self.runtime,
            cap,
            max_triangles,
            max_vertices,
            vertex_stride,
            SlotPolicy::Try,
        )
    }

    /// Create a TLAS.
    ///
    /// # Errors
    /// Adapter lacks support or `max_instances` is 0.
    pub fn create_tlas(
        &self,
        cap: AccelCap<'d>,
        max_instances: std::num::NonZeroU32,
    ) -> Result<AccelerationStructure<'d>> {
        AccelerationStructure::tlas(&self.runtime, cap, max_instances)
    }

    /// Create a TLAS without blocking on slot exhaustion; see
    /// [`Device`].
    ///
    /// # Errors
    /// As [`Self::create_tlas`], plus
    /// [`crate::api::NgpuError::SlotExhausted`] instead of waiting.
    pub fn try_create_tlas(
        &self,
        cap: AccelCap<'d>,
        max_instances: std::num::NonZeroU32,
    ) -> Result<AccelerationStructure<'d>> {
        AccelerationStructure::tlas_with_policy(&self.runtime, cap, max_instances, SlotPolicy::Try)
    }

    /// Create a build-state-proven BLAS (`Blas<'static, Unbuilt>`).
    ///
    /// # Errors
    /// As [`Self::create_blas`].
    pub fn create_blas_typed(
        &self,
        cap: AccelCap<'d>,
        max_triangles: std::num::NonZeroU32,
        max_vertices: std::num::NonZeroU32,
        vertex_stride: u32,
    ) -> Result<Blas<'d, Unbuilt>> {
        Blas::triangles(
            &self.runtime,
            cap,
            max_triangles,
            max_vertices,
            vertex_stride,
        )
    }

    /// Create a build-state-proven TLAS (`Tlas<'static, Unbuilt>`).
    ///
    /// # Errors
    /// As [`Self::create_tlas`].
    pub fn create_tlas_typed(
        &self,
        cap: AccelCap<'d>,
        max_instances: std::num::NonZeroU32,
    ) -> Result<Tlas<'d, Unbuilt>> {
        Tlas::new(&self.runtime, cap, max_instances)
    }

    /// Create a command encoder. Ordinary encoders cannot record
    /// surface-image work; use `SurfaceFrame::create_encoder` for
    /// that, so the recording must submit before present.
    pub fn create_command_encoder(&self, label: Option<&str>) -> CommandEncoder<'d> {
        CommandEncoder::new(&self.runtime, label, Arc::clone(&self.mip_pipeline))
    }

    pub(super) fn create_command_encoder_for_frame<'f>(
        &self,
    ) -> super::encoder::FrameCommandEncoder<'d, 'f> {
        CommandEncoder::new(&self.runtime, None, Arc::clone(&self.mip_pipeline))
    }

    /// Start an upload batch: initial contents and host writes
    /// recorded into one submission instead of one synchronous
    /// submit + wait per resource.
    #[must_use]
    pub fn create_upload_batch(&self, label: Option<&str>) -> UploadBatch<'d> {
        UploadBatch {
            device: self.clone(),
            encoder: self.create_command_encoder(label),
        }
    }
}

/// Batched host uploads.
///
/// Record any number of initial buffer contents and
/// buffer/texture writes, then [`Self::finish`] and submit the
/// resulting [`CommandBuffer`] once; uploads ride that
/// submission's staging belt. Resources are usable by later
/// submissions in submission order (and by dispatches recorded
/// after the write in the same submission via
/// [`CommandEncoder::write_buffer`]).
pub struct UploadBatch<'d> {
    device: Device<'d>,
    encoder: CommandEncoder<'d>,
}

impl<'d> UploadBatch<'d> {
    /// Create a buffer and record its initial contents; size is
    /// `contents.len()`. Creation itself is pure CPU; the upload
    /// runs with the batch submission.
    ///
    /// # Errors
    /// `contents` is empty, or buffer creation fails. Upload
    /// validation errors surface from [`Self::finish`].
    pub fn create_buffer_init(&mut self, desc: &BufferInitDesc<'_>) -> Result<Buffer<'d>> {
        let size = std::num::NonZeroU64::new(
            u64::try_from(desc.contents.len()).map_err(|e| NgpuError::Validation(e.to_string()))?,
        )
        .ok_or_else(|| NgpuError::Validation("buffer contents must be non-empty".to_owned()))?;
        let buffer = self.device.create_buffer(&BufferDesc {
            label: desc.label,
            size,
            kind: desc.kind,
            usage: desc.usage,
        })?;
        self.encoder.write_buffer(&buffer, 0, desc.contents);
        Ok(buffer)
    }

    /// Record a host-data upload into an existing buffer.
    pub fn write_buffer(&mut self, buffer: &Buffer<'d>, offset: u64, data: &[u8]) {
        self.encoder.write_buffer(buffer, offset, data);
    }

    /// Record a host-data upload into a texture mip rectangle.
    pub fn write_texture(
        &mut self,
        texture: &Texture<'d>,
        data: &[u8],
        region: &TextureDataLayout,
    ) {
        self.encoder.write_texture(texture, data, region);
    }

    /// Record a host-data upload into a range-proven slice.
    pub fn write_slice<K: super::resource::BufferKindMarker>(
        &mut self,
        slice: &super::range::BufferSlice<'_, 'd, K>,
        data: &[u8],
    ) {
        self.encoder.write_slice(slice, data);
    }

    /// Record a host-data upload into a proven texture region.
    pub fn write_texture_region<K: super::resource::TextureKindMarker>(
        &mut self,
        region: &super::range::TextureRegion<'_, 'd, K>,
        data: &[u8],
    ) {
        self.encoder.write_texture_region(region, data);
    }

    /// Finish recording; submit the result on a [`Queue`].
    ///
    /// # Errors
    /// Returns the first invalid recording detected, if any.
    pub fn finish(self) -> Result<CommandBuffer<'d>> {
        self.encoder.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AddressMode, FilterMode};

    fn fixture() -> Device<'static> {
        Device::new_for_test((*crate::test_support::mock_runtime()).clone())
            .expect("mock device")
            .0
    }

    #[test]
    fn equal_descriptor_samplers_share_one_slot() {
        let device = fixture();
        let desc = SamplerDesc {
            mag_filter: FilterMode::Linear,
            ..SamplerDesc::default()
        };
        let first = device.create_sampler(&desc).unwrap();
        // A device clone shares the interning cache.
        let cloned = device.clone();
        drop(device);
        let second = cloned.try_create_sampler(&desc).unwrap();
        assert_eq!(second.bindless_id(), first.bindless_id());
        assert!(first.bindless_id().is_some());
    }

    #[test]
    fn different_descriptor_gets_its_own_slot() {
        let device = fixture();
        let first = device.create_sampler(&SamplerDesc::default()).unwrap();
        let other = device
            .create_sampler(&SamplerDesc {
                address_mode_u: AddressMode::Repeat,
                ..SamplerDesc::default()
            })
            .unwrap();
        assert_ne!(other.bindless_id(), first.bindless_id());
        // Float fields key on bits: a different LOD bound is a
        // different sampler even with all modes equal.
        let lod = device
            .create_sampler(&SamplerDesc {
                lod: crate::types::LodRange::new(0.0, 4.0).unwrap(),
                ..SamplerDesc::default()
            })
            .unwrap();
        assert_ne!(lod.bindless_id(), first.bindless_id());
    }

    #[test]
    fn sampler_is_recreated_after_every_clone_drops() {
        let device = fixture();
        let desc = SamplerDesc::default();
        let first_id = device.create_sampler(&desc).unwrap().bindless_id();
        // The weak entry must not keep the sampler alive: after
        // the drop above, recreation allocates again (a fresh
        // slot or a reused one, but a live sampler either way),
        // and interning resumes from the new instance.
        let recreated = device.create_sampler(&desc).unwrap();
        let again = device.create_sampler(&desc).unwrap();
        assert_eq!(again.bindless_id(), recreated.bindless_id());
        assert!(first_id.is_some());
    }
    /// Branded path execution: the only entry point runs a full
    /// create/record/submit/wait cycle inside `Device::with`.
    #[test]
    fn branded_path_executes_create_record_submit_wait() {
        let runtime = (*crate::test_support::mock_runtime()).clone();
        let result = Device::with(runtime, |device, queue| -> Result<()> {
            let buffer = device.create_buffer(&BufferDesc {
                label: Some("branded"),
                size: std::num::NonZeroU64::new(64).expect("non-zero"),
                kind: crate::types::BufferKindDesc::Scattered {
                    element_stride: Some(crate::types::nonzero_u32::<4>()),
                    placement: crate::types::MemoryPlacement::DeviceLocal,
                },
                usage: crate::types::BufferUsage::COPY_SRC | crate::types::BufferUsage::COPY_DST,
            })?;
            let shader = device.create_compute_shader(&ShaderDesc {
                label: Some("branded"),
                source: "import ngpu_std;\n[ngpu_compute]\n[numthreads(1, 1, 1)]\n\
                         void cs_main(Scattered<uint> data, ThreadId id) {}",
                gpu_types: &[],
            })?;
            let pipeline = device.create_compute_pipeline(&ComputePipelineDesc {
                label: Some("branded"),
                shader: &shader,
            })?;
            let id = buffer
                .bindless_id(crate::types::ResourceAccess::ReadWrite)
                .expect("bindless id");
            let mut encoder = device.create_command_encoder(Some("branded"));
            {
                let pass = encoder.begin_compute_pass(None);
                let mut pass = pass.set_pipeline(&pipeline);
                pass.set_bindings(&[id], crate::types::PushWords::EMPTY);
                pass.dispatch_workgroups(
                    crate::types::WorkgroupCount::ONE,
                    crate::types::WorkgroupCount::ONE,
                    crate::types::WorkgroupCount::ONE,
                );
            }
            let index = queue.submit([encoder.finish()?])?;
            queue.poll(crate::api::Maintain::WaitForSubmission(index))
        })
        .expect("device creation");
        result.expect("branded execution");
    }
}
