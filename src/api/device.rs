//! Resource and pipeline creation entry point.
//!
//! One entry point per resource kind. Orthogonal choices are
//! arguments or type parameters, never separate entry points:
//! slot-exhaustion behavior is [`SlotPolicy`], the kind proof is
//! the descriptor's marker, the binding signature is `Sig`, ray
//! query is a [`RayQueryProof`] (`()` or a cap), amplification is
//! the mesh descriptor's `Amp` type, and caching is an optional
//! [`PipelineCache`] argument. Deleted forms and their
//! replacements: `try_create_*` is `SlotPolicy::NoWait`,
//! `create_*_typed` / `create_*_cached` /
//! `create_ray_query_*` are the `Sig` / cache / proof arguments
//! of the one entry point, `create_buffer_of` is
//! `BufferDesc::of`, stage-named shader creators are
//! `create_shader_as::<Stage>`, and `create_*_n` is the const
//! generic `N` of the render entry points.

use super::brand::{
    AccelCap, AmplificationCap, Brand, ExternalTextureCap, MeshShadersCap, RayQueryCap,
    RayQueryProof, RayTracingPipelinesCap,
};
use super::device::Queue;
use super::encoder::{CommandBuffer, CommandEncoder};
use super::error::Result;
use super::pipeline::PipelineCache;
use super::pipeline::PipelineSignature;
use super::pipeline::{ComputePipeline, ComputePipelineDesc, RayTracingPipeline};
use super::resource::{
    Buffer, BufferDesc, BufferInitDesc, BufferKindMarker, InterpolatedKind, Sampler, Texture,
    TextureDesc, TextureKindMarker,
};
use super::resource::{BufferSlice, TextureRegion};
use super::resource_impl::SamplerKey;
use super::resource_impl::WeakSampler;
use super::resource_impl::backend_of;
use crate::accel::{Blas, BlasDesc, Tlas, TlasDesc, Unbuilt};
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::shader::{ShaderDesc, ShaderModule, ShaderStage};
use crate::sync::MutexExt;
use crate::types::{ExternalTextureDesc, SamplerDesc};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// What a slot-consuming creation does when every bindless slot
/// is live or awaiting GPU retirement.
///
/// `Wait` blocks until pending submissions retire and retries,
/// failing with [`crate::api::error::SlotExhausted`] only when no
/// in-flight retirement can free slots (destroy live resources
/// instead). `NoWait` never blocks and reports exhaustion
/// immediately with `retry_after` hints.
///
/// The waiting form must not be called from submission-worker
/// threads or completion/signal callbacks: the retirement it
/// waits for may be queued behind the callback itself. Waiting
/// has no fairness guarantee; a blocked creator races other
/// creators for freed slots and may wait through several
/// retirements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotPolicy {
    /// Wait for a slot to retire when none is free.
    Wait,
    /// Fail with `SlotExhausted` when no slot is free.
    NoWait,
}

impl SlotPolicy {
    pub(super) const fn runtime(self) -> crate::runtime::SlotPolicy {
        match self {
            Self::Wait => crate::runtime::SlotPolicy::Wait,
            Self::NoWait => crate::runtime::SlotPolicy::Try,
        }
    }
}

/// Command encoder creation descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CommandEncoderDesc<'a> {
    /// Optional label.
    pub label: Option<&'a str>,
}

/// Upload batch creation descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UploadBatchDesc<'a> {
    /// Optional label.
    pub label: Option<&'a str>,
}

/// Logical device; clones share one runtime.
///
/// Slot-consuming creation (`create_buffer`, `create_texture`,
/// `import_texture`, `create_sampler`, `create_blas`,
/// `create_tlas`, `create_render_target`, and pool/arena/
/// capacity creation on a miss) takes a [`SlotPolicy`]; see it
/// for the waiting contract. Indirect creation (upload batches,
/// texture pools, video import) inherits the policy it was
/// given.
#[derive(Clone)]
pub struct Device<'d> {
    runtime: Runtime,
    _brand: Brand<'d>,
    /// Lazily created, shared across clones.
    mip_pipeline: Arc<OnceLock<ComputePipeline<'d, crate::api::pipeline::AnySignature>>>,
    /// Interned samplers by descriptor, weakly held: an entry
    /// lives only while some clone of its sampler does.
    samplers: Arc<Mutex<HashMap<SamplerKey, WeakSampler>>>,
}

impl Device<'_> {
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
        f: impl for<'d> FnOnce(Device<'d>, Queue<'d>) -> R,
    ) -> Result<R> {
        let (device, queue) = Self::new_branded(runtime)?;
        Ok(f(device, queue))
    }

    fn new_branded<'e>(runtime: Runtime) -> Result<(Device<'e>, Queue<'e>)> {
        let context = runtime.create_context()?;
        Ok((
            Device {
                runtime,
                _brand: Brand::new(),
                mip_pipeline: Arc::new(OnceLock::new()),
                samplers: Arc::new(Mutex::new(HashMap::new())),
            },
            Queue::new(context),
        ))
    }
}

impl<'d> Device<'d> {
    fn features(&self) -> crate::runtime::RuntimeFeatures {
        self.runtime.capabilities().features
    }

    /// Capability token for inline ray queries, if supported.
    #[must_use]
    pub fn capability_ray_query(&self) -> Option<RayQueryCap<'d>> {
        self.features()
            .contains(crate::runtime::RuntimeFeatures::RAY_QUERY)
            .then(RayQueryCap::new)
    }

    /// Capability token for ray-tracing pipelines, if supported.
    #[must_use]
    pub fn capability_ray_tracing_pipelines(&self) -> Option<RayTracingPipelinesCap<'d>> {
        self.features()
            .contains(crate::runtime::RuntimeFeatures::RAY_TRACING_PIPELINES)
            .then(RayTracingPipelinesCap::new)
    }

    /// Capability token for mesh shaders, if supported.
    #[must_use]
    pub fn capability_mesh_shaders(&self) -> Option<MeshShadersCap<'d>> {
        self.features()
            .contains(crate::runtime::RuntimeFeatures::MESH_SHADERS)
            .then(MeshShadersCap::new)
    }

    /// Capability token for amplification (task) shaders, if supported.
    #[must_use]
    pub fn capability_amplification(&self) -> Option<AmplificationCap<'d>> {
        self.features()
            .contains(crate::runtime::RuntimeFeatures::AMPLIFICATION_SHADERS)
            .then(AmplificationCap::new)
    }

    /// Capability token for external texture import, if supported.
    #[must_use]
    pub fn capability_external_texture(&self) -> Option<ExternalTextureCap<'d>> {
        self.features()
            .contains(crate::runtime::RuntimeFeatures::EXTERNAL_TEXTURE)
            .then(ExternalTextureCap::new)
    }

    /// Capability token for acceleration structures: ray query,
    /// ray-tracing pipelines, or both.
    #[must_use]
    pub fn capability_accel(&self) -> Option<AccelCap<'d>> {
        self.features()
            .intersects(
                crate::runtime::RuntimeFeatures::RAY_QUERY
                    | crate::runtime::RuntimeFeatures::RAY_TRACING_PIPELINES,
            )
            .then(AccelCap::new)
    }

    #[must_use]
    /// The shared runtime behind this device.
    pub const fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// Create a buffer. The descriptor's marker `K` is the kind
    /// proof of the result; `AnyBufferKind` is the erased form.
    ///
    /// # Errors
    /// Slots are exhausted under `policy`
    /// ([`crate::api::error::NgpuError::SlotExhausted`]) or backend
    /// creation fails.
    pub fn create_buffer<K: BufferKindMarker>(
        &self,
        policy: SlotPolicy,
        desc: &BufferDesc<'_, K>,
    ) -> Result<Buffer<'d, K>> {
        Buffer::create_with_policy(&self.runtime, desc, policy.runtime())
    }

    /// Create a buffer with initial contents, blocking until the
    /// upload completes; size is `contents.len()`. The
    /// descriptor's marker `K` is the kind proof of the result.
    ///
    /// Synchronous: one submit + wait. Prefer
    /// [`UploadBatch::create_buffer_init`] to batch initial
    /// uploads into a submission.
    ///
    /// # Errors
    /// `contents` is empty, slots are exhausted under `policy`,
    /// or creation/write fails.
    pub fn create_buffer_init_sync<K: BufferKindMarker>(
        &self,
        policy: SlotPolicy,
        desc: &BufferInitDesc<'_, K>,
    ) -> Result<Buffer<'d, K>> {
        let size = std::num::NonZeroU64::new(
            u64::try_from(desc.contents.len()).map_err(|e| NgpuError::Validation(e.to_string()))?,
        )
        .ok_or_else(|| NgpuError::Validation("buffer contents must be non-empty".to_owned()))?;
        let buffer = self.create_buffer(
            policy,
            &BufferDesc {
                label: desc.label,
                size,
                kind: desc.kind,
                usage: desc.usage,
            },
        )?;
        let written = {
            let backend = backend_of(&self.runtime);
            backend.write_buffer(buffer.raw(), 0, desc.contents)
        };
        written.map_err(crate::error::NgpuError::from_backend)?;
        Ok(buffer)
    }

    /// Create a texture. The descriptor's marker `K` is the kind
    /// proof of the result; `AnyTextureKind` is the erased form.
    ///
    /// # Errors
    /// Slots are exhausted under `policy`, or backend creation
    /// fails. (An sRGB storage texture cannot be expressed:
    /// storage kinds carry `StorageFormat`.)
    pub fn create_texture<K: TextureKindMarker>(
        &self,
        policy: SlotPolicy,
        desc: &TextureDesc<'_, K>,
    ) -> Result<Texture<'d, K>> {
        Texture::create_with_policy(&self.runtime, desc, policy.runtime())
    }

    /// Import an external single-plane image as a sampled texture.
    ///
    /// When `desc.acquire` is set, this waits unboundedly for the
    /// producer to signal it; a producer that never signals blocks
    /// the import.
    ///
    /// # Errors
    /// Slots are exhausted under `policy`, or import fails.
    pub fn import_texture(
        &self,
        policy: SlotPolicy,
        cap: ExternalTextureCap<'d>,
        desc: &ExternalTextureDesc<'_, 1>,
    ) -> Result<Texture<'d, InterpolatedKind>> {
        let [texture] = Texture::<'d, InterpolatedKind>::import_planes_with_policy(
            &self.runtime,
            cap,
            desc,
            policy.runtime(),
        )?;
        Ok(texture)
    }

    /// Import an external image as one texture per plane.
    pub(crate) fn import_planes<const PLANES: usize>(
        &self,
        policy: SlotPolicy,
        cap: ExternalTextureCap<'d>,
        desc: &ExternalTextureDesc<'_, PLANES>,
    ) -> Result<[Texture<'d, InterpolatedKind>; PLANES]> {
        Texture::<'d, InterpolatedKind>::import_planes_with_policy(
            &self.runtime,
            cap,
            desc,
            policy.runtime(),
        )
    }

    /// Create a sampler, interned by descriptor: while any clone
    /// of an equal-descriptor sampler is alive, this returns that
    /// same sampler (same bindless slot) instead of allocating a
    /// new one; `label` is not part of the interning key, so on a
    /// hit the first creator's label remains. Once every clone
    /// drops, the next call recreates.
    /// An interned hit needs no new slot and succeeds even when
    /// slots are exhausted.
    ///
    /// # Errors
    /// Slots are exhausted under `policy`
    /// ([`crate::api::error::NgpuError::SlotExhausted`]) or backend
    /// creation fails.
    pub fn create_sampler(
        &self,
        policy: SlotPolicy,
        desc: &SamplerDesc<'_>,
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
        let created = Sampler::create_with_policy(&self.runtime, desc, policy.runtime())?;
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

    /// Create a shader proven to provide stage `S`; pipeline
    /// descriptors only accept the matching staged module.
    /// `S = Unstaged` is the erased form: the module may hold
    /// several entry points, narrowed later with
    /// [`ShaderModule::stage`]. Amplification modules are created
    /// the same way; the capability is enforced where the stage
    /// is used, in the mesh pipeline descriptor.
    ///
    /// # Errors
    /// Compilation fails, or the source declares no `S` entry point.
    pub fn create_shader_as<S: ShaderStage>(
        &self,
        desc: &ShaderDesc<'_>,
    ) -> Result<ShaderModule<'d, S>> {
        tracing::trace!(label = ?desc.label, "creating shader");
        ShaderModule::from_slang_with_gpu_types(&self.runtime, desc.source, desc.gpu_types)?.stage()
    }

    /// Create a compute pipeline.
    ///
    /// `Sig` is the binding signature proven once against the
    /// shader's declared slots (`AnySignature` validates at
    /// record time); `proof` is `()` or a [`RayQueryCap`] for
    /// shaders using inline ray queries (the `()` form rejects
    /// acceleration-structure slots, so ray query cannot bypass
    /// the token); `cache`, when given, retains the pipeline by
    /// descriptor and returns the retained one on a hit. All
    /// three compose: a cached, typed, ray-query pipeline is one
    /// call.
    ///
    /// # Errors
    /// Signature mismatch, unknown declared slot, ray-query slot
    /// without the cap, or pipeline creation fails.
    pub fn create_compute_pipeline<Sig: PipelineSignature<'d>, P: RayQueryProof<'d>>(
        &self,
        proof: P,
        cache: Option<&PipelineCache<'d>>,
        desc: &ComputePipelineDesc<'d, '_>,
    ) -> Result<ComputePipeline<'d, Sig>> {
        let erased = match cache {
            Some(cache) => {
                cache.compute(desc, || ComputePipeline::create(&self.runtime, proof, desc))?
            }
            None => ComputePipeline::create(&self.runtime, proof, desc)?,
        };
        erased.prove_signature()
    }

    /// Create a render pipeline with compile-time color count
    /// `N`. `Sig` and `cache` compose as in
    /// [`Self::create_compute_pipeline`].
    ///
    /// # Errors
    /// Signature mismatch, stage linking, or pipeline creation
    /// fails.
    #[cfg(feature = "graphics")]
    pub fn create_render_pipeline<Sig: PipelineSignature<'d>, const N: usize>(
        &self,
        cache: Option<&PipelineCache<'d>>,
        desc: &super::pipeline::RenderPipelineDesc<'d, '_, N>,
    ) -> Result<super::pipeline::RenderPipeline<'d, N, Sig>> {
        let erased = match cache {
            Some(cache) => cache.render(desc, || {
                super::pipeline::AnyRenderPipeline::create::<N>(&self.runtime, desc)
            })?,
            None => super::pipeline::AnyRenderPipeline::create::<N>(&self.runtime, desc)?,
        };
        let typed = super::pipeline::RenderPipeline::<'d, N, crate::api::pipeline::AnySignature>::try_from_erased(erased).ok_or_else(|| {
            NgpuError::Validation("cached render pipeline color count mismatch".to_owned())
        })?;
        // Prove the signature on the erased form, then re-narrow:
        // the count was just established, so it cannot fail.
        let proven = typed.erase_count().prove_signature::<Sig>()?;
        super::pipeline::RenderPipeline::<'d, N, Sig>::try_from_erased(proven).ok_or_else(|| {
            NgpuError::Validation("cached render pipeline color count mismatch".to_owned())
        })
    }

    /// Create a mesh-shader pipeline. The amplification choice is
    /// the descriptor's `Amp` type (`NoAmplification` or
    /// `WithAmplification` carrying its cap); `Sig` and `cache`
    /// compose as in [`Self::create_compute_pipeline`].
    ///
    /// # Errors
    /// Signature mismatch, adapter lacks support, or creation
    /// fails.
    #[cfg(feature = "graphics")]
    pub fn create_mesh_pipeline<'a, Sig: PipelineSignature<'d>, Amp>(
        &self,
        cap: MeshShadersCap<'d>,
        cache: Option<&PipelineCache<'d>>,
        desc: &super::pipeline::MeshPipelineDesc<'d, 'a, Amp>,
    ) -> Result<super::pipeline::MeshPipeline<'d, Sig>>
    where
        Amp: super::pipeline::AmplificationOption<'d, 'a>,
    {
        let erased = match cache {
            Some(cache) => cache.mesh(desc, || {
                super::pipeline::MeshPipeline::create(&self.runtime, cap, desc)
            })?,
            None => super::pipeline::MeshPipeline::create(&self.runtime, cap, desc)?,
        };
        erased.prove_signature()
    }

    /// Create a ray-tracing pipeline. `Sig` and `cache` compose
    /// as in [`Self::create_compute_pipeline`].
    ///
    /// # Errors
    /// Signature mismatch, adapter lacks support, or creation
    /// fails.
    pub fn create_ray_tracing_pipeline<Sig: PipelineSignature<'d>>(
        &self,
        cap: RayTracingPipelinesCap<'d>,
        cache: Option<&PipelineCache<'d>>,
        desc: &crate::rt_pipeline::RayTracingPipelineDesc<'d, '_>,
    ) -> Result<RayTracingPipeline<'d, Sig>> {
        let erased = match cache {
            Some(cache) => cache.ray_tracing(desc, || {
                RayTracingPipeline::create(&self.runtime, cap, desc)
            })?,
            None => RayTracingPipeline::create(&self.runtime, cap, desc)?,
        };
        erased.prove_signature()
    }

    /// Create an offscreen render target with compile-time color
    /// count `N`.
    ///
    /// # Errors
    /// Slots are exhausted under `policy`, or backend creation
    /// fails.
    #[cfg(feature = "graphics")]
    pub fn create_render_target<const N: usize>(
        &self,
        policy: SlotPolicy,
        desc: &super::pipeline::RenderTargetDesc<'_, N>,
    ) -> Result<super::pipeline::RenderTarget<'d, N>> {
        super::pipeline::RenderTarget::create(&self.runtime, policy.runtime(), desc)
    }

    /// Create a build-state-proven BLAS (`Blas<'d, Unbuilt>`).
    /// Erase with `erase_state()` for heterogeneous storage.
    ///
    /// # Errors
    /// Adapter lacks support, sizes are invalid, or slots are
    /// exhausted under `policy`.
    pub fn create_blas(
        &self,
        policy: SlotPolicy,
        cap: AccelCap<'d>,
        desc: &BlasDesc<'_>,
    ) -> Result<Blas<'d, Unbuilt>> {
        Blas::triangles(&self.runtime, policy.runtime(), cap, desc)
    }

    /// Create a build-state-proven TLAS (`Tlas<'d, Unbuilt>`).
    ///
    /// # Errors
    /// Adapter lacks support, or slots are exhausted under
    /// `policy`.
    pub fn create_tlas(
        &self,
        policy: SlotPolicy,
        cap: AccelCap<'d>,
        desc: &TlasDesc<'_>,
    ) -> Result<Tlas<'d, Unbuilt>> {
        Tlas::new(&self.runtime, policy.runtime(), cap, desc)
    }

    /// Create a command encoder. Ordinary encoders cannot record
    /// surface-image work; use `SurfaceFrame::encoder` for that,
    /// so the recording must submit before present.
    pub fn create_command_encoder(&self, desc: &CommandEncoderDesc<'_>) -> CommandEncoder<'d> {
        CommandEncoder::new(&self.runtime, desc.label, Arc::clone(&self.mip_pipeline))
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
    pub fn create_upload_batch(&self, desc: &UploadBatchDesc<'_>) -> UploadBatch<'d> {
        UploadBatch {
            device: self.clone(),
            encoder: self.create_command_encoder(&CommandEncoderDesc { label: desc.label }),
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
/// [`CommandEncoder::write_buffer`](super::encoder::CommandEncoder::write_buffer)).
pub struct UploadBatch<'d> {
    device: Device<'d>,
    encoder: CommandEncoder<'d>,
}

impl<'d> UploadBatch<'d> {
    /// Create a buffer and record its initial contents; size is
    /// `contents.len()`. Creation itself is pure CPU; the upload
    /// runs with the batch submission. The descriptor's marker
    /// `K` is the kind proof of the result.
    ///
    /// # Errors
    /// `contents` is empty, slots are exhausted under `policy`,
    /// or buffer creation fails. Upload validation errors surface
    /// from [`Self::finish`].
    pub fn create_buffer_init<K: BufferKindMarker>(
        &mut self,
        policy: SlotPolicy,
        desc: &BufferInitDesc<'_, K>,
    ) -> Result<Buffer<'d, K>> {
        let size = std::num::NonZeroU64::new(
            u64::try_from(desc.contents.len()).map_err(|e| NgpuError::Validation(e.to_string()))?,
        )
        .ok_or_else(|| NgpuError::Validation("buffer contents must be non-empty".to_owned()))?;
        let buffer = self.device.create_buffer(
            policy,
            &BufferDesc {
                label: desc.label,
                size,
                kind: desc.kind,
                usage: desc.usage,
            },
        )?;
        let slice = BufferSlice::whole(&buffer);
        self.encoder.write_buffer(&slice, desc.contents);
        Ok(buffer)
    }

    /// Record a host-data upload into a range-proven slice;
    /// `data` must fill the slice exactly.
    pub fn write_buffer<K: BufferKindMarker>(
        &mut self,
        slice: &BufferSlice<'d, '_, K, 1>,
        data: impl Into<Arc<[u8]>>,
    ) {
        self.encoder.write_buffer(slice, data);
    }

    /// Record a host-data upload into a proven texture region;
    /// `data` must be exactly the region's byte size.
    pub fn write_texture<K: TextureKindMarker>(
        &mut self,
        region: &TextureRegion<'d, '_, K>,
        data: impl Into<Arc<[u8]>>,
    ) {
        self.encoder.write_texture(region, data);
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
    use crate::api::encoder::ComputePassDesc;
    use crate::shader::ComputeStage;
    use crate::types::{AddressMode, FilterMode};

    fn fixture<R>(f: impl for<'d> FnOnce(Device<'d>) -> R) -> R {
        crate::test_support::with_mock_device(|device, _queue| f(device))
    }

    #[test]
    fn equal_descriptor_samplers_share_one_slot() {
        fixture(|device| {
            let desc = SamplerDesc {
                mag_filter: FilterMode::Linear,
                ..SamplerDesc::default()
            };
            let first = device.create_sampler(SlotPolicy::Wait, &desc).unwrap();
            // A device clone shares the interning cache.
            let cloned = device.clone();
            drop(device);
            let second = cloned.create_sampler(SlotPolicy::NoWait, &desc).unwrap();
            assert_eq!(second.bindless_id(), first.bindless_id());
            assert!(first.bindless_id().is_some());
        });
    }

    #[test]
    fn different_descriptor_gets_its_own_slot() {
        fixture(|device| {
            let first = device
                .create_sampler(SlotPolicy::Wait, &SamplerDesc::default())
                .unwrap();
            let other = device
                .create_sampler(
                    SlotPolicy::Wait,
                    &SamplerDesc {
                        address_mode_u: AddressMode::Repeat,
                        ..SamplerDesc::default()
                    },
                )
                .unwrap();
            assert_ne!(other.bindless_id(), first.bindless_id());
            // Float fields key on bits: a different LOD bound is a
            // different sampler even with all modes equal.
            let lod = device
                .create_sampler(
                    SlotPolicy::Wait,
                    &SamplerDesc {
                        lod: crate::types::LodRange::new(0.0, 4.0).unwrap(),
                        ..SamplerDesc::default()
                    },
                )
                .unwrap();
            assert_ne!(lod.bindless_id(), first.bindless_id());
        });
    }

    #[test]
    fn sampler_is_recreated_after_every_clone_drops() {
        fixture(|device| {
            let desc = SamplerDesc::default();
            let first_id = device
                .create_sampler(SlotPolicy::Wait, &desc)
                .unwrap()
                .bindless_id();
            // The weak entry must not keep the sampler alive: after
            // the drop above, recreation allocates again (a fresh
            // slot or a reused one, but a live sampler either way),
            // and interning resumes from the new instance.
            let recreated = device.create_sampler(SlotPolicy::Wait, &desc).unwrap();
            let again = device.create_sampler(SlotPolicy::Wait, &desc).unwrap();
            assert_eq!(again.bindless_id(), recreated.bindless_id());
            assert!(first_id.is_some());
        });
    }
    /// Branded path execution: the only entry point runs a full
    /// create/record/submit/wait cycle inside `Device::with`.
    #[test]
    fn branded_path_executes_create_record_submit_wait() {
        let runtime = (*crate::test_support::mock_runtime()).clone();
        let result = Device::with(runtime, |device, queue| -> Result<()> {
            let buffer = device.create_buffer(
                SlotPolicy::Wait,
                &BufferDesc {
                    label: Some("branded"),
                    size: std::num::NonZeroU64::new(64).expect("non-zero"),
                    kind: crate::api::resource::ScatteredKind {
                        element_stride: Some(crate::types::nonzero_u32::<4>()),
                        placement: crate::types::MemoryPlacement::DeviceLocal,
                    },
                    usage: crate::types::BufferUsage::COPY_SRC
                        | crate::types::BufferUsage::COPY_DST,
                },
            )?;
            let shader = device.create_shader_as::<ComputeStage>(&ShaderDesc {
                label: Some("branded"),
                source: "import ngpu_std;\n[ngpu_compute]\n[numthreads(1, 1, 1)]\n\
                         void cs_main(Scattered<uint> data, ThreadId id) {}",
                gpu_types: &[],
            })?;
            let pipeline = device
                .create_compute_pipeline::<crate::api::pipeline::AnySignature, _>(
                    (),
                    None,
                    &ComputePipelineDesc {
                        label: Some("branded"),
                        shader: &shader,
                    },
                )?;
            let id = buffer
                .bindless_id(crate::types::ResourceAccess::ReadWrite)
                .expect("bindless id");
            let mut encoder = device.create_command_encoder(&CommandEncoderDesc {
                label: Some("branded"),
            });
            {
                let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
                let mut pass = pass.set_pipeline(&pipeline);
                pass.set_bindings(&[id], crate::types::PushWords::EMPTY);
                pass.dispatch_workgroups(
                    crate::types::WorkgroupCount::ONE,
                    crate::types::WorkgroupCount::ONE,
                    crate::types::WorkgroupCount::ONE,
                );
            }
            let index = queue.submit([encoder.finish()?])?;
            queue.poll(crate::api::device::Maintain::WaitForSubmission(index))
        })
        .expect("device creation");
        result.expect("branded execution");
    }
}
