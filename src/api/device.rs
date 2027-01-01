//! Resource and pipeline creation entry point.

use super::Result;
use super::encoder::{CommandBuffer, CommandEncoder};
use super::pipeline::{ComputePipeline, ComputePipelineDesc, RayTracingPipeline};
use super::queue::Queue;
use super::resource::{
    Buffer, BufferDesc, BufferInitDesc, Sampler, ShaderDesc, Texture, TextureDataLayout,
    TextureDesc, backend_of,
};
use crate::accel::AccelerationStructure;
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::shader::ShaderModule;
use crate::types::{ExternalTextureDesc, SamplerDesc};
use std::sync::{Arc, OnceLock};

/// Logical device; clones share one runtime.
#[derive(Clone)]
pub struct Device {
    runtime: Runtime,
    /// Lazily created, shared across clones.
    mip_pipeline: Arc<OnceLock<ComputePipeline>>,
}

impl Device {
    /// Create a device and its submission [`Queue`] from `runtime`.
    ///
    /// # Errors
    /// Submission-context creation fails.
    pub fn new(runtime: Runtime) -> Result<(Self, Queue)> {
        let context = runtime.create_context()?;
        Ok((
            Self {
                runtime,
                mip_pipeline: Arc::new(OnceLock::new()),
            },
            Queue::new(context),
        ))
    }

    #[must_use]
    pub const fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// Create a buffer.
    ///
    /// # Errors
    /// `size` is 0 or backend creation fails.
    pub fn create_buffer(&self, desc: &BufferDesc<'_>) -> Result<Buffer> {
        Buffer::create(&self.runtime, desc)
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
    pub fn create_buffer_init_sync(&self, desc: &BufferInitDesc<'_>) -> Result<Buffer> {
        let size =
            u64::try_from(desc.contents.len()).map_err(|e| NgpuError::Validation(e.to_string()))?;
        let buffer = self.create_buffer(&BufferDesc {
            label: desc.label,
            size,
            kind: desc.kind,
            element_stride: desc.element_stride,
            flags: desc.flags,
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
    /// Width or height is 0, an sRGB format is combined with a storage kind
    /// (`Direct`/`DirectInterpolated`; sRGB has no typed UAV/storage view),
    /// or backend creation fails.
    pub fn create_texture(&self, desc: &TextureDesc<'_>) -> Result<Texture> {
        Texture::create(&self.runtime, desc)
    }

    /// Import an external single-plane image as a sampled texture.
    ///
    /// # Errors
    /// `EXTERNAL_TEXTURE` unsupported, plane count is not 1, or import fails.
    pub fn import_texture(&self, desc: &ExternalTextureDesc<'_>) -> Result<Texture> {
        let mut planes = self.import_planes(desc)?;
        match (planes.pop(), planes.is_empty()) {
            (Some(texture), true) => Ok(texture),
            _ => Err(NgpuError::Validation(
                "import_texture takes exactly one plane; use PlanarVideoFrame::from_external"
                    .to_owned(),
            )),
        }
    }

    /// Import an external image as one texture per plane.
    pub(crate) fn import_planes(&self, desc: &ExternalTextureDesc<'_>) -> Result<Vec<Texture>> {
        Texture::import_planes(&self.runtime, desc)
    }

    /// Create a sampler.
    ///
    /// # Errors
    /// Backend creation fails.
    pub fn create_sampler(&self, desc: &SamplerDesc) -> Result<Sampler> {
        Sampler::create(&self.runtime, desc)
    }

    /// Create a shader from Slang source.
    ///
    /// # Errors
    /// Compilation fails.
    pub fn create_shader(&self, desc: &ShaderDesc<'_>) -> Result<ShaderModule> {
        tracing::trace!(label = ?desc.label, "creating shader");
        ShaderModule::from_slang_with_gpu_types(&self.runtime, desc.source, desc.gpu_types)
    }

    /// Create a compute pipeline.
    ///
    /// # Errors
    /// Pipeline creation fails.
    pub fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> Result<ComputePipeline> {
        ComputePipeline::create(&self.runtime, desc)
    }

    /// Create a render pipeline.
    ///
    /// # Errors
    /// Stage linking or pipeline creation fails.
    #[cfg(feature = "graphics")]
    pub fn create_render_pipeline(
        &self,
        desc: &super::pipeline::RenderPipelineDesc<'_>,
    ) -> Result<super::pipeline::RenderPipeline> {
        super::pipeline::RenderPipeline::create(&self.runtime, desc)
    }

    /// Create a mesh-shader pipeline.
    ///
    /// # Errors
    /// Adapter lacks support or creation fails.
    #[cfg(feature = "graphics")]
    pub fn create_mesh_pipeline(
        &self,
        desc: &super::pipeline::MeshPipelineDesc<'_>,
    ) -> Result<super::pipeline::MeshPipeline> {
        super::pipeline::MeshPipeline::create(&self.runtime, desc)
    }

    /// Create a ray-tracing pipeline.
    ///
    /// # Errors
    /// Adapter lacks support or creation fails.
    pub fn create_ray_tracing_pipeline(
        &self,
        desc: &crate::rt_pipeline::RayTracingPipelineDesc<'_>,
    ) -> Result<RayTracingPipeline> {
        RayTracingPipeline::create(&self.runtime, desc)
    }

    /// Create an offscreen render target.
    ///
    /// # Errors
    /// Backend creation fails.
    #[cfg(feature = "graphics")]
    pub fn create_render_target(
        &self,
        desc: &super::pipeline::RenderTargetDesc,
    ) -> Result<super::pipeline::RenderTarget> {
        super::pipeline::RenderTarget::create(&self.runtime, desc)
    }

    /// Create a triangle-mesh BLAS.
    ///
    /// # Errors
    /// Adapter lacks support or sizes are invalid.
    pub fn create_blas(
        &self,
        max_triangles: u32,
        max_vertices: u32,
        vertex_stride: u32,
    ) -> Result<AccelerationStructure> {
        AccelerationStructure::blas_triangles(
            &self.runtime,
            max_triangles,
            max_vertices,
            vertex_stride,
        )
    }

    /// Create a TLAS.
    ///
    /// # Errors
    /// Adapter lacks support or `max_instances` is 0.
    pub fn create_tlas(&self, max_instances: u32) -> Result<AccelerationStructure> {
        AccelerationStructure::tlas(&self.runtime, max_instances)
    }

    /// Create a command encoder.
    #[must_use]
    pub fn create_command_encoder(&self, label: Option<&str>) -> CommandEncoder {
        CommandEncoder::new(&self.runtime, label, Arc::clone(&self.mip_pipeline))
    }

    /// Start an upload batch: initial contents and host writes
    /// recorded into one submission instead of one synchronous
    /// submit + wait per resource.
    #[must_use]
    pub fn create_upload_batch(&self, label: Option<&str>) -> UploadBatch {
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
pub struct UploadBatch {
    device: Device,
    encoder: CommandEncoder,
}

impl UploadBatch {
    /// Create a buffer and record its initial contents; size is
    /// `contents.len()`. Creation itself is pure CPU; the upload
    /// runs with the batch submission.
    ///
    /// # Errors
    /// `contents` is empty, or buffer creation fails. Upload
    /// validation errors surface from [`Self::finish`].
    pub fn create_buffer_init(&mut self, desc: &BufferInitDesc<'_>) -> Result<Buffer> {
        let size =
            u64::try_from(desc.contents.len()).map_err(|e| NgpuError::Validation(e.to_string()))?;
        let buffer = self.device.create_buffer(&BufferDesc {
            label: desc.label,
            size,
            kind: desc.kind,
            element_stride: desc.element_stride,
            flags: desc.flags,
        })?;
        self.encoder.write_buffer(&buffer, 0, desc.contents);
        Ok(buffer)
    }

    /// Record a host-data upload into an existing buffer.
    pub fn write_buffer(&mut self, buffer: &Buffer, offset: u64, data: &[u8]) {
        self.encoder.write_buffer(buffer, offset, data);
    }

    /// Record a host-data upload into a texture mip rectangle.
    pub fn write_texture(&mut self, texture: &Texture, data: &[u8], region: &TextureDataLayout) {
        self.encoder.write_texture(texture, data, region);
    }

    /// Finish recording; submit the result on a [`Queue`].
    ///
    /// # Errors
    /// Returns the first invalid recording detected, if any.
    pub fn finish(self) -> Result<CommandBuffer> {
        self.encoder.finish()
    }
}
