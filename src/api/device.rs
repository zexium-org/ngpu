//! 資源・パイプライン生成のエントリポイント。

use super::Result;
use super::encoder::CommandEncoder;
use super::pipeline::{ComputePipeline, ComputePipelineDesc, RayTracingPipeline};
use super::queue::Queue;
use super::resource::{
    Buffer, BufferDesc, BufferInitDesc, Sampler, ShaderDesc, Texture, TextureDesc, backend_of,
};
use crate::accel::AccelerationStructure;
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::shader::ShaderModule;
use crate::types::{ExternalTextureDesc, SamplerDesc};
use std::sync::{Arc, OnceLock};

/// 論理デバイス。複製は同一ランタイムへの参照。
#[derive(Clone)]
pub struct Device {
    runtime: Runtime,
    /// `generate_mipmaps` 用パイプライン。初回使用時に生成し、複製間で共有する。
    mip_pipeline: Arc<OnceLock<ComputePipeline>>,
}

impl Device {
    /// `runtime` から `Device` と、その提出コンテキストを担う [`Queue`] を作る。
    ///
    /// # Errors
    /// 提出コンテキストの作成に失敗した場合。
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

    /// 下層ランタイム。
    #[must_use]
    pub const fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// バッファを作る。
    ///
    /// # Errors
    /// `size` が 0、またはバックエンドが作成に失敗した場合。
    pub fn create_buffer(&self, desc: &BufferDesc<'_>) -> Result<Buffer> {
        Buffer::create(&self.runtime, desc)
    }

    /// 初期内容つきバッファを作る。サイズは `contents.len()`。
    ///
    /// # Errors
    /// `contents` が空、作成または書き込みに失敗した場合。
    pub fn create_buffer_init(&self, desc: &BufferInitDesc<'_>) -> Result<Buffer> {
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

    /// テクスチャを作る。
    ///
    /// # Errors
    /// 幅または高さが 0、またはバックエンドが作成に失敗した場合。
    pub fn create_texture(&self, desc: &TextureDesc<'_>) -> Result<Texture> {
        Texture::create(&self.runtime, desc)
    }

    /// 外部の単一プレーン画像を取り込み、sampled テクスチャとして返す。
    ///
    /// # Errors
    /// `EXTERNAL_TEXTURE` 未対応、プレーン数が 1 でない、またはバックエンドが取り込みに失敗した場合。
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

    /// 外部画像をプレーンごとのテクスチャとして取り込む。
    pub(crate) fn import_planes(&self, desc: &ExternalTextureDesc<'_>) -> Result<Vec<Texture>> {
        Texture::import_planes(&self.runtime, desc)
    }

    /// サンプラを作る。
    ///
    /// # Errors
    /// バックエンドが作成に失敗した場合。
    pub fn create_sampler(&self, desc: &SamplerDesc) -> Result<Sampler> {
        Sampler::create(&self.runtime, desc)
    }

    /// Slang ソースからシェーダーを作る。
    ///
    /// # Errors
    /// ソースのコンパイルに失敗した場合。
    pub fn create_shader(&self, desc: &ShaderDesc<'_>) -> Result<ShaderModule> {
        tracing::trace!(label = ?desc.label, "creating shader");
        ShaderModule::from_slang_with_gpu_types(&self.runtime, desc.source, desc.gpu_types)
    }

    /// コンピュートパイプラインを作る。
    ///
    /// # Errors
    /// パイプライン作成に失敗した場合。
    pub fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> Result<ComputePipeline> {
        ComputePipeline::create(&self.runtime, desc)
    }

    /// レンダーパイプラインを作る。
    ///
    /// # Errors
    /// ステージ連結またはパイプライン作成に失敗した場合。
    #[cfg(feature = "graphics")]
    pub fn create_render_pipeline(
        &self,
        desc: &super::pipeline::RenderPipelineDesc<'_>,
    ) -> Result<super::pipeline::RenderPipeline> {
        super::pipeline::RenderPipeline::create(&self.runtime, desc)
    }

    /// メッシュシェーダーパイプラインを作る。
    ///
    /// # Errors
    /// アダプターが非対応、または作成に失敗した場合。
    #[cfg(feature = "graphics")]
    pub fn create_mesh_pipeline(
        &self,
        desc: &super::pipeline::MeshPipelineDesc<'_>,
    ) -> Result<super::pipeline::MeshPipeline> {
        super::pipeline::MeshPipeline::create(&self.runtime, desc)
    }

    /// レイトレーシングパイプラインを作る。
    ///
    /// # Errors
    /// アダプターが非対応、または作成に失敗した場合。
    pub fn create_ray_tracing_pipeline(
        &self,
        desc: &crate::rt_pipeline::RayTracingPipelineDesc<'_>,
    ) -> Result<RayTracingPipeline> {
        RayTracingPipeline::create(&self.runtime, desc)
    }

    /// オフスクリーン描画先を作る。
    ///
    /// # Errors
    /// バックエンドが作成に失敗した場合。
    #[cfg(feature = "graphics")]
    pub fn create_render_target(
        &self,
        desc: &super::pipeline::RenderTargetDesc,
    ) -> Result<super::pipeline::RenderTarget> {
        super::pipeline::RenderTarget::create(&self.runtime, desc)
    }

    /// 三角形メッシュ用 BLAS を作る。
    ///
    /// # Errors
    /// アダプターが非対応、またはサイズが不正な場合。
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

    /// TLAS を作る。
    ///
    /// # Errors
    /// アダプターが非対応、または `max_instances` が 0 の場合。
    pub fn create_tlas(&self, max_instances: u32) -> Result<AccelerationStructure> {
        AccelerationStructure::tlas(&self.runtime, max_instances)
    }

    /// コマンドエンコーダを作る。
    #[must_use]
    pub fn create_command_encoder(&self, label: Option<&str>) -> CommandEncoder {
        CommandEncoder::new(&self.runtime, label, Arc::clone(&self.mip_pipeline))
    }
}
