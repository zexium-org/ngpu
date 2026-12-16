//! `wgpu` 風の薄型公開 API。`backend::GpuBackend` を直接駆動する。
//!
//! 記録は順序保存のみ。DAG 解析・ハッシュ計算・バリア推論は行わない。
//! 資源参照は [`BindlessId`] を push constants の user words として渡す。

mod device;
mod encoder;
mod pipeline;
mod queue;
mod resource;
#[cfg(feature = "graphics")]
mod surface;

pub use crate::shader::ShaderModule;
pub use device::Device;
pub use encoder::{
    AccelBuild, Access, CommandBuffer, CommandEncoder, ComputePass, RayTracingPass,
    ResourceBarrier, Stage, TextureCopyRegion, Usage,
};
#[cfg(feature = "graphics")]
pub use encoder::{ColorAttachment, RenderPass, RenderPassDesc};
pub use pipeline::{ComputePipeline, ComputePipelineDesc, RayTracingPipeline};
#[cfg(feature = "graphics")]
pub use pipeline::{RenderPipeline, RenderPipelineDesc, RenderTarget, RenderTargetDesc};
pub use queue::{Maintain, Queue, SubmissionIndex};
pub(crate) use resource::lock_backend;
pub use resource::{
    BindlessId, Buffer, BufferDesc, BufferInitDesc, Sampler, ShaderDesc, Texture,
    TextureDataLayout, TextureDesc,
};
#[cfg(feature = "graphics")]
pub use surface::{Surface, SurfaceFrame};

/// 公開 API 共通の結果型。
pub type Result<T> = std::result::Result<T, crate::NgpuError>;
