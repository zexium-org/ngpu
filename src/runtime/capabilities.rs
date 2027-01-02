use super::partition::ComputePartitionSplit;
use crate::types::{BufferResizeCost, TextureFormat};
use bitflags::bitflags;

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    /// Optional device features; capability tokens prove individual features.
    pub struct RuntimeFeatures: u16 {
        /// CPU-readable scattered buffers readable without GPU copy (Vulkan/Metal).
        const ZERO_COPY_STORAGE_READBACK = 1 << 0;
        /// `hint_unused_above` can return physical memory.
        const BUFFER_DECOMMIT = 1 << 1;
        /// Deferred host writes/waits apply before GPU execute; enables
        /// nonblocking reuse instead of a coarse `begin_frame` wait.
        const HOST_SIDECAR_ON_SUBMIT_WORKER = 1 << 2;
        /// Upload partition may fuse with the next compute partition (Metal).
        const FUSE_UPLOAD_WITH_COMPUTE_PARTITIONS = 1 << 3;
        /// Inline ray queries and acceleration structures.
        const RAY_QUERY = 1 << 4;
        /// Ray-tracing pipelines (not Metal; use [`Self::RAY_QUERY`]).
        const RAY_TRACING_PIPELINES = 1 << 5;
        /// Mesh shaders and mesh dispatch.
        const MESH_SHADERS = 1 << 6;
        /// Amplification shaders; [`crate::api::pipeline::MeshPipelineDesc::amplification`] may be set.
        const AMPLIFICATION_SHADERS = 1 << 7;
        /// External image import without copying.
        const EXTERNAL_TEXTURE = 1 << 8;
        /// Hardware sampler YCbCr conversion (multiplanar image sampled
        /// straight to RGB). Clear on every backend today. Vulkan
        /// (`VK_KHR_sampler_ycbcr_conversion`) conversion is baked into an
        /// immutable sampler in a descriptor set layout and needs a
        /// combined image-sampler over a multiplanar view, per
        /// format/model/range conversion objects, and format-feature
        /// queries; the bindless heap holds separate texture and sampler
        /// arrays updated after bind, so it cannot express that, and
        /// external import exposes per-plane views only. DX12 and Metal
        /// have no sampler-level equivalent (plane SRVs / `IOSurface` plane
        /// textures; conversion lives in separate video-processor APIs).
        /// Use the manual shader path in [`crate::api::video`] instead;
        /// see [`crate::api::video::YcbcrConversion`].
        const YCBCR_SAMPLER = 1 << 9;
    }
}

#[derive(Debug, Clone)]
/// Adapter-reported limits, formats, and optional features.
pub struct RuntimeCapabilities {
    /// Preferred swapchain format.
    pub preferred_surface_format: TextureFormat,

    /// Preferred offscreen format.
    pub preferred_render_target_format: TextureFormat,

    /// Formats usable for surface presentation.
    pub supported_surface_formats: Vec<TextureFormat>,

    /// Formats usable as render-target attachments.
    pub supported_render_target_formats: Vec<TextureFormat>,

    /// Optional features supported by the adapter.
    pub features: RuntimeFeatures,

    /// How costly in-place buffer resize (`resize_to`) is on this device.
    pub buffer_resize_cost: BufferResizeCost,

    /// Sparse / tile page size when the backend knows it (DX12 tile
    /// size, Vulkan measured sparse block size after device
    /// creation, Metal host page size); `None` when unknown or not
    /// applicable. Informational, for aligning resize hints: no
    /// placeholder value is ever reported.
    pub buffer_page_size: Option<std::num::NonZeroU64>,

    /// Partition subdivision: backend default on [`super::Adapter`]; descriptor then
    /// env override on [`super::Runtime`].
    pub compute_partition_split: ComputePartitionSplit,

    /// Fixed subgroup width with consecutive invocations, else `None`.
    pub subgroup_width: Option<std::num::NonZeroU32>,

    /// Bytes one storage binding addresses; `u64::MAX` if unbounded.
    /// Larger buffers bind through windows.
    pub storage_binding_range: u64,

    /// Alignment a storage-binding window offset must satisfy
    /// (Vulkan `minStorageBufferOffsetAlignment`); 1 where window
    /// offsets are unconstrained (DX12/Metal/mock). A requested
    /// [`super::RuntimeDesc::storage_binding_range`] must be a
    /// multiple of twice this, so half-range window steps stay aligned.
    pub storage_binding_alignment: u64,

    pub(crate) sample_support: crate::types::SampleSupport,
}

impl RuntimeCapabilities {
    /// Sample counts usable for render targets of `format`, including the depth buffer.
    #[must_use]
    pub fn supported_sample_counts(&self, format: TextureFormat) -> crate::types::SampleCounts {
        self.sample_support.get(format)
    }
}

impl Default for RuntimeCapabilities {
    fn default() -> Self {
        Self {
            preferred_surface_format: TextureFormat::Bgra8UnormSrgb,
            preferred_render_target_format: TextureFormat::Rgba8Unorm,
            supported_surface_formats: vec![
                TextureFormat::Bgra8UnormSrgb,
                TextureFormat::Bgra8Unorm,
            ],
            supported_render_target_formats: vec![
                TextureFormat::Rgba8Unorm,
                TextureFormat::Rgba8UnormSrgb,
                TextureFormat::Bgra8Unorm,
                TextureFormat::Bgra8UnormSrgb,
                TextureFormat::Rgba16Float,
                TextureFormat::Rgba32Float,
                TextureFormat::R32Float,
            ],
            features: RuntimeFeatures::ZERO_COPY_STORAGE_READBACK,
            buffer_resize_cost: BufferResizeCost::Copy,
            buffer_page_size: None,
            compute_partition_split: ComputePartitionSplit::BarrierCost,
            subgroup_width: None,
            storage_binding_range: u64::MAX,
            storage_binding_alignment: 1,
            sample_support: crate::types::SampleSupport::probe(|_| crate::types::SampleCounts::X4),
        }
    }
}
