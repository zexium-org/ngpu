#[cfg(feature = "graphics")]
use super::SwapchainImageHandle;
use super::{
    BufferFlags, DepthFormat, DeviceHandle, GpuCommand, Result, SamplerDesc, TextureFormat,
    TextureHandle,
};

#[expect(dead_code)]
pub(super) struct MockBuffer {
    pub(super) device_handle: DeviceHandle,
    pub(super) size: u64,
    /// Backing storage length, vs the logical `size`.
    pub(super) alloc_size: u64,
    pub(super) data: Vec<u8>,
    pub(super) bindless_index: u32,
    pub(super) flags: BufferFlags,
    /// Persistently CPU-readable; no bindless slot.
    pub(super) is_withdraw_staging: bool,
    pub(super) texture_copy_footprint: Option<crate::backend::TextureCopyFootprint>,
    /// Last `set_buffer_debug_name`, recorded for tests/diagnostics.
    pub(super) debug_name: Option<String>,
}

#[expect(dead_code)]
pub(super) struct MockShader {
    pub(super) device_handle: DeviceHandle,
    pub(super) source: String,
}

#[cfg(feature = "graphics")]
pub(super) struct MockPipeline {
    pub(super) device_handle: DeviceHandle,
}

pub(super) struct MockComputePipeline {
    pub(super) device_handle: DeviceHandle,
}

#[cfg(feature = "graphics")]
#[expect(dead_code)]
pub(super) struct MockRenderTarget {
    pub(super) device_handle: DeviceHandle,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) formats: Vec<TextureFormat>,
    pub(super) depth_format: Option<DepthFormat>,
    pub(super) textures: Vec<TextureHandle>,
}

pub(super) struct MockLevel {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) data: Vec<u8>,
}

pub(super) struct MockTexture {
    pub(super) device_handle: DeviceHandle,
    pub(super) format: TextureFormat,
    /// `levels[0]` is the largest.
    pub(super) levels: Vec<MockLevel>,
    /// Indexed by mip level; empty for sampled-only textures.
    pub(super) storage_indices: Vec<u32>,
    /// Covering all mips; `None` for storage-only textures.
    pub(super) sampled_bindless_index: Option<u32>,
}

impl MockTexture {
    pub(super) fn new(
        device_handle: DeviceHandle,
        (extent, format): (crate::backend::TextureExtent, TextureFormat),
        (storage_indices, sampled_bindless_index): (Vec<u32>, Option<u32>),
    ) -> Self {
        let levels = (0..extent.mip_levels)
            .filter_map(|level| extent.level_size(level))
            .map(|(width, height)| MockLevel {
                width,
                height,
                data: vec![0u8; (width * height * format.bytes_per_pixel()) as usize],
            })
            .collect();
        Self {
            device_handle,
            format,
            levels,
            storage_indices,
            sampled_bindless_index,
        }
    }

    pub(super) fn level_mut(&mut self, mip_level: u32) -> Result<&mut MockLevel> {
        usize::try_from(mip_level)
            .ok()
            .and_then(|level| self.levels.get_mut(level))
            .ok_or_else(|| anyhow::anyhow!("mip_level {mip_level} out of range"))
    }
}

pub(super) struct MockSampler {
    pub(super) device_handle: DeviceHandle,
    #[expect(dead_code)]
    pub(super) desc: SamplerDesc<'static>,
    pub(super) bindless_index: u32,
    /// Last `set_sampler_debug_name`, recorded for tests/diagnostics.
    pub(super) debug_name: Option<String>,
}

#[cfg(feature = "graphics")]
pub(super) struct MockSurface {
    pub(super) device_handle: DeviceHandle,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) format: TextureFormat,
    /// Effective frame-ring depth resolved at creation, as in the
    /// real backends; `next_image` rotates over it.
    pub(super) frames_in_flight: std::num::NonZeroU32,
    pub(super) next_image: SwapchainImageHandle,
    pub(super) current_image: Option<u32>,
    pub(super) current_texture_handle: Option<TextureHandle>,
    pub(super) pending_frame_compute: Vec<GpuCommand>,
    /// Last `set_surface_debug_name`, recorded for tests/diagnostics.
    pub(super) debug_name: Option<String>,
}
