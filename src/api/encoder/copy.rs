//! Copy and host-write recording over range-proven views.
//!
//! One entry per operation, taking the proven view
//! ([`BufferSlice`] / [`TextureRegion`]): bounds and alignment
//! were validated at view construction, so no raw-offset twin
//! exists. Host data is `impl Into<Arc<[u8]>>`, accepting both a
//! borrowed slice (copied at record time) and an owned
//! `Vec<u8>`/`Arc<[u8]>` (no copy), so there is no `_owned`
//! twin either. Surface-image copies keep their own entries:
//! only a frame-borrowed encoder may record them, which the
//! `&'f SurfaceTexture` argument proves.

use super::super::encoder::{FrameCommandEncoder, ResourceBarrier, TextureUse};
use super::super::error::Result;
use super::super::pipeline::AnySignature;
use super::super::pipeline::{ComputePipeline, ComputePipelineDesc};
use super::super::resource::{
    AnyTextureKind, Buffer, BufferKindMarker, Texture, TextureDataLayout, TextureKindMarker,
};
use super::super::resource::{BufferSlice, TextureRegion};
use crate::backend::GpuCommand;
use crate::error::NgpuError;
use crate::handles::BufferHandle;
#[cfg(feature = "graphics")]
use crate::types::{DepthFormat, SampleCount};
use crate::types::{ResourceAccess, TextureKind};
use std::sync::Arc;

impl<'d, 'f> FrameCommandEncoder<'d, 'f> {
    /// Copy between range-proven slices; lengths must match.
    /// Emptiness and same-buffer overlap still validate.
    pub fn copy_buffer<K: BufferKindMarker, L: BufferKindMarker>(
        &mut self,
        src: &BufferSlice<'d, '_, K, 1>,
        dst: &BufferSlice<'d, '_, L, 1>,
    ) {
        if src.len() != dst.len() || src.is_empty() {
            self.fail_validation("copy_buffer requires equal nonzero lengths");
            return;
        }
        if src.buffer().raw() == dst.buffer().raw()
            && src.offset() < dst.offset().saturating_add(src.len())
            && dst.offset() < src.offset().saturating_add(src.len())
        {
            self.fail_validation("copy_buffer ranges overlap within the same buffer");
            return;
        }
        self.check_buffer(src.buffer());
        self.check_buffer(dst.buffer());
        self.hold(src.buffer().keepalive());
        self.hold(dst.buffer().keepalive());
        self.push(GpuCommand::CopyBuffer {
            src: src.buffer().raw(),
            src_offset: src.offset(),
            dst: dst.buffer().raw(),
            dst_offset: dst.offset(),
            size: src.len(),
        });
    }

    /// Record a host-data upload into a range-proven slice,
    /// batched into this submission via the staging belt (no
    /// per-upload submit/wait). `data` must fill the slice
    /// exactly (subslice first for a partial write).
    ///
    /// Ordering is submission order: a following dispatch in the
    /// same submission sees the write (implicit copy-write
    /// tracking; declare the dispatch's uses as usual).
    /// Host-mapped (`CPU_WRITABLE`, and upload-heap broadcast
    /// buffers on some backends) buffers may be written through
    /// the map at record/submit time instead of a GPU copy: such
    /// a write is NOT ordered against earlier work in the same
    /// submission or in-flight submissions, so a prior dispatch
    /// may observe the new data. The caller must ensure no
    /// in-flight or earlier-recorded work reads the written
    /// range, with the same caller-synchronization caveat as
    /// `Queue::write_buffer_sync`.
    pub fn write_buffer<K: BufferKindMarker>(
        &mut self,
        dst: &BufferSlice<'d, '_, K, 1>,
        data: impl Into<Arc<[u8]>>,
    ) {
        let data: Arc<[u8]> = data.into();
        if u64::try_from(data.len()).ok() != Some(dst.len()) {
            self.fail_validation("write_buffer data must fill the slice exactly");
            return;
        }
        if data.is_empty() {
            return;
        }
        self.check_buffer(dst.buffer());
        self.hold(dst.buffer().keepalive());
        self.push(GpuCommand::WriteBuffer {
            buffer: dst.buffer().raw(),
            offset: dst.offset(),
            data,
        });
    }

    /// Zero a slice proven 4-byte aligned in offset and length
    /// ([`BufferSlice::try_aligned`]) with the backend's native
    /// fill; no alignment or range check remains. Synchronization
    /// is implicit: the clear is tracked as a copy write, so a
    /// following dispatch only needs its usual `declare_uses` and
    /// no explicit barrier.
    pub fn clear_buffer<K: BufferKindMarker>(&mut self, slice: &BufferSlice<'d, '_, K, 4>) {
        if slice.is_empty() {
            self.fail_validation("clear_buffer size must be non-zero");
            return;
        }
        self.check_buffer(slice.buffer());
        self.hold(slice.buffer().keepalive());
        self.push(GpuCommand::ClearBuffer {
            buffer: slice.buffer().raw(),
            offset: slice.offset(),
            size: slice.len(),
        });
    }

    /// Record a host-data upload into a proven texture region,
    /// batched into this submission via staging (no per-upload
    /// submit/wait). `data` must be exactly the region's tightly
    /// packed byte size; ordering is submission order.
    pub fn write_texture<K: TextureKindMarker>(
        &mut self,
        region: &TextureRegion<'d, '_, K>,
        data: impl Into<Arc<[u8]>>,
    ) {
        let data: Arc<[u8]> = data.into();
        if u64::try_from(data.len()).ok() != Some(region.bytes()) {
            self.fail_validation("write_texture data must fill the region exactly");
            return;
        }
        if data.is_empty() {
            return;
        }
        self.check_texture(region.texture());
        self.hold(region.texture().keepalive());
        self.push(GpuCommand::WriteTextureRegion {
            texture: region.texture().raw(),
            region: region.layout().into(),
            data,
        });
    }

    /// Copy a range-proven buffer slice into a proven texture
    /// region; slice length must equal the region byte size.
    pub fn copy_buffer_to_texture<K: BufferKindMarker, L: TextureKindMarker>(
        &mut self,
        src: &BufferSlice<'d, '_, K, 1>,
        dst: &TextureRegion<'d, '_, L>,
    ) {
        if src.len() != dst.bytes() {
            self.fail_validation("copy_buffer_to_texture length must equal region bytes");
            return;
        }
        self.check_buffer(src.buffer());
        self.check_texture(dst.texture());
        self.hold(src.buffer().keepalive());
        self.hold(dst.texture().keepalive());
        self.push(GpuCommand::CopyBufferToTexture {
            src: src.buffer().raw(),
            src_offset: src.offset(),
            src_row_pitch: 0,
            dst: dst.texture().raw(),
            region: dst.layout().into(),
        });
    }

    /// Copy between proven texture regions (any mip levels);
    /// extents and formats must match and textures must differ.
    pub fn copy_texture_to_texture<K: TextureKindMarker, L: TextureKindMarker>(
        &mut self,
        src: &TextureRegion<'d, '_, K>,
        dst: &TextureRegion<'d, '_, L>,
    ) {
        let (src_layout, dst_layout) = (src.layout(), dst.layout());
        if src_layout.width != dst_layout.width || src_layout.height != dst_layout.height {
            self.fail_validation("copy_texture_to_texture requires equal extents");
            return;
        }
        if src.texture().raw() == dst.texture().raw() {
            self.fail_validation("copy_texture_to_texture requires distinct textures");
            return;
        }
        if src.texture().format() != dst.texture().format() {
            self.fail_validation("copy_texture_to_texture requires equal formats");
            return;
        }
        self.check_texture(src.texture());
        self.check_texture(dst.texture());
        self.hold(src.texture().keepalive());
        self.hold(dst.texture().keepalive());
        self.push(GpuCommand::CopyTextureRegion {
            src: src.texture().raw(),
            src_region: src_layout.into(),
            dst: dst.texture().raw(),
            dst_region: dst_layout.into(),
        });
    }

    /// [`Self::write_texture`] into a surface image. Only a
    /// frame-borrowed encoder can record this, and its buffer
    /// must submit before the frame presents.
    #[cfg(feature = "graphics")]
    pub fn write_surface_texture(
        &mut self,
        texture: &'f super::super::surface::SurfaceTexture<'d, '_>,
        data: impl Into<Arc<[u8]>>,
        region: &TextureDataLayout,
    ) {
        if self.check_surface_texture(texture) {
            match TextureRegion::new(texture.texture(), *region) {
                Ok(region) => self.write_texture(&region, data),
                Err(_) => self.fail_validation("write_surface_texture region out of range"),
            }
        }
    }

    /// [`Self::copy_buffer_to_texture`] into a surface image.
    #[cfg(feature = "graphics")]
    pub fn copy_buffer_to_surface_texture<K: BufferKindMarker>(
        &mut self,
        src: &BufferSlice<'d, '_, K, 1>,
        dst: &'f super::super::surface::SurfaceTexture<'d, '_>,
        region: &TextureDataLayout,
    ) {
        if self.check_surface_texture(dst) {
            match TextureRegion::new(dst.texture(), *region) {
                Ok(region) => self.copy_buffer_to_texture(src, &region),
                Err(_) => {
                    self.fail_validation("copy_buffer_to_surface_texture region out of range");
                }
            }
        }
    }

    /// [`Self::copy_texture_to_texture`] into a surface image.
    /// The source region's extent is the copy extent.
    #[cfg(feature = "graphics")]
    pub fn copy_texture_to_surface_texture<K: TextureKindMarker>(
        &mut self,
        src: &TextureRegion<'d, '_, K>,
        dst: &'f super::super::surface::SurfaceTexture<'d, '_>,
        dst_x: u32,
        dst_y: u32,
    ) {
        if self.check_surface_texture(dst) {
            let layout = TextureDataLayout {
                mip_level: 0,
                x: dst_x,
                y: dst_y,
                width: src.layout().width,
                height: src.layout().height,
            };
            match TextureRegion::new(dst.texture(), layout) {
                Ok(region) => self.copy_texture_to_texture(src, &region),
                Err(_) => {
                    self.fail_validation("copy_texture_to_surface_texture region out of range");
                }
            }
        }
    }

    /// [`Self::copy_texture_to_texture`] out of a surface image.
    /// The destination region's extent is the copy extent.
    #[cfg(feature = "graphics")]
    pub fn copy_surface_texture_to_texture<K: TextureKindMarker>(
        &mut self,
        src: &'f super::super::surface::SurfaceTexture<'d, '_>,
        src_x: u32,
        src_y: u32,
        dst: &TextureRegion<'d, '_, K>,
    ) {
        if self.check_surface_texture(src) {
            let layout = TextureDataLayout {
                mip_level: 0,
                x: src_x,
                y: src_y,
                width: dst.layout().width,
                height: dst.layout().height,
            };
            match TextureRegion::new(src.texture(), layout) {
                Ok(region) => self.copy_texture_to_texture(&region, dst),
                Err(_) => {
                    self.fail_validation("copy_surface_texture_to_texture region out of range");
                }
            }
        }
    }

    /// [`Self::copy_render_target_to_texture`] into a surface
    /// image (the present path for offscreen targets).
    #[cfg(feature = "graphics")]
    pub fn copy_render_target_to_surface_texture<const N: usize>(
        &mut self,
        src: &super::super::pipeline::RenderTarget<'d, N>,
        dst: &'f super::super::surface::SurfaceTexture<'d, '_>,
    ) {
        if self.check_surface_texture(dst) {
            self.copy_render_target_to_texture(src, dst.texture());
        }
    }

    /// Generate all mip levels from mip 0 by 2x2 box averaging (Slang compute, all
    /// backends).
    ///
    /// Target must be `Direct`/`DirectInterpolated`; barriers between levels are
    /// automatic, odd edges clamp to the last texel. Readers afterwards must insert
    /// their own barrier.
    pub fn generate_mipmaps<K: TextureKindMarker>(&mut self, texture: &Texture<'d, K>) {
        if !self.check_texture(texture) {
            return;
        }
        if !matches!(
            texture.kind(),
            TextureKind::Direct | TextureKind::DirectInterpolated
        ) {
            self.fail_validation(
                "generate_mipmaps requires a Direct or DirectInterpolated texture",
            );
            return;
        }
        if texture.mip_levels() < 2 {
            return;
        }
        let pipeline = match self.mip_pipeline() {
            Ok(pipeline) => pipeline,
            Err(error) => {
                self.fail(error);
                return;
            }
        };
        self.hold(texture.keepalive());
        for level in 1..texture.mip_levels() {
            let slots = (
                texture.bindless_id(ResourceAccess::ReadWrite, level - 1),
                texture.bindless_id(ResourceAccess::Write, level),
                texture.mip_extent(level),
            );
            let (Some(src), Some(dst), Some((width, height))) = slots else {
                self.fail_validation(
                    "generate_mipmaps: texture lacks a storage slot for a mip level",
                );
                return;
            };
            // Both mip operands are storage and the barrier is whole-texture, so
            // `after` must stay a storage write; a sampled read would move it to a
            // sampled layout (DX12 SRV) just before the UAV dispatch writes dst.
            let erased = texture.clone().erase_kind();
            self.barrier::<super::super::resource::AnyBufferKind, AnyTextureKind>(&[
                ResourceBarrier::Texture {
                    texture: &erased,
                    before: TextureUse::COMPUTE_STORAGE_WRITE,
                    after: TextureUse::COMPUTE_STORAGE_WRITE,
                },
            ]);
            let pass = self.begin_compute_pass(&super::passes::ComputePassDesc {
                label: Some("generate_mipmaps"),
            });
            let mut pass = pass.set_pipeline(&pipeline);
            pass.set_bindings(&[src, dst], crate::types::PushWords::EMPTY);
            let (Some(groups_x), Some(groups_y)) = (
                crate::types::WorkgroupCount::from_u32(width.div_ceil(8)),
                crate::types::WorkgroupCount::from_u32(height.div_ceil(8)),
            ) else {
                self.fail_validation("generate_mipmaps: mip extent exceeds dispatch limit");
                return;
            };
            pass.dispatch_workgroups(groups_x, groups_y, crate::types::WorkgroupCount::ONE);
        }
    }

    fn mip_pipeline(&self) -> Result<ComputePipeline<'d, AnySignature>> {
        if let Some(pipeline) = self.mip_pipeline.get() {
            return Ok(pipeline.clone());
        }
        let shader = crate::shader::ShaderModule::from_slang_with_gpu_types(
            &self.runtime,
            crate::shaders::GENERATE_MIPMAP,
            &[],
        )?;
        let created = ComputePipeline::create(
            &self.runtime,
            (),
            &ComputePipelineDesc {
                label: Some("generate_mipmap"),
                shader: &shader.stage()?,
            },
        )?;
        Ok(self.mip_pipeline.get_or_init(|| created).clone())
    }

    /// Copy a completed render target to a texture; size and format must match.
    #[cfg(feature = "graphics")]
    pub fn copy_render_target_to_texture<const N: usize, K: TextureKindMarker>(
        &mut self,
        src: &super::super::pipeline::RenderTarget<'d, N>,
        dst: &Texture<'d, K>,
    ) {
        if !self.check_texture(dst) {
            return;
        }
        if src.width() != dst.width()
            || src.height() != dst.height()
            || src.format().get() != dst.format()
            || dst.mip_levels() != 1
        {
            self.fail_validation(
                "copy_render_target_to_texture requires equal extent and format and a single-level destination",
            );
            return;
        }
        if src.color_texture_raw(0) == Some(dst.raw()) {
            self.fail_validation(
                "copy_render_target_to_texture destination is the source color attachment",
            );
            return;
        }
        self.hold(src.keepalive());
        self.hold(dst.keepalive());
        self.push(GpuCommand::CopyRenderTarget {
            src: src.raw(),
            dst: dst.raw(),
        });
    }

    /// Copy the depth of a completed render target into `dst` as `f32` rows of
    /// [`AnyRenderTarget::depth_row_bytes`](super::super::pipeline::AnyRenderTarget::depth_row_bytes)
    /// bytes. The target must be single-sampled `Depth32Float`;
    /// the slice must hold the whole depth image.
    #[cfg(feature = "graphics")]
    pub fn copy_render_target_depth_to_buffer<const N: usize, K: BufferKindMarker>(
        &mut self,
        src: &super::super::pipeline::RenderTarget<'d, N>,
        dst: &BufferSlice<'d, '_, K, 1>,
    ) {
        if src.depth_format() != Some(DepthFormat::Depth32Float)
            || src.sample_count() != SampleCount::X1
        {
            self.fail_validation("depth copy requires a single-sampled Depth32Float target");
            return;
        }
        let size = u64::from(src.depth_row_bytes()) * u64::from(src.height());
        if dst.offset() != 0 || dst.len() < size {
            self.fail_validation(
                "depth copy destination must be a slice at offset 0 holding the whole depth image",
            );
            return;
        }
        self.check_buffer(dst.buffer());
        self.hold(src.keepalive());
        self.hold(dst.buffer().keepalive());
        self.push(GpuCommand::CopyRenderTargetDepth {
            src: src.raw(),
            dst: dst.buffer().raw(),
        });
    }

    /// Record a texture copy to host-visible staging (for `ReadbackRing`).
    pub(crate) fn copy_texture_to_staging<K: TextureKindMarker>(
        &mut self,
        src: &Texture<'d, K>,
        staging: BufferHandle,
        layout: crate::texture::TextureCopyFootprint,
    ) {
        if !self.check_texture(src) {
            return;
        }
        self.hold(src.keepalive());
        self.push(GpuCommand::CopyTextureToReadback {
            src: src.raw(),
            dst: staging,
            layout,
        });
    }

    /// Record a buffer-range copy to host-visible staging (for
    /// `Queue::read_buffer`); caller validates the range.
    pub(in super::super) fn copy_buffer_to_staging<K: BufferKindMarker>(
        &mut self,
        src: &Buffer<'d, K>,
        src_offset: u64,
        staging: BufferHandle,
        size: u64,
    ) {
        self.check_buffer(src);
        self.hold(src.keepalive());
        self.push(GpuCommand::CopyBuffer {
            src: src.raw(),
            src_offset,
            dst: staging,
            dst_offset: 0,
            size,
        });
    }

    /// Finish recording.
    ///
    /// Consumes the encoder; recording after `finish` does not compile.
    ///
    /// ```no_run
    /// use ngpu::api::encoder::CommandEncoder;
    /// fn once(encoder: CommandEncoder<'_>) { let _ = encoder.finish(); }
    /// ```
    ///
    /// ```compile_fail
    /// use ngpu::api::encoder::CommandEncoder;
    /// fn twice(mut encoder: CommandEncoder<'_>) {
    ///     let _ = encoder.finish();
    ///     let _pass = encoder.begin_compute_pass(&ngpu::api::encoder::ComputePassDesc { label: None });
    /// }
    /// ```
    ///
    /// # Errors
    /// Returns the first invalid recording detected, if any.
    pub fn finish(self) -> Result<super::FrameCommandBuffer<'d, 'f>> {
        if let Some(error) = self.error {
            return Err(error);
        }
        if !self.declared_uses.is_empty() {
            return Err(NgpuError::Validation(
                "declared uses were not consumed by a dispatch, trace, or draw".to_owned(),
            ));
        }
        Ok(super::FrameCommandBuffer {
            _brand: super::super::brand::Brand::new(),
            _frame: std::marker::PhantomData,
            commands: self.commands,
            stamps: self.stamps,
            keepalive: self.keepalive,
        })
    }
}
