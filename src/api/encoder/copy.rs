use super::super::Result;
use super::super::pipeline::{ComputePipeline, ComputePipelineDesc};
use super::super::range::{BufferSlice, TextureRegion as ProvenTextureRegion};
use super::super::resource::{
    Buffer, BufferKindMarker, Texture, TextureDataLayout, TextureKindMarker,
};
use super::{CommandBuffer, CommandEncoder, ResourceBarrier, TextureCopyRegion, TextureUse};
use crate::backend::{GpuCommand, TextureRegion};
use crate::error::NgpuError;
use crate::handles::BufferHandle;
#[cfg(feature = "graphics")]
use crate::types::{DepthFormat, SampleCount};
use crate::types::{ResourceAccess, TextureKind};
use std::sync::Arc;

impl<'d> CommandEncoder<'d> {
    /// Copy buffer to buffer.
    pub fn copy_buffer_to_buffer(
        &mut self,
        src: &Buffer<'d>,
        src_offset: u64,
        dst: &Buffer<'d>,
        dst_offset: u64,
        size: u64,
    ) {
        if !self.check_buffer(src) || !self.check_buffer(dst) {
            return;
        }
        let in_range = src
            .check_range(src_offset, size)
            .and_then(|()| dst.check_range(dst_offset, size));
        if !self.check(in_range) {
            return;
        }
        if size == 0 {
            self.fail_validation("copy_buffer_to_buffer size must be non-zero");
            return;
        }
        if src.raw() == dst.raw()
            && src_offset < dst_offset.saturating_add(size)
            && dst_offset < src_offset.saturating_add(size)
        {
            self.fail_validation("copy_buffer_to_buffer ranges overlap within the same buffer");
            return;
        }
        self.hold(src.keepalive());
        self.hold(dst.keepalive());
        self.push(GpuCommand::CopyBuffer {
            src: src.raw(),
            src_offset,
            dst: dst.raw(),
            dst_offset,
            size,
        });
    }

    /// Record a host-data upload into a buffer, batched into this
    /// submission via the staging belt (no per-upload submit/wait).
    ///
    /// Data is copied at record time. Ordering is submission order:
    /// a following dispatch in the same submission sees the write
    /// (implicit copy-write tracking; declare the dispatch's uses as
    /// usual). Host-mapped (`CPU_WRITABLE`, and upload-heap
    /// broadcast buffers on some backends) buffers may be written
    /// through the map at record/submit time instead of a GPU copy:
    /// such a write is NOT ordered against earlier work in the same
    /// submission or in-flight submissions, so a prior dispatch may
    /// observe the new data. The caller must ensure no in-flight or
    /// earlier-recorded work reads the written range, with the same
    /// caller-synchronization caveat as
    /// [`Queue::write_buffer_sync`](super::super::queue::Queue::write_buffer_sync).
    pub fn write_buffer(&mut self, buffer: &Buffer<'d>, offset: u64, data: &[u8]) {
        self.write_buffer_owned(buffer, offset, Arc::from(data));
    }

    /// [`Self::write_buffer`] with owned data: avoids the
    /// record-time copy when the caller already has a `Vec<u8>`
    /// (`Arc::from(vec)`).
    pub fn write_buffer_owned(&mut self, buffer: &Buffer<'d>, offset: u64, data: Arc<[u8]>) {
        if !self.check_buffer(buffer) {
            return;
        }
        let len = match u64::try_from(data.len()) {
            Ok(len) => len,
            Err(error) => {
                self.fail_validation(&error.to_string());
                return;
            }
        };
        if !self.check(buffer.check_range(offset, len)) {
            return;
        }
        if data.is_empty() {
            return;
        }
        self.hold(buffer.keepalive());
        self.push(GpuCommand::WriteBuffer {
            buffer: buffer.raw(),
            offset,
            data,
        });
    }

    /// Record a host-data upload into a texture mip rectangle,
    /// batched into this submission via staging (no per-upload
    /// submit/wait). Data is tightly packed and copied at record
    /// time; ordering is submission order.
    pub fn write_texture<K: TextureKindMarker>(
        &mut self,
        texture: &Texture<'d, K>,
        data: &[u8],
        region: &TextureDataLayout,
    ) {
        self.write_texture_owned(texture, Arc::from(data), region);
    }

    /// [`Self::write_texture`] with owned data: avoids the
    /// record-time copy when the caller already has a `Vec<u8>`.
    pub fn write_texture_owned<K: TextureKindMarker>(
        &mut self,
        texture: &Texture<'d, K>,
        data: Arc<[u8]>,
        region: &TextureDataLayout,
    ) {
        if !self.check_texture(texture) {
            return;
        }
        if !self.check(texture.check_region(region)) {
            return;
        }
        let expected = texture.region_bytes(region);
        let actual = match u64::try_from(data.len()) {
            Ok(actual) => actual,
            Err(error) => {
                self.fail_validation(&error.to_string());
                return;
            }
        };
        if actual != expected {
            self.fail_validation(&format!(
                "texture data is {actual} bytes, expected {expected}"
            ));
            return;
        }
        if data.is_empty() {
            return;
        }
        self.hold(texture.keepalive());
        self.push(GpuCommand::WriteTextureRegion {
            texture: texture.raw(),
            region: region.into(),
            data,
        });
    }

    /// Zero a buffer range with the backend's native fill.
    ///
    /// `size: None` clears to the end of the buffer. `offset` and the
    /// resolved size must be multiples of 4 (the Vulkan fill granularity);
    /// a zero size is invalid. Synchronization is implicit: the clear is
    /// tracked as a copy write, so a following dispatch only needs its
    /// usual `declare_uses` and no explicit barrier.
    pub fn clear_buffer(&mut self, buffer: &Buffer<'d>, offset: u64, size: Option<u64>) {
        if !self.check_buffer(buffer) {
            return;
        }
        let size = size.unwrap_or_else(|| buffer.size().saturating_sub(offset));
        if size == 0 {
            self.fail_validation("clear_buffer size must be non-zero");
            return;
        }
        if !offset.is_multiple_of(4) || !size.is_multiple_of(4) {
            self.fail_validation("clear_buffer offset and size must be multiples of 4");
            return;
        }
        if !self.check(buffer.check_range(offset, size)) {
            return;
        }
        self.hold(buffer.keepalive());
        self.push(GpuCommand::ClearBuffer {
            buffer: buffer.raw(),
            offset,
            size,
        });
    }

    /// Copy a tightly packed buffer into a texture rectangle.
    pub fn copy_buffer_to_texture<K: TextureKindMarker>(
        &mut self,
        src: &Buffer<'d>,
        src_offset: u64,
        dst: &Texture<'d, K>,
        region: &TextureDataLayout,
    ) {
        if !self.check_buffer(src) || !self.check_texture(dst) {
            return;
        }
        let valid = dst
            .check_region(region)
            .and_then(|()| src.check_range(src_offset, dst.region_bytes(region)));
        if !self.check(valid) {
            return;
        }
        self.hold(src.keepalive());
        self.hold(dst.keepalive());
        self.push(GpuCommand::CopyBufferToTexture {
            src: src.raw(),
            src_offset,
            src_row_pitch: 0,
            dst: dst.raw(),
            region: region.into(),
        });
    }

    /// Copy texture to texture; same-texture copies are invalid.
    pub fn copy_texture_to_texture<K: TextureKindMarker, L: TextureKindMarker>(
        &mut self,
        src: &Texture<'d, K>,
        dst: &Texture<'d, L>,
        region: &TextureCopyRegion,
    ) {
        if !self.check_texture(src) || !self.check_texture(dst) {
            return;
        }
        let src_rect = TextureDataLayout {
            mip_level: 0,
            x: region.src_x,
            y: region.src_y,
            width: region.width,
            height: region.height,
        };
        let dst_rect = TextureDataLayout {
            mip_level: 0,
            x: region.dst_x,
            y: region.dst_y,
            width: region.width,
            height: region.height,
        };
        let valid = src
            .check_region(&src_rect)
            .and_then(|()| dst.check_region(&dst_rect));
        if !self.check(valid) {
            return;
        }
        if src.raw() == dst.raw() {
            self.fail_validation("copy_texture_to_texture requires distinct textures");
            return;
        }
        if src.format() != dst.format() {
            self.fail_validation("copy_texture_to_texture requires equal formats");
            return;
        }
        self.hold(src.keepalive());
        self.hold(dst.keepalive());
        self.push(GpuCommand::CopyTextureRegion {
            src: src.raw(),
            src_region: TextureRegion::base_level(
                region.src_x,
                region.src_y,
                region.width,
                region.height,
            ),
            dst: dst.raw(),
            dst_region: TextureRegion::base_level(
                region.dst_x,
                region.dst_y,
                region.width,
                region.height,
            ),
        });
    }

    /// [`Self::write_texture`] into a surface image; the lease is
    /// held into the recording and revalidated at submit.
    #[cfg(feature = "graphics")]
    pub fn write_surface_texture(
        &mut self,
        texture: &super::super::SurfaceTexture<'_, 'd>,
        data: &[u8],
        region: &TextureDataLayout,
    ) {
        if self.check_surface_texture(texture) {
            self.write_texture(texture.texture(), data, region);
        }
    }

    /// [`Self::copy_buffer_to_texture`] into a surface image.
    #[cfg(feature = "graphics")]
    pub fn copy_buffer_to_surface_texture(
        &mut self,
        src: &Buffer<'d>,
        src_offset: u64,
        dst: &super::super::SurfaceTexture<'_, 'd>,
        region: &TextureDataLayout,
    ) {
        if self.check_surface_texture(dst) {
            self.copy_buffer_to_texture(src, src_offset, dst.texture(), region);
        }
    }

    /// [`Self::copy_texture_to_texture`] into a surface image.
    #[cfg(feature = "graphics")]
    pub fn copy_texture_to_surface_texture(
        &mut self,
        src: &Texture<'d>,
        dst: &super::super::SurfaceTexture<'_, 'd>,
        region: &TextureCopyRegion,
    ) {
        if self.check_surface_texture(dst) {
            self.copy_texture_to_texture(src, dst.texture(), region);
        }
    }

    /// [`Self::copy_texture_to_texture`] out of a surface image.
    #[cfg(feature = "graphics")]
    pub fn copy_surface_texture_to_texture(
        &mut self,
        src: &super::super::SurfaceTexture<'_, 'd>,
        dst: &Texture<'d>,
        region: &TextureCopyRegion,
    ) {
        if self.check_surface_texture(src) {
            self.copy_texture_to_texture(src.texture(), dst, region);
        }
    }

    /// [`Self::copy_render_target_to_texture`] into a surface
    /// image (the present path for offscreen targets).
    #[cfg(feature = "graphics")]
    pub fn copy_render_target_to_surface_texture(
        &mut self,
        src: &super::super::pipeline::RenderTarget<'d>,
        dst: &super::super::SurfaceTexture<'_, 'd>,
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
    pub fn generate_mipmaps(&mut self, texture: &Texture<'d>) {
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
            self.barrier(&[ResourceBarrier::Texture {
                texture,
                before: TextureUse::COMPUTE_STORAGE_WRITE,
                after: TextureUse::COMPUTE_STORAGE_WRITE,
            }]);
            let pass = self.begin_compute_pass(Some("generate_mipmaps"));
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

    fn mip_pipeline(&self) -> Result<ComputePipeline<'d>> {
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
            &ComputePipelineDesc {
                label: Some("generate_mipmap"),
                shader: &shader.view()?,
            },
        )?;
        Ok(self.mip_pipeline.get_or_init(|| created).clone())
    }

    /// Copy a completed render target to a texture; size and format must match.
    #[cfg(feature = "graphics")]
    pub fn copy_render_target_to_texture<K: TextureKindMarker>(
        &mut self,
        src: &super::super::pipeline::RenderTarget<'d>,
        dst: &Texture<'d, K>,
    ) {
        if !self.check(src.check_runtime(&self.runtime)) || !self.check_texture(dst) {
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
    /// [`RenderTarget::depth_row_bytes`](super::super::pipeline::RenderTarget::depth_row_bytes)
    /// bytes. The target must be single-sampled `Depth32Float`.
    #[cfg(feature = "graphics")]
    pub fn copy_render_target_depth_to_buffer(
        &mut self,
        src: &super::super::pipeline::RenderTarget<'d>,
        dst: &Buffer<'d>,
    ) {
        if !self.check(src.check_runtime(&self.runtime)) || !self.check_buffer(dst) {
            return;
        }
        if src.depth_format() != Some(DepthFormat::Depth32Float)
            || src.sample_count() != SampleCount::X1
        {
            self.fail_validation("depth copy requires a single-sampled Depth32Float target");
            return;
        }
        let size = u64::from(src.depth_row_bytes()) * u64::from(src.height());
        if !self.check(dst.check_range(0, size)) {
            return;
        }
        self.hold(src.keepalive());
        self.hold(dst.keepalive());
        self.push(GpuCommand::CopyRenderTargetDepth {
            src: src.raw(),
            dst: dst.raw(),
        });
    }

    /// Record a texture copy to host-visible staging (for `ReadbackRing`).
    pub(crate) fn copy_texture_to_staging(
        &mut self,
        src: &Texture<'d>,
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
        if !self.check(src.check_runtime(&self.runtime)) {
            return;
        }
        self.hold(src.keepalive());
        self.push(GpuCommand::CopyBuffer {
            src: src.raw(),
            src_offset,
            dst: staging,
            dst_offset: 0,
            size,
        });
    }

    /// Copy between range-proven slices; lengths must match. No
    /// range check runs here (proven at slice construction); device
    /// identity, emptiness, and same-buffer overlap still validate.
    pub fn copy_slice_to_slice<K: BufferKindMarker, L: BufferKindMarker>(
        &mut self,
        src: &BufferSlice<'_, 'd, K>,
        dst: &BufferSlice<'_, 'd, L>,
    ) {
        if !self.check(src.buffer().check_runtime(&self.runtime))
            || !self.check(dst.buffer().check_runtime(&self.runtime))
        {
            return;
        }
        if src.len() != dst.len() || src.is_empty() {
            self.fail_validation("copy_slice_to_slice requires equal nonzero lengths");
            return;
        }
        if src.buffer().raw() == dst.buffer().raw()
            && src.offset() < dst.offset().saturating_add(src.len())
            && dst.offset() < src.offset().saturating_add(src.len())
        {
            self.fail_validation("copy_slice_to_slice ranges overlap within the same buffer");
            return;
        }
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

    /// Upload host data into a range-proven slice; `data` must fill
    /// the slice exactly (subslice first for a partial write).
    /// Ordering caveats as [`Self::write_buffer`].
    pub fn write_slice<K: BufferKindMarker>(&mut self, dst: &BufferSlice<'_, 'd, K>, data: &[u8]) {
        self.write_slice_owned(dst, Arc::from(data));
    }

    /// [`Self::write_slice`] with owned data.
    pub fn write_slice_owned<K: BufferKindMarker>(
        &mut self,
        dst: &BufferSlice<'_, 'd, K>,
        data: Arc<[u8]>,
    ) {
        if !self.check(dst.buffer().check_runtime(&self.runtime)) {
            return;
        }
        if u64::try_from(data.len()).ok() != Some(dst.len()) {
            self.fail_validation("write_slice data must fill the slice exactly");
            return;
        }
        if data.is_empty() {
            return;
        }
        self.hold(dst.buffer().keepalive());
        self.push(GpuCommand::WriteBuffer {
            buffer: dst.buffer().raw(),
            offset: dst.offset(),
            data,
        });
    }

    /// Zero a slice proven 4-byte aligned in offset and length
    /// ([`BufferSlice::try_aligned`]); no alignment or range check
    /// remains. Synchronization as [`Self::clear_buffer`].
    pub fn clear_slice<K: BufferKindMarker>(&mut self, slice: &BufferSlice<'_, 'd, K, 4>) {
        if !self.check(slice.buffer().check_runtime(&self.runtime)) {
            return;
        }
        if slice.is_empty() {
            self.fail_validation("clear_slice size must be non-zero");
            return;
        }
        self.hold(slice.buffer().keepalive());
        self.push(GpuCommand::ClearBuffer {
            buffer: slice.buffer().raw(),
            offset: slice.offset(),
            size: slice.len(),
        });
    }

    /// Upload host data into a proven texture region; `data` must be
    /// exactly the region's tightly packed byte size.
    pub fn write_texture_region<K: TextureKindMarker>(
        &mut self,
        region: &ProvenTextureRegion<'_, 'd, K>,
        data: &[u8],
    ) {
        if !self.check(region.texture().check_runtime(&self.runtime)) {
            return;
        }
        if u64::try_from(data.len()).ok() != Some(region.bytes()) {
            self.fail_validation("write_texture_region data must fill the region exactly");
            return;
        }
        self.hold(region.texture().keepalive());
        self.push(GpuCommand::WriteTextureRegion {
            texture: region.texture().raw(),
            region: region.layout().into(),
            data: Arc::from(data),
        });
    }

    /// Copy a range-proven buffer slice into a proven texture
    /// region; slice length must equal the region byte size.
    pub fn copy_slice_to_texture_region<K: BufferKindMarker, L: TextureKindMarker>(
        &mut self,
        src: &BufferSlice<'_, 'd, K>,
        dst: &ProvenTextureRegion<'_, 'd, L>,
    ) {
        if !self.check(src.buffer().check_runtime(&self.runtime))
            || !self.check(dst.texture().check_runtime(&self.runtime))
        {
            return;
        }
        if src.len() != dst.bytes() {
            self.fail_validation("copy_slice_to_texture_region length must equal region bytes");
            return;
        }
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
    pub fn copy_region_to_region<K: TextureKindMarker, L: TextureKindMarker>(
        &mut self,
        src: &ProvenTextureRegion<'_, 'd, K>,
        dst: &ProvenTextureRegion<'_, 'd, L>,
    ) {
        if !self.check(src.texture().check_runtime(&self.runtime))
            || !self.check(dst.texture().check_runtime(&self.runtime))
        {
            return;
        }
        let (src_layout, dst_layout) = (src.layout(), dst.layout());
        if src_layout.width != dst_layout.width || src_layout.height != dst_layout.height {
            self.fail_validation("copy_region_to_region requires equal extents");
            return;
        }
        if src.texture().raw() == dst.texture().raw() {
            self.fail_validation("copy_region_to_region requires distinct textures");
            return;
        }
        if src.texture().format() != dst.texture().format() {
            self.fail_validation("copy_region_to_region requires equal formats");
            return;
        }
        self.hold(src.texture().keepalive());
        self.hold(dst.texture().keepalive());
        self.push(GpuCommand::CopyTextureRegion {
            src: src.texture().raw(),
            src_region: src_layout.into(),
            dst: dst.texture().raw(),
            dst_region: dst_layout.into(),
        });
    }

    /// Finish recording.
    ///
    /// Consumes the encoder; recording after `finish` does not compile.
    ///
    /// ```no_run
    /// use ngpu::api::CommandEncoder;
    /// fn once(encoder: CommandEncoder<'_>) { let _ = encoder.finish(); }
    /// ```
    ///
    /// ```compile_fail
    /// use ngpu::api::CommandEncoder;
    /// fn twice(mut encoder: CommandEncoder<'_>) {
    ///     let _ = encoder.finish();
    ///     let _pass = encoder.begin_compute_pass(None);
    /// }
    /// ```
    ///
    /// # Errors
    /// Returns the first invalid recording detected, if any.
    pub fn finish(self) -> Result<CommandBuffer<'d>> {
        if let Some(error) = self.error {
            return Err(error);
        }
        if !self.declared_uses.is_empty() {
            return Err(NgpuError::Validation(
                "declared uses were not consumed by a dispatch, trace, or draw".to_owned(),
            ));
        }
        for lease in &self.leases {
            lease.check()?;
        }
        Ok(CommandBuffer {
            runtime: self.runtime,
            _brand: super::super::brand::Brand::new(),
            commands: self.commands,
            leases: self.leases,
            stamps: self.stamps,
            keepalive: self.keepalive,
        })
    }
}

impl CommandBuffer<'_> {
    /// Erase the device brand: the `'static` form, checked at
    /// runtime wherever it is used. Leases recorded into it still
    /// expire with their surface frame.
    pub fn erase(self) -> CommandBuffer<'static> {
        CommandBuffer {
            runtime: self.runtime,
            _brand: super::super::brand::Brand::new(),
            commands: self.commands,
            leases: self.leases,
            stamps: self.stamps,
            keepalive: self.keepalive,
        }
    }
}

impl CommandBuffer<'static> {
    /// Re-enter branded code: one runtime identity check against
    /// `device`, then the buffer carries that device's brand.
    ///
    /// # Errors
    /// The buffer was recorded on a different device.
    pub fn try_brand<'d>(self, device: &super::super::Device<'d>) -> Result<CommandBuffer<'d>> {
        super::super::resource::check_same_runtime(
            device.runtime(),
            &self.runtime,
            "command buffer",
        )?;
        Ok(CommandBuffer {
            runtime: self.runtime,
            _brand: super::super::brand::Brand::new(),
            commands: self.commands,
            leases: self.leases,
            stamps: self.stamps,
            keepalive: self.keepalive,
        })
    }
}
