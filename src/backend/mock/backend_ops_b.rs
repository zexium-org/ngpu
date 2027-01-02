use super::types_a::MockBackend;
use super::types_b::MockTexture;
#[cfg(feature = "graphics")]
use super::types_b::{MockPipeline, MockRenderTarget, MockSurface};
use super::*;

impl MockBackend {
    pub(super) fn destroy_shader_impl(&self, shader: ShaderHandle) {
        self.tables_mut().shaders.remove(&shader);
    }

    #[cfg(feature = "graphics")]
    pub(super) fn create_pipeline_impl(
        &self,
        device: DeviceHandle,
        _vertex_shader: ShaderHandle,
        _fragment_shader: ShaderHandle,
        _raster: &crate::backend::shared::PipelineDesc<'_>,
    ) -> Result<PipelineHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = PipelineHandle::alloc(&mut self.tables_mut().next_pipeline_handle);

        self.tables_mut().pipelines.insert(
            handle,
            MockPipeline {
                device_handle: device,
            },
        );

        Ok(handle)
    }

    #[cfg(feature = "graphics")]
    pub(super) fn destroy_pipeline_impl(&self, pipeline: PipelineHandle) {
        self.tables_mut().pipelines.remove(&pipeline);
    }

    #[cfg(feature = "graphics")]
    pub(super) fn create_mesh_pipeline_impl(
        &self,
        device: DeviceHandle,
        desc: crate::backend::GpuMeshPipelineDesc,
        raster: &crate::backend::shared::PipelineDesc<'_>,
        _depth_stencil: Option<&DepthStencilState>,
        _debug_name: Option<&str>,
    ) -> Result<PipelineHandle> {
        self.create_pipeline_impl(device, desc.mesh, desc.fragment, raster)
    }

    #[cfg(feature = "graphics")]
    pub(super) fn create_render_target_with_depth_impl(
        &self,
        device: DeviceHandle,
        spec: &crate::types::RenderTargetSpec<'_>,
    ) -> Result<RenderTargetHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        let (width, height) = (spec.width, spec.height);
        let first_format = *spec
            .color_formats
            .first()
            .context("render target needs a color format")?;

        let mut textures = Vec::with_capacity(spec.color_formats.len());
        for &format in spec.color_formats {
            textures.push(self.create_texture_impl(
                device,
                crate::backend::TextureExtent::single_level(width, height),
                format,
                TextureKind::Interpolated,
                TextureFlags::RENDER_TARGET | TextureFlags::COPY_SRC,
            )?);
        }

        let handle = RenderTargetHandle::alloc(&mut self.tables_mut().next_render_target_handle);
        self.tables_mut().render_targets.insert(
            handle,
            MockRenderTarget {
                device_handle: device,
                width,
                height,
                formats: spec.color_formats.to_vec(),
                depth_format: spec.depth,
                textures,
            },
        );

        self.log_mut()
            .targets_created
            .push((width, height, first_format));
        self.log_mut()
            .targets_with_depth_created
            .push((width, height, first_format, spec.depth));
        self.log_mut()
            .target_format_lists_created
            .push(spec.color_formats.to_vec());

        Ok(handle)
    }

    #[cfg(feature = "graphics")]
    pub(super) fn render_target_texture_impl(
        &self,
        target: RenderTargetHandle,
        index: u32,
    ) -> Option<TextureHandle> {
        let index = usize::try_from(index).ok()?;
        self.tables_mut()
            .render_targets
            .get(&target)?
            .textures
            .get(index)
            .copied()
    }

    #[cfg(feature = "graphics")]
    pub(super) fn destroy_render_target_impl(&self, target: RenderTargetHandle) {
        let removed = {
            let mut tables = self.tables_mut();
            tables.render_targets.remove(&target).map(|render_target| {
                for texture in &render_target.textures {
                    tables.textures.remove(texture);
                }
                (render_target.textures, render_target.depth_format.is_some())
            })
        };
        if let Some((textures, has_depth)) = removed {
            for texture in textures {
                self.shared
                    .forget_resource(BarrierResource::Texture(texture));
            }
            if has_depth {
                self.shared
                    .forget_resource(BarrierResource::DepthAttachment(target));
            }
        }
    }

    #[cfg(all(test, feature = "graphics"))]
    pub(super) fn render_to_target_impl(
        &self,
        device: DeviceHandle,
        target: RenderTargetHandle,
        colors: &[crate::types::ColorPassOps],
        commands: &[RenderCommand],
    ) -> Result<()> {
        self.sync_barrier_validation();
        self.shared
            .render_to_target(device, target, colors, commands)
    }

    #[cfg(feature = "graphics")]
    pub(super) fn create_surface_impl(
        &self,
        device: DeviceHandle,
        _window: &dyn raw_window_handle::HasWindowHandle,
        _display: &dyn raw_window_handle::HasDisplayHandle,
        config: &crate::types::SurfaceDesc<'_>,
    ) -> Result<SurfaceHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }

        let handle = SurfaceHandle::alloc(&mut self.tables_mut().next_surface_handle);

        // No window to measure and no invented size: unspecified
        // starts at (0, 0), occluded until a non-zero resize.
        let (width, height) = config
            .initial_extent
            .map_or((0, 0), |(w, h)| (w.get(), h.get()));
        self.tables_mut().surfaces.insert(
            handle,
            MockSurface {
                device_handle: device,
                width,
                height,
                format: self.default_surface_format,
                frames_in_flight: config.resolved_frames_in_flight(),
                next_image: SwapchainImageHandle::from_raw(1),
                current_image: None,
                current_texture_handle: None,
                pending_frame_compute: Vec::new(),
                debug_name: None,
            },
        );
        self.tables_mut().surface_pending_acquire.insert(handle, 0);

        Ok(handle)
    }

    #[cfg(feature = "graphics")]
    pub(super) fn destroy_surface_impl(&self, surface: SurfaceHandle) {
        self.retire_surface_texture(surface);
        self.tables_mut().surfaces.remove(&surface);
        self.tables_mut().surface_pending_acquire.remove(&surface);
    }

    #[cfg(feature = "graphics")]
    pub(super) fn begin_frame_impl(
        &mut self,
        surface: SurfaceHandle,
        ctx: ContextHandle,
    ) -> Result<(FrameToken, TextureHandle)> {
        if let Some(error) = self.next_acquire_error.take() {
            anyhow::bail!(error);
        }
        if self
            .tables_mut()
            .surfaces
            .get(&surface)
            .is_some_and(|surf| surf.width == 0 || surf.height == 0)
        {
            anyhow::bail!(crate::error::SurfaceError::Occluded);
        }
        self.retire_surface_texture(surface);
        let (frame_slot, tex_handle, device_handle) = {
            let mut tables = self.tables_mut();
            let (frame_slot, width, height, format, device_handle) = {
                let surf = tables
                    .surfaces
                    .get_mut(&surface)
                    .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?;
                let frame_slot = u32::try_from(surf.next_image.raw() - 1)?;
                surf.next_image = SwapchainImageHandle::from_raw(
                    u64::from((frame_slot + 1) % surf.frames_in_flight) + 1,
                );
                surf.pending_frame_compute.clear();
                (
                    frame_slot,
                    surf.width,
                    surf.height,
                    surf.format,
                    surf.device_handle,
                )
            };
            let tex_handle = TextureHandle::alloc(&mut tables.next_texture_handle);
            let bindless_index = tables.next_bindless_index;
            tables.next_bindless_index += 1;
            if let Some(surf) = tables.surfaces.get_mut(&surface) {
                surf.current_texture_handle = Some(tex_handle);
                surf.current_image = Some(frame_slot);
            }
            tables.textures.insert(
                tex_handle,
                MockTexture::new(
                    device_handle,
                    (
                        crate::backend::TextureExtent::single_level(width, height),
                        format,
                    ),
                    (vec![bindless_index], None),
                ),
            );
            *tables.surface_pending_acquire.entry(surface).or_insert(0) += 1;
            let frame = (frame_slot, tex_handle, device_handle);
            drop(tables);
            frame
        };
        let _ = device_handle;
        self.shared.push_context_signal(
            ctx,
            crate::signal::Signal::SwapchainAcquired {
                image_index: frame_slot,
            },
        );
        Ok((
            FrameToken {
                surface,
                image: SwapchainImageHandle::from_raw(u64::from(frame_slot) + 1),
                context: ctx,
                frame_slot,
                present_slot: frame_slot,
            },
            tex_handle,
        ))
    }

    #[cfg(feature = "graphics")]
    pub(super) fn surface_resize_impl(
        &self,
        surface: SurfaceHandle,
        width: u32,
        height: u32,
    ) -> Result<()> {
        self.retire_surface_texture(surface);
        let mut tables = self.tables_mut();
        let surf = tables
            .surfaces
            .get_mut(&surface)
            .ok_or_else(|| anyhow::anyhow!("Invalid surface handle"))?;
        surf.width = width;
        surf.height = height;
        if let Some(count) = tables.surface_pending_acquire.get_mut(&surface) {
            *count = 0;
        }
        drop(tables);
        Ok(())
    }

    #[cfg(feature = "graphics")]
    pub(super) fn surface_set_present_mode_impl(
        &self,
        surface: SurfaceHandle,
        _mode: crate::types::PresentMode,
    ) {
        // Present-mode change invalidates the frame; retire its image as resize does.
        self.retire_surface_texture(surface);
    }

    #[cfg(feature = "graphics")]
    pub(super) fn abandon_frame_impl(&self, surface: SurfaceHandle, ctx: ContextHandle) {
        let image_index = {
            let mut tables = self.tables_mut();
            let Some(surf) = tables.surfaces.get_mut(&surface) else {
                return;
            };
            let Some(image_index) = surf.current_image.take() else {
                return;
            };
            surf.pending_frame_compute.clear();
            if let Some(count) = tables.surface_pending_acquire.get_mut(&surface) {
                *count = count.saturating_sub(1);
            }
            drop(tables);
            image_index
        };
        self.retire_surface_texture(surface);
        self.shared.push_context_signal(
            ctx,
            crate::signal::Signal::SwapchainReturned { image_index },
        );
    }

    #[cfg(feature = "graphics")]
    pub(super) fn surface_size_impl(&self, surface: SurfaceHandle) -> (u32, u32) {
        self.tables_mut()
            .surfaces
            .get(&surface)
            .map_or((0, 0), |s| (s.width, s.height))
    }

    #[cfg(feature = "graphics")]
    pub(super) fn surface_capabilities_impl(
        &self,
        surface: SurfaceHandle,
    ) -> Result<crate::types::SurfaceCapabilities> {
        let format = self
            .tables()
            .surfaces
            .get(&surface)
            .map(|surf| surf.format)
            .context("Invalid surface handle")?;
        Ok(crate::types::SurfaceCapabilities {
            formats: vec![format],
            present_modes: vec![crate::types::PresentMode::Fifo],
            alpha_modes: vec![crate::types::SurfaceAlphaMode::Opaque],
        })
    }

    #[cfg(feature = "graphics")]
    pub(super) fn surface_format_impl(&self, surface: SurfaceHandle) -> TextureFormat {
        self.tables_mut()
            .surfaces
            .get(&surface)
            .map_or(TextureFormat::Bgra8UnormSrgb, |s| s.format)
    }

    pub(super) fn create_texture_impl(
        &self,
        device: DeviceHandle,
        extent: crate::backend::TextureExtent,
        format: TextureFormat,
        access: TextureKind,
        _flags: TextureFlags,
    ) -> Result<TextureHandle> {
        if !self.tables_mut().devices.contains_key(&device) {
            anyhow::bail!("Invalid device handle");
        }
        extent.validate()?;

        let handle = TextureHandle::alloc(&mut self.tables_mut().next_texture_handle);

        let next_slot = || {
            let slot = self.tables_mut().next_bindless_index;
            self.tables_mut().next_bindless_index += 1;
            slot
        };
        let has_storage = matches!(
            access,
            TextureKind::Direct | TextureKind::DirectInterpolated
        );
        let has_sampled = matches!(
            access,
            TextureKind::Interpolated | TextureKind::DirectInterpolated
        );
        let storage_indices: Vec<u32> = if has_storage {
            (0..extent.mip_levels).map(|_| next_slot()).collect()
        } else {
            Vec::new()
        };
        let sampled_bindless_index = has_sampled.then(next_slot);

        self.tables_mut().textures.insert(
            handle,
            MockTexture::new(
                device,
                (extent, format),
                (storage_indices, sampled_bindless_index),
            ),
        );

        self.log_mut().textures_created += 1;
        Ok(handle)
    }
}
