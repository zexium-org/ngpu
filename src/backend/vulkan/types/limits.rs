//! Device limits queried once at enumeration (core `limits` plus the
//! Vulkan 1.1/1.2/1.3, mesh-shader, and acceleration-structure property
//! structs) and the pure checks creation entry points run against them.
//! Every check rejects with the requested value and the device limit
//! instead of letting the driver fail (or the validation layer report a
//! VU) later; nothing is clamped silently.

use crate::backend::vulkan::sys;
use crate::types::{ColorTargetState, VertexBufferLayout};
use anyhow::Result;

/// Update-after-bind descriptor ceilings (Vulkan 1.2 properties, plus the
/// acceleration-structure count from its own property struct). The
/// bindless set is one set in one pool bound through one pipeline layout
/// with all stages, so set, per-stage, resource-total, and all-pools
/// limits all apply to it at setup.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DescriptorUpdateAfterBindLimits {
    pub samplers: u32,
    pub uniform_buffers: u32,
    pub storage_buffers: u32,
    pub sampled_images: u32,
    pub storage_images: u32,
    pub per_stage_samplers: u32,
    pub per_stage_uniform_buffers: u32,
    pub per_stage_storage_buffers: u32,
    pub per_stage_sampled_images: u32,
    pub per_stage_storage_images: u32,
    pub per_stage_resources: u32,
    pub all_pools_total: u32,
}

/// Mesh/task dispatch ceilings; `None` in [`DeviceLimits`] when mesh
/// shaders are not enabled on the device. Held on the logical device for
/// the render-command dispatch check (`x * y * z` against the totals).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MeshLimits {
    pub mesh_work_group_total: u32,
    pub mesh_work_groups: [u32; 3],
    pub task_work_group_total: u32,
    pub task_work_groups: [u32; 3],
}

/// Acceleration-structure ceilings; `None` in [`DeviceLimits`] when
/// acceleration structures are not enabled on the device.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AccelLimits {
    /// Held for multi-geometry builds; one geometry today.
    pub max_geometry_count: u64,
    pub max_instance_count: u64,
    pub max_primitive_count: u64,
    pub max_descriptor_set_update_after_bind: u32,
    pub max_per_stage_descriptor_update_after_bind: u32,
    /// `minAccelerationStructureScratchOffsetAlignment`: the scratch
    /// device address handed to a build must be aligned to this.
    pub scratch_offset_alignment: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DeviceLimits {
    pub max_image_dimension_2d: u32,
    pub max_uniform_buffer_range: u64,
    pub max_storage_buffer_range: u64,
    /// `minStorageBufferOffsetAlignment`: storage descriptor offsets
    /// (window starts) must be multiples of this.
    pub min_storage_buffer_offset_alignment: u64,
    /// `optimalBufferCopyOffsetAlignment`: optimal (not required)
    /// staging-chunk offset alignment for buffer copies.
    pub optimal_buffer_copy_offset_alignment: u64,
    pub max_vertex_input_attributes: u32,
    pub max_vertex_input_attribute_offset: u32,
    pub max_vertex_input_binding_stride: u32,
    pub max_fragment_output_attachments: u32,
    pub max_color_attachments: u32,
    pub max_framebuffer_width: u32,
    pub max_framebuffer_height: u32,
    pub max_viewport_dimensions: [u32; 2],
    /// Effective anisotropy ceiling; 1.0 when `samplerAnisotropy` is off.
    pub max_sampler_anisotropy: f32,
    /// `independentBlend` feature as enabled at device creation.
    pub independent_blend: bool,
    /// Vulkan 1.1 `maxMemoryAllocationSize`.
    pub max_memory_allocation_size: u64,
    /// Vulkan 1.3 `maxBufferSize`.
    pub max_buffer_size: u64,
    pub descriptor_update_after_bind: DescriptorUpdateAfterBindLimits,
    pub mesh: Option<MeshLimits>,
    pub accel: Option<AccelLimits>,
}

impl DeviceLimits {
    pub fn from_properties(
        properties: &sys::VkPhysicalDeviceProperties,
        features: &sys::VkPhysicalDeviceFeatures,
        props11: &sys::VkPhysicalDeviceVulkan11Properties,
        props12: &sys::VkPhysicalDeviceVulkan12Properties,
        props13: &sys::VkPhysicalDeviceVulkan13Properties,
        mesh: Option<&sys::VkPhysicalDeviceMeshShaderPropertiesEXT>,
        accel: Option<&sys::VkPhysicalDeviceAccelerationStructurePropertiesKHR>,
    ) -> Self {
        let limits = &properties.limits;
        Self {
            max_image_dimension_2d: limits.maxImageDimension2D,
            max_uniform_buffer_range: u64::from(limits.maxUniformBufferRange),
            max_storage_buffer_range: u64::from(limits.maxStorageBufferRange),
            min_storage_buffer_offset_alignment: limits.minStorageBufferOffsetAlignment,
            optimal_buffer_copy_offset_alignment: limits.optimalBufferCopyOffsetAlignment.max(1),
            max_vertex_input_attributes: limits.maxVertexInputAttributes,
            max_vertex_input_attribute_offset: limits.maxVertexInputAttributeOffset,
            max_vertex_input_binding_stride: limits.maxVertexInputBindingStride,
            max_fragment_output_attachments: limits.maxFragmentOutputAttachments,
            max_color_attachments: limits.maxColorAttachments,
            max_framebuffer_width: limits.maxFramebufferWidth,
            max_framebuffer_height: limits.maxFramebufferHeight,
            max_viewport_dimensions: limits.maxViewportDimensions,
            max_sampler_anisotropy: if features.samplerAnisotropy == sys::VK_FALSE {
                1.0
            } else {
                // No 16.0 ceiling here: `maxSamplerAnisotropy` is the
                // queried device limit and the sampler path clamps to
                // it once; a second clamp would hide larger limits.
                limits.maxSamplerAnisotropy.max(1.0)
            },
            independent_blend: features.independentBlend != sys::VK_FALSE,
            max_memory_allocation_size: props11.maxMemoryAllocationSize,
            max_buffer_size: props13.maxBufferSize,
            descriptor_update_after_bind: DescriptorUpdateAfterBindLimits {
                samplers: props12.maxDescriptorSetUpdateAfterBindSamplers,
                uniform_buffers: props12.maxDescriptorSetUpdateAfterBindUniformBuffers,
                storage_buffers: props12.maxDescriptorSetUpdateAfterBindStorageBuffers,
                sampled_images: props12.maxDescriptorSetUpdateAfterBindSampledImages,
                storage_images: props12.maxDescriptorSetUpdateAfterBindStorageImages,
                per_stage_samplers: props12.maxPerStageDescriptorUpdateAfterBindSamplers,
                per_stage_uniform_buffers: props12
                    .maxPerStageDescriptorUpdateAfterBindUniformBuffers,
                per_stage_storage_buffers: props12
                    .maxPerStageDescriptorUpdateAfterBindStorageBuffers,
                per_stage_sampled_images: props12.maxPerStageDescriptorUpdateAfterBindSampledImages,
                per_stage_storage_images: props12.maxPerStageDescriptorUpdateAfterBindStorageImages,
                per_stage_resources: props12.maxPerStageUpdateAfterBindResources,
                all_pools_total: props12.maxUpdateAfterBindDescriptorsInAllPools,
            },
            mesh: mesh.map(|mesh| MeshLimits {
                mesh_work_group_total: mesh.maxMeshWorkGroupTotalCount,
                mesh_work_groups: mesh.maxMeshWorkGroupCount,
                task_work_group_total: mesh.maxTaskWorkGroupTotalCount,
                task_work_groups: mesh.maxTaskWorkGroupCount,
            }),
            accel: accel.map(|accel| AccelLimits {
                max_geometry_count: accel.maxGeometryCount,
                max_instance_count: accel.maxInstanceCount,
                max_primitive_count: accel.maxPrimitiveCount,
                max_descriptor_set_update_after_bind: accel
                    .maxDescriptorSetUpdateAfterBindAccelerationStructures,
                max_per_stage_descriptor_update_after_bind: accel
                    .maxPerStageDescriptorUpdateAfterBindAccelerationStructures,
                scratch_offset_alignment: accel.minAccelerationStructureScratchOffsetAlignment,
            }),
        }
    }

    /// Buffer creation: allocation size against `maxBufferSize` and
    /// `maxMemoryAllocationSize`; a uniform (broadcast) buffer's whole
    /// logical size becomes one descriptor range (there is no window
    /// path for uniform buffers), so it must fit `maxUniformBufferRange`.
    pub fn validate_buffer(
        &self,
        allocation_size: u64,
        logical_size: u64,
        uniform: bool,
    ) -> Result<()> {
        anyhow::ensure!(allocation_size > 0, "buffer size must be non-zero");
        anyhow::ensure!(
            allocation_size <= self.max_buffer_size,
            "buffer size {allocation_size} exceeds device maxBufferSize {}",
            self.max_buffer_size
        );
        self.validate_memory_allocation(allocation_size)?;
        if uniform {
            let range = logical_size.max(1);
            anyhow::ensure!(
                range <= self.max_uniform_buffer_range,
                "uniform buffer size {range} exceeds device maxUniformBufferRange {}; \
                 uniform buffers bind as a single descriptor range",
                self.max_uniform_buffer_range
            );
        }
        Ok(())
    }

    /// One `vkAllocateMemory` size against `maxMemoryAllocationSize`.
    pub fn validate_memory_allocation(&self, size: u64) -> Result<()> {
        anyhow::ensure!(
            size <= self.max_memory_allocation_size,
            "memory allocation size {size} exceeds device maxMemoryAllocationSize {}",
            self.max_memory_allocation_size
        );
        Ok(())
    }

    /// Render-target extent against framebuffer and viewport ceilings,
    /// and its color count against `maxColorAttachments`.
    pub fn validate_render_target(
        &self,
        width: u32,
        height: u32,
        color_count: usize,
    ) -> Result<()> {
        anyhow::ensure!(
            width > 0 && height > 0,
            "render target extent must be non-zero, got {width}x{height}"
        );
        let max_width = self
            .max_framebuffer_width
            .min(self.max_viewport_dimensions[0]);
        let max_height = self
            .max_framebuffer_height
            .min(self.max_viewport_dimensions[1]);
        anyhow::ensure!(
            width <= max_width && height <= max_height,
            "render target {width}x{height} exceeds device limit {max_width}x{max_height} \
             (maxFramebuffer {}x{}, maxViewportDimensions {:?})",
            self.max_framebuffer_width,
            self.max_framebuffer_height,
            self.max_viewport_dimensions
        );
        anyhow::ensure!(
            color_count <= self.max_color_attachments as usize,
            "render target color count {color_count} exceeds device maxColorAttachments {}",
            self.max_color_attachments
        );
        Ok(())
    }

    /// Pipeline color targets: count against fragment-output and color
    /// attachment ceilings; without `independentBlend` every attachment
    /// state (blend and write mask) must be identical.
    pub fn validate_color_targets(&self, targets: &[ColorTargetState]) -> Result<()> {
        anyhow::ensure!(
            targets.len() <= self.max_fragment_output_attachments as usize,
            "pipeline color target count {} exceeds device maxFragmentOutputAttachments {}",
            targets.len(),
            self.max_fragment_output_attachments
        );
        anyhow::ensure!(
            targets.len() <= self.max_color_attachments as usize,
            "pipeline color target count {} exceeds device maxColorAttachments {}",
            targets.len(),
            self.max_color_attachments
        );
        if !self.independent_blend
            && let Some((first, rest)) = targets.split_first()
        {
            anyhow::ensure!(
                rest.iter()
                    .all(|target| target.blend == first.blend
                        && target.write_mask == first.write_mask),
                "pipeline color targets differ in blend or write mask, but this device \
                 does not support independentBlend"
            );
        }
        Ok(())
    }

    /// Vertex input: attribute count, locations, offsets, and stride
    /// against the `maxVertexInput*` limits. An empty layout binds no
    /// vertex buffer, so its stride is not checked.
    pub fn validate_vertex_input(&self, layout: &VertexBufferLayout) -> Result<()> {
        if layout.attributes.is_empty() {
            return Ok(());
        }
        anyhow::ensure!(
            layout.attributes.len() <= self.max_vertex_input_attributes as usize,
            "vertex attribute count {} exceeds device maxVertexInputAttributes {}",
            layout.attributes.len(),
            self.max_vertex_input_attributes
        );
        anyhow::ensure!(
            layout.stride <= self.max_vertex_input_binding_stride,
            "vertex stride {} exceeds device maxVertexInputBindingStride {}",
            layout.stride,
            self.max_vertex_input_binding_stride
        );
        for (index, attribute) in layout.attributes.iter().enumerate() {
            anyhow::ensure!(
                attribute.location < self.max_vertex_input_attributes,
                "vertex attribute location {} is not below device \
                 maxVertexInputAttributes {}",
                attribute.location,
                self.max_vertex_input_attributes
            );
            anyhow::ensure!(
                attribute.offset <= self.max_vertex_input_attribute_offset,
                "vertex attribute offset {} exceeds device \
                 maxVertexInputAttributeOffset {}",
                attribute.offset,
                self.max_vertex_input_attribute_offset
            );
            anyhow::ensure!(
                layout
                    .attributes
                    .iter()
                    .take(index)
                    .all(|prior| prior.location != attribute.location),
                "duplicate vertex attribute location {}",
                attribute.location
            );
        }
        Ok(())
    }

    /// Acceleration-structure creation count: triangles for a BLAS
    /// against `maxPrimitiveCount`, instances for a TLAS against
    /// `maxInstanceCount`.
    pub fn validate_accel_count(&self, top_level: bool, count: u32) -> Result<()> {
        let accel = self
            .accel
            .ok_or_else(|| anyhow::anyhow!("acceleration structures are not enabled"))?;
        let (name, limit) = if top_level {
            ("maxInstanceCount", accel.max_instance_count)
        } else {
            ("maxPrimitiveCount", accel.max_primitive_count)
        };
        anyhow::ensure!(
            u64::from(count) <= limit,
            "acceleration structure count {count} exceeds device {name} {limit}"
        );
        Ok(())
    }

    /// Scratch allocation size: the build size plus alignment padding,
    /// so the aligned scratch address (see [`scratch_address_offset`])
    /// still leaves the full build size inside the buffer.
    pub fn padded_scratch_size(&self, scratch_size: u64) -> u64 {
        let alignment = self
            .accel
            .map_or(1, |accel| u64::from(accel.scratch_offset_alignment))
            .max(1);
        scratch_size
            .div_ceil(alignment)
            .saturating_mul(alignment)
            .saturating_add(alignment)
    }
}

impl DeviceLimits {
    /// Effective per-category bindless capacity for `requested`
    /// (`RuntimeDescriptor::bindless_capacity`): the largest count every
    /// update-after-bind ceiling admits for the bindless set (five
    /// bindings, six with acceleration structures) — each category's
    /// set limit, each per-stage limit, the per-stage resource total
    /// and the all-pools total divided by the binding count, and the
    /// acceleration-structure limits when enabled.
    ///
    /// `None` resolves to `DEFAULT_BINDLESS_CAPACITY` lowered to that
    /// maximum, so a device below the portable default still creates
    /// (with the smaller capacity reported through
    /// `max_bindless_slots_per_category`). A request above the maximum
    /// is an explicit error, never a clamp. A capacity at or below
    /// `FRAME_TABLE_USER_SLOT_BASE` leaves no slot for program
    /// resources (the frame table reserves the low storage slots) and
    /// is likewise an explicit error, whether requested or imposed by
    /// the device.
    pub fn bindless_capacity(
        &self,
        requested: Option<std::num::NonZeroU32>,
        enable_accel: bool,
    ) -> Result<u32> {
        let uab = self.descriptor_update_after_bind;
        let binding_count = if enable_accel { 6 } else { 5 };
        let mut maximum = [
            uab.samplers,
            uab.uniform_buffers,
            uab.storage_buffers,
            uab.sampled_images,
            uab.storage_images,
            uab.per_stage_samplers,
            uab.per_stage_uniform_buffers,
            uab.per_stage_storage_buffers,
            uab.per_stage_sampled_images,
            uab.per_stage_storage_images,
            uab.per_stage_resources / binding_count,
            uab.all_pools_total / binding_count,
        ]
        .into_iter()
        .min()
        .unwrap_or(0);
        if enable_accel {
            let accel = self.accel.ok_or_else(|| {
                anyhow::anyhow!(
                    "acceleration structures enabled but no acceleration-structure \
                     properties were queried"
                )
            })?;
            maximum = maximum
                .min(accel.max_descriptor_set_update_after_bind)
                .min(accel.max_per_stage_descriptor_update_after_bind);
        }
        let capacity = match requested {
            Some(requested) => {
                let requested = requested.get();
                anyhow::ensure!(
                    requested <= maximum,
                    "bindless_capacity {requested} exceeds this device's maximum \
                     {maximum} per category (update-after-bind descriptor limits)"
                );
                requested
            }
            None => crate::runtime::DEFAULT_BINDLESS_CAPACITY.get().min(maximum),
        };
        anyhow::ensure!(
            capacity > crate::frame_table::FRAME_TABLE_USER_SLOT_BASE,
            "bindless capacity {capacity} leaves no slot for program resources: \
             the frame table reserves storage slots \
             0..{} (device maximum {maximum} per category)",
            crate::frame_table::FRAME_TABLE_USER_SLOT_BASE
        );
        Ok(capacity)
    }
}

/// Offset to add to a scratch buffer's device address so the build's
/// scratch address meets `minAccelerationStructureScratchOffsetAlignment`.
pub const fn scratch_address_offset(address: u64, alignment: u32) -> u64 {
    let alignment = if alignment == 0 { 1 } else { alignment } as u64;
    address.div_ceil(alignment) * alignment - address
}

/// Format-specific image ceilings from
/// `vkGetPhysicalDeviceImageFormatProperties`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageFormatLimits {
    pub max_width: u32,
    pub max_height: u32,
    pub max_mip_levels: u32,
    pub max_resource_size: u64,
    /// `VkSampleCountFlags` bits.
    pub sample_counts: u32,
}

impl From<sys::VkImageFormatProperties> for ImageFormatLimits {
    fn from(properties: sys::VkImageFormatProperties) -> Self {
        Self {
            max_width: properties.maxExtent.width,
            max_height: properties.maxExtent.height,
            max_mip_levels: properties.maxMipLevels,
            max_resource_size: properties.maxResourceSize,
            sample_counts: properties.sampleCounts,
        }
    }
}

impl DeviceLimits {
    /// Image extent and mip count against the core 2D ceiling and the
    /// format-specific properties; `required_samples` is a
    /// `VkSampleCountFlags` bit the format must support.
    pub fn validate_image(
        &self,
        width: u32,
        height: u32,
        mip_levels: u32,
        required_samples: u32,
        format: &ImageFormatLimits,
    ) -> Result<()> {
        anyhow::ensure!(
            width <= self.max_image_dimension_2d && height <= self.max_image_dimension_2d,
            "image extent {width}x{height} exceeds device maxImageDimension2D {}",
            self.max_image_dimension_2d
        );
        anyhow::ensure!(
            width <= format.max_width && height <= format.max_height,
            "image extent {width}x{height} exceeds format limit {}x{}",
            format.max_width,
            format.max_height
        );
        anyhow::ensure!(
            mip_levels <= format.max_mip_levels,
            "image mip_levels {mip_levels} exceeds format limit {}",
            format.max_mip_levels
        );
        anyhow::ensure!(
            format.sample_counts & required_samples == required_samples,
            "image sample count bits {required_samples:#x} not supported for this format \
             (supported {:#x})",
            format.sample_counts
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
