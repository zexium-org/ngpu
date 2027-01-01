use super::types::{
    LogicalDevice, RayTracingPipelineState, SharedLogicalDevice, SharedRayTracingPipelineTable,
    VulkanState,
};
use super::{DeviceHandle, RayTracingPipelineHandle};
use crate::backend::vulkan::sys;
use crate::checked::{CheckedAt, CheckedSpan};
use crate::sync::RwLockExt;
use anyhow::{Context, Result};

use std::collections::HashMap;

/// Trace recursion depth is 1 by API contract: miss and closest-hit
/// shaders must not call `TraceRay`. Payload size comes from the
/// SPIR-V declaration itself; ngpu imposes no cap.
const MAX_TRACE_RECURSION_DEPTH: u32 = 1;

fn align_up(value: u64, align: u64) -> u64 {
    let a = align.max(1);
    value.div_ceil(a) * a
}

fn create_sbt_buffer(
    instance: &sys::Instance,
    ld: &LogicalDevice,
    size: u64,
) -> Result<(sys::Buffer, sys::DeviceMemory, u64)> {
    let qf = ld.concurrent_queue_families();
    let usage = sys::BufferUsage::SHADER_BINDING_TABLE_KHR
        | sys::BufferUsage::SHADER_DEVICE_ADDRESS
        | sys::BufferUsage::TRANSFER_DST;
    let buffer_info = super::utils::with_buffer_sharing(
        sys::vk_struct!(sys::VkBufferCreateInfo {
            size: size.max(1),
            usage: usage.bits()
        }),
        qf.as_ref(),
    );
    let buffer =
        unsafe { ld.device.create_buffer(&buffer_info) }.context("RT SBT create_buffer")?;
    let bound = (|| -> Result<sys::DeviceMemory> {
        let req = unsafe { ld.device.get_buffer_memory_requirements(buffer) };
        let memory_type = super::utils::find_memory_type(
            instance,
            ld.physical_device,
            req.memoryTypeBits,
            sys::MemoryProperty::HOST_VISIBLE | sys::MemoryProperty::HOST_COHERENT,
        )
        .context("RT SBT memory type")?;
        let mut flags = sys::vk_struct!(sys::VkMemoryAllocateFlagsInfo {
            flags: sys::MemoryAllocate::DEVICE_ADDRESS.bits()
        });
        let alloc_info = sys::chain!(sys::vk_struct!(sys::VkMemoryAllocateInfo { allocationSize: req.size, memoryTypeIndex: memory_type }); &mut flags);
        let memory =
            unsafe { ld.device.allocate_memory(&alloc_info) }.context("RT SBT allocate_memory")?;
        if let Err(error) = unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe { ld.device.free_memory(memory) };
            return Err(anyhow::Error::from(error).context("RT SBT bind"));
        }
        Ok(memory)
    })();
    let memory = match bound {
        Ok(memory) => memory,
        Err(error) => {
            unsafe { ld.device.destroy_buffer(buffer) };
            return Err(error);
        }
    };
    let addr = {
        let info = sys::vk_struct!(sys::VkBufferDeviceAddressInfo {
            buffer: buffer.raw()
        });
        unsafe { ld.device.get_buffer_device_address(&info) }
    };
    Ok((buffer, memory, addr))
}

fn pipeline_stages(
    rgen: sys::ShaderModule,
    rmiss: sys::ShaderModule,
    rchit: sys::ShaderModule,
) -> [sys::VkPipelineShaderStageCreateInfo; 3] {
    let stage = |stage: sys::ShaderStage, module: sys::ShaderModule| {
        sys::vk_struct!(sys::VkPipelineShaderStageCreateInfo {
            stage: stage.bits(),
            module: module.raw(),
            pName: (c"main").as_ptr()
        })
    };
    [
        stage(sys::ShaderStage::RAYGEN_KHR, rgen),
        stage(sys::ShaderStage::MISS_KHR, rmiss),
        stage(sys::ShaderStage::CLOSEST_HIT_KHR, rchit),
    ]
}

/// Groups: 0 raygen, 1 miss, 2 triangles hit (matches `pipeline_stages`).
fn shader_groups() -> [sys::VkRayTracingShaderGroupCreateInfoKHR; 3] {
    let general = |shader: u32| {
        sys::vk_struct!(sys::VkRayTracingShaderGroupCreateInfoKHR {
            r#type: sys::VkRayTracingShaderGroupTypeKHR::RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
            generalShader: shader,
            closestHitShader: sys::VK_SHADER_UNUSED_KHR,
            anyHitShader: sys::VK_SHADER_UNUSED_KHR,
            intersectionShader: sys::VK_SHADER_UNUSED_KHR
        })
    };
    [
        general(0),
        general(1),
        sys::vk_struct!(sys::VkRayTracingShaderGroupCreateInfoKHR { r#type: sys::VkRayTracingShaderGroupTypeKHR::RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR, generalShader: sys::VK_SHADER_UNUSED_KHR, closestHitShader: 2, anyHitShader: sys::VK_SHADER_UNUSED_KHR, intersectionShader: sys::VK_SHADER_UNUSED_KHR }),
    ]
}

/// `handles` holds 3 group handles (`handle_size * 3` bytes), written at `region` stride.
fn write_sbt(
    ld: &LogicalDevice,
    sbt_memory: sys::DeviceMemory,
    sbt_size: u64,
    region: u64,
    handles: &[u8],
) -> Result<()> {
    let handle_size = ld.rt_shader_group_handle_size as usize;
    unsafe {
        let ptr = ld
            .map_memory2(sbt_memory, 0, sbt_size)
            .context("map RT SBT")?;
        let written = (|| -> Result<()> {
            let bytes =
                std::slice::from_raw_parts_mut(ptr.cast::<u8>(), usize::try_from(sbt_size)?);
            bytes.fill(0);
            for group in 0..3usize {
                let dst = usize::try_from(region)? * group;
                bytes
                    .span_mut(dst..dst + handle_size)?
                    .copy_from_slice(handles.span(handle_size * group..handle_size * (group + 1))?);
            }
            Ok(())
        })();
        let unmapped = ld.unmap_memory2(sbt_memory).context("unmap RT SBT");
        written?;
        unmapped?;
    }
    Ok(())
}

fn sbt_regions(base: u64, region: u64) -> [sys::VkStridedDeviceAddressRegionKHR; 3] {
    [0, 1, 2].map(|group| {
        sys::vk_plain!(sys::VkStridedDeviceAddressRegionKHR {
            deviceAddress: base + region * group,
            stride: region,
            size: region
        })
    })
}

/// Returns `(buffer, memory, address, region stride)`; on failure any SBT
/// buffer/memory created is destroyed (the pipeline remains the caller's).
fn create_sbt(
    instance: &sys::Instance,
    ld: &LogicalDevice,
    rtp: &sys::ext::RayTracingPipeline,
    pipeline: sys::Pipeline,
) -> Result<(sys::Buffer, sys::DeviceMemory, u64, u64)> {
    let handle_size = ld.rt_shader_group_handle_size as usize;
    let handles =
        unsafe { rtp.get_ray_tracing_shader_group_handles(pipeline, 0, 3, handle_size * 3) }
            .context("vkGetRayTracingShaderGroupHandlesKHR")?;

    let rec = align_up(
        u64::from(ld.rt_shader_group_handle_size),
        u64::from(ld.rt_shader_group_handle_alignment),
    );
    let region = align_up(rec, u64::from(ld.rt_shader_group_base_alignment));
    let sbt_size = region * 3;
    let (sbt_buffer, sbt_memory, sbt_addr) = create_sbt_buffer(instance, ld, sbt_size)?;
    if let Err(error) = write_sbt(ld, sbt_memory, sbt_size, region, &handles) {
        unsafe {
            ld.device.destroy_buffer(sbt_buffer);
            ld.device.free_memory(sbt_memory);
        }
        return Err(error);
    }
    Ok((sbt_buffer, sbt_memory, sbt_addr, region))
}

#[expect(clippy::too_many_arguments)]
pub(super) fn create(
    instance: &sys::Instance,
    devices: &HashMap<DeviceHandle, SharedLogicalDevice>,
    rt_pipelines: &SharedRayTracingPipelineTable,
    device_handle: DeviceHandle,
    rgen: sys::ShaderModule,
    rmiss: sys::ShaderModule,
    rchit: sys::ShaderModule,
    shader_debug_name: String,
) -> Result<RayTracingPipelineHandle> {
    let logical_device = devices
        .get(&device_handle)
        .context("Invalid device handle")?;
    let rtp = logical_device
        .rtp_khr
        .as_ref()
        .filter(|_| logical_device.rt_mesh.ray_tracing.pipelines)
        .context("Vulkan device has no ray tracing pipelines")?;
    let layout = logical_device
        .bindless_pipeline_layout
        .context("Bindless pipeline layout required")?;

    let stages = pipeline_stages(rgen, rmiss, rchit);
    let groups = shader_groups();

    let create_info = sys::vk_struct!(sys::VkRayTracingPipelineCreateInfoKHR {
        stageCount: sys::slice_len(&stages),
        pStages: sys::slice_ptr(&stages),
        groupCount: sys::slice_len(&groups),
        pGroups: sys::slice_ptr(&groups),
        maxPipelineRayRecursionDepth: MAX_TRACE_RECURSION_DEPTH,
        layout: layout.raw()
    });

    let pipelines = match unsafe {
        rtp.create_ray_tracing_pipelines(
            sys::DeferredOperation::NULL,
            logical_device.pipeline_cache,
            &[create_info],
        )
    } {
        Ok(pipelines) => pipelines,
        Err((created, error)) => {
            unsafe {
                for pipeline in created {
                    logical_device.device.destroy_pipeline(pipeline);
                }
            }
            anyhow::bail!("vkCreateRayTracingPipelinesKHR: {error:?}");
        }
    };
    let pipeline = match pipelines.at(0) {
        Ok(pipeline) => *pipeline,
        Err(error) => {
            unsafe {
                for created in pipelines {
                    logical_device.device.destroy_pipeline(created);
                }
            }
            return Err(error);
        }
    };
    unsafe {
        for extra in pipelines.into_iter().skip(1) {
            logical_device.device.destroy_pipeline(extra);
        }
    }

    let sbt = create_sbt(instance, logical_device, rtp, pipeline);
    let (sbt_buffer, sbt_memory, sbt_addr, region) = match sbt {
        Ok(sbt) => sbt,
        Err(error) => {
            unsafe { logical_device.device.destroy_pipeline(pipeline) };
            return Err(error);
        }
    };
    let [raygen, miss, hit] = sbt_regions(sbt_addr, region);
    let callable = sys::vk_plain!(sys::VkStridedDeviceAddressRegionKHR {});

    let handle = rt_pipelines.write_unpoisoned().alloc_handle();
    rt_pipelines.write_unpoisoned().entries.insert(
        handle,
        RayTracingPipelineState {
            device_handle,
            pipeline,
            layout,
            sbt_buffer,
            sbt_memory,
            raygen,
            miss,
            hit,
            callable,
            push_constant_categories: Vec::new(),
            binding_element_strides: Vec::new(),
            shader_debug_name,
        },
    );
    Ok(handle)
}

pub(super) fn destroy(
    devices: &HashMap<DeviceHandle, SharedLogicalDevice>,
    rt_pipelines: &SharedRayTracingPipelineTable,
    pipeline_handle: RayTracingPipelineHandle,
) {
    if let Some(ps) = rt_pipelines
        .write_unpoisoned()
        .entries
        .remove(&pipeline_handle)
        && let Some(ld) = devices.get(&ps.device_handle)
    {
        unsafe {
            let _ = ld.synchronized_device_wait_idle();
            ld.device.destroy_pipeline(ps.pipeline);
            ld.device.destroy_buffer(ps.sbt_buffer);
            ld.device.free_memory(ps.sbt_memory);
        }
    }
}

pub(super) fn bind_pipeline(
    ld: &LogicalDevice,
    cmd: sys::CommandBuffer,
    ps: &RayTracingPipelineState,
) {
    unsafe {
        ld.device.cmd_bind_pipeline(
            cmd,
            sys::VkPipelineBindPoint::PIPELINE_BIND_POINT_RAY_TRACING_KHR,
            ps.pipeline,
        );
    }
}

pub(super) fn cmd_trace_rays(
    ld: &LogicalDevice,
    cmd: sys::CommandBuffer,
    ps: &RayTracingPipelineState,
    width: u32,
    height: u32,
    depth: u32,
) -> Result<()> {
    let rtp = ld
        .rtp_khr
        .as_ref()
        .context("no ray tracing pipeline loader")?;
    eprintln!(
        "DIAG cmd_trace_rays {width}x{height}x{depth} raygen={:#x}/{}/{} miss={:#x}/{}/{} hit={:#x}/{}/{}",
        ps.raygen.deviceAddress,
        ps.raygen.stride,
        ps.raygen.size,
        ps.miss.deviceAddress,
        ps.miss.stride,
        ps.miss.size,
        ps.hit.deviceAddress,
        ps.hit.stride,
        ps.hit.size,
    );
    unsafe {
        rtp.cmd_trace_rays(
            cmd,
            &sys::ext::ShaderBindingTables {
                raygen: &ps.raygen,
                miss: &ps.miss,
                hit: &ps.hit,
                callable: &ps.callable,
            },
            [width, height, depth],
        );
    }
    Ok(())
}

pub(super) fn bind_rt_descriptor_set(ld: &LogicalDevice, cmd: sys::CommandBuffer) {
    if ld.rtp_khr.is_none() {
        return;
    }
    if let (Some(bindless_set), Some(bindless_layout)) =
        (ld.bindless_descriptor_set, ld.bindless_pipeline_layout)
    {
        unsafe {
            ld.device.cmd_bind_descriptor_sets(
                cmd,
                sys::VkPipelineBindPoint::PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                bindless_layout,
                0,
                std::slice::from_ref(&bindless_set),
                &[],
            );
        }
    }
}

/// Keeps `VulkanState` in the module graph for destroy-on-idle helpers.
pub(super) const fn _mark_state(_: &VulkanState) {}
