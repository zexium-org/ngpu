//! Vulkan ray-tracing pipelines and shader-binding tables.

use super::types::{
    LogicalDevice, RayTracingPipelineState, SharedLogicalDevice, SharedRayTracingPipelineTable, VulkanState,
};
use super::{DeviceHandle, RayTracingPipelineHandle};
use crate::checked::{CheckedAt, CheckedSpan};
use crate::sync::RwLockExt;
use anyhow::{Context, Result};
use ash::vk;
use std::collections::HashMap;

fn align_up(value: u64, align: u64) -> u64 {
    let a = align.max(1);
    value.div_ceil(a) * a
}

fn create_sbt_buffer(
    instance: &ash::Instance,
    ld: &LogicalDevice,
    size: u64,
) -> Result<(vk::Buffer, vk::DeviceMemory, u64)> {
    let qf = ld.concurrent_queue_families();
    let usage = vk::BufferUsageFlags::SHADER_BINDING_TABLE_KHR
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        | vk::BufferUsageFlags::TRANSFER_DST;
    let buffer_info = super::utils::with_buffer_sharing(
        vk::BufferCreateInfo::default().size(size.max(1)).usage(usage),
        qf.as_ref(),
    );
    let buffer = unsafe { ld.device.create_buffer(&buffer_info, None) }.context("RT SBT create_buffer")?;
    let req = unsafe { ld.device.get_buffer_memory_requirements(buffer) };
    let memory_type = super::utils::find_memory_type(
        instance,
        ld.physical_device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .context("RT SBT memory type")?;
    let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(memory_type)
        .push_next(&mut flags);
    let memory = unsafe { ld.device.allocate_memory(&alloc_info, None) }.context("RT SBT allocate_memory")?;
    unsafe { ld.device.bind_buffer_memory(buffer, memory, 0) }.context("RT SBT bind")?;
    let addr = {
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        unsafe { ld.device.get_buffer_device_address(&info) }
    };
    Ok((buffer, memory, addr))
}

fn pipeline_stages(
    rgen: vk::ShaderModule,
    rmiss: vk::ShaderModule,
    rchit: vk::ShaderModule,
) -> [vk::PipelineShaderStageCreateInfo<'static>; 3] {
    let stage = |stage: vk::ShaderStageFlags, module: vk::ShaderModule| {
        vk::PipelineShaderStageCreateInfo::default()
            .stage(stage)
            .module(module)
            .name(c"main")
    };
    [
        stage(vk::ShaderStageFlags::RAYGEN_KHR, rgen),
        stage(vk::ShaderStageFlags::MISS_KHR, rmiss),
        stage(vk::ShaderStageFlags::CLOSEST_HIT_KHR, rchit),
    ]
}

/// グループ 0 = raygen、1 = miss、2 = triangles hit group（`pipeline_stages` の添字に対応）。
fn shader_groups() -> [vk::RayTracingShaderGroupCreateInfoKHR<'static>; 3] {
    let general = |shader: u32| {
        vk::RayTracingShaderGroupCreateInfoKHR::default()
            .ty(vk::RayTracingShaderGroupTypeKHR::GENERAL)
            .general_shader(shader)
            .closest_hit_shader(vk::SHADER_UNUSED_KHR)
            .any_hit_shader(vk::SHADER_UNUSED_KHR)
            .intersection_shader(vk::SHADER_UNUSED_KHR)
    };
    [
        general(0),
        general(1),
        vk::RayTracingShaderGroupCreateInfoKHR::default()
            .ty(vk::RayTracingShaderGroupTypeKHR::TRIANGLES_HIT_GROUP)
            .general_shader(vk::SHADER_UNUSED_KHR)
            .closest_hit_shader(2)
            .any_hit_shader(vk::SHADER_UNUSED_KHR)
            .intersection_shader(vk::SHADER_UNUSED_KHR),
    ]
}

/// raygen / miss / hit の 3 グループハンドルを SBT メモリへ `region` 間隔で書き込む。
///
/// `handles` は 3 グループ分（`handle_size * 3` バイト）の連続列。
fn write_sbt(ld: &LogicalDevice, sbt_memory: vk::DeviceMemory, sbt_size: u64, region: u64, handles: &[u8]) -> Result<()> {
    let handle_size = ld.rt_shader_group_handle_size as usize;
    // SAFETY: `sbt_memory` は HOST_VISIBLE かつ `sbt_size` バイト以上で確保済み・未マップ。
    // `bytes` は `map_memory` が返した `sbt_size` バイトの排他的領域を指し、`unmap_memory` までの
    // 関数内でのみ生存する。以降の書き込みは `span_mut` の境界検査を通る。エラー経路でも
    // マップは残るが、メモリ自体が後続の destroy で解放されるため参照は残らない。
    unsafe {
        let ptr = ld
            .device
            .map_memory(sbt_memory, 0, sbt_size, vk::MemoryMapFlags::empty())
            .context("map RT SBT")?;
        let bytes = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), usize::try_from(sbt_size)?);
        bytes.fill(0);
        for group in 0..3usize {
            let dst = usize::try_from(region)? * group;
            bytes
                .span_mut(dst..dst + handle_size)?
                .copy_from_slice(handles.span(handle_size * group..handle_size * (group + 1))?);
        }
        ld.device.unmap_memory(sbt_memory);
    }
    Ok(())
}

/// SBT 先頭アドレスから raygen / miss / hit の各リージョンを導出する。
fn sbt_regions(base: u64, region: u64) -> [vk::StridedDeviceAddressRegionKHR; 3] {
    [0, 1, 2].map(|group| vk::StridedDeviceAddressRegionKHR {
        device_address: base + region * group,
        stride: region,
        size: region,
    })
}

#[expect(clippy::too_many_arguments)]
pub(super) fn create(
    instance: &ash::Instance,
    devices: &HashMap<DeviceHandle, SharedLogicalDevice>,
    rt_pipelines: &SharedRayTracingPipelineTable,
    device_handle: DeviceHandle,
    rgen: vk::ShaderModule,
    rmiss: vk::ShaderModule,
    rchit: vk::ShaderModule,
    shader_debug_name: String,
) -> Result<RayTracingPipelineHandle> {
    let logical_device = devices.get(&device_handle).context("Invalid device handle")?;
    let rtp = logical_device
        .rtp_khr
        .as_ref()
        .filter(|_| logical_device.ray_tracing_pipelines)
        .context("Vulkan device has no ray tracing pipelines")?;
    let layout = logical_device
        .bindless_pipeline_layout
        .context("Bindless pipeline layout required")?;

    let stages = pipeline_stages(rgen, rmiss, rchit);
    let groups = shader_groups();

    let create_info = vk::RayTracingPipelineCreateInfoKHR::default()
        .stages(&stages)
        .groups(&groups)
        .max_pipeline_ray_recursion_depth(1)
        .layout(layout);

    let pipelines = unsafe {
        rtp.create_ray_tracing_pipelines(
            vk::DeferredOperationKHR::null(),
            logical_device.pipeline_cache,
            &[create_info],
            None,
        )
    }
    .map_err(|e| anyhow::anyhow!("vkCreateRayTracingPipelinesKHR: {e:?}"))?;
    let pipeline = *pipelines.at(0)?;

    let handle_size = logical_device.rt_shader_group_handle_size as usize;
    let handles = unsafe { rtp.get_ray_tracing_shader_group_handles(pipeline, 0, 3, handle_size * 3) }
        .context("vkGetRayTracingShaderGroupHandlesKHR")?;

    let rec = align_up(
        u64::from(logical_device.rt_shader_group_handle_size),
        u64::from(logical_device.rt_shader_group_handle_alignment),
    );
    let region = align_up(rec, u64::from(logical_device.rt_shader_group_base_alignment));
    let sbt_size = region * 3;
    let (sbt_buffer, sbt_memory, sbt_addr) = create_sbt_buffer(instance, logical_device, sbt_size)?;

    write_sbt(logical_device, sbt_memory, sbt_size, region, &handles)?;
    let [raygen, miss, hit] = sbt_regions(sbt_addr, region);
    let callable = vk::StridedDeviceAddressRegionKHR::default();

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
    if let Some(ps) = rt_pipelines.write_unpoisoned().entries.remove(&pipeline_handle)
        && let Some(ld) = devices.get(&ps.device_handle)
    {
        unsafe {
            let _ = ld.synchronized_device_wait_idle();
            ld.device.destroy_pipeline(ps.pipeline, None);
            ld.device.destroy_buffer(ps.sbt_buffer, None);
            ld.device.free_memory(ps.sbt_memory, None);
        }
    }
}

pub(super) fn bind_pipeline(ld: &LogicalDevice, cmd: vk::CommandBuffer, ps: &RayTracingPipelineState) {
    unsafe {
        ld.device
            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::RAY_TRACING_KHR, ps.pipeline);
    }
}

pub(super) fn cmd_trace_rays(
    ld: &LogicalDevice,
    cmd: vk::CommandBuffer,
    ps: &RayTracingPipelineState,
    width: u32,
    height: u32,
    depth: u32,
) -> Result<()> {
    let rtp = ld.rtp_khr.as_ref().context("no ray tracing pipeline loader")?;
    eprintln!(
        "DIAG cmd_trace_rays {width}x{height}x{depth} raygen={:#x}/{}/{} miss={:#x}/{}/{} hit={:#x}/{}/{}",
        ps.raygen.device_address,
        ps.raygen.stride,
        ps.raygen.size,
        ps.miss.device_address,
        ps.miss.stride,
        ps.miss.size,
        ps.hit.device_address,
        ps.hit.stride,
        ps.hit.size,
    );
    unsafe {
        rtp.cmd_trace_rays(
            cmd,
            &ps.raygen,
            &ps.miss,
            &ps.hit,
            &ps.callable,
            width.max(1),
            height.max(1),
            depth.max(1),
        );
    }
    Ok(())
}

pub(super) fn bind_rt_descriptor_set(ld: &LogicalDevice, cmd: vk::CommandBuffer) {
    if ld.rtp_khr.is_none() {
        return;
    }
    if let (Some(bindless_set), Some(bindless_layout)) = (ld.bindless_descriptor_set, ld.bindless_pipeline_layout) {
        unsafe {
            ld.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::RAY_TRACING_KHR,
                bindless_layout,
                0,
                std::slice::from_ref(&bindless_set),
                &[],
            );
        }
    }
}

/// Used only to keep `VulkanState` in the module graph for destroy-on-idle helpers.
pub(super) const fn _mark_state(_: &VulkanState) {}
