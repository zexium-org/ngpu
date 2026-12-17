//! `VK_KHR_ray_tracing_pipeline` commands.

use core::ffi::c_void;
use core::ptr;

use vulkane::raw::bindings::*;

use crate::backend::vulkan::sys::command::{count, required};
use crate::backend::vulkan::sys::device::Device;
use crate::backend::vulkan::sys::error::{RawResult, Error, InitError, Result, check};
use crate::backend::vulkan::sys::handle::*;

/// `VK_KHR_ray_tracing_pipeline` commands.
#[derive(Clone, Copy)]
struct Fns {
    cmd_trace_rays: unsafe extern "system" fn(
        *mut c_void,
        *const VkStridedDeviceAddressRegionKHR,
        *const VkStridedDeviceAddressRegionKHR,
        *const VkStridedDeviceAddressRegionKHR,
        *const VkStridedDeviceAddressRegionKHR,
        u32,
        u32,
        u32,
    ),
    create: unsafe extern "system" fn(
        *mut c_void,
        u64,
        u64,
        u32,
        *const VkRayTracingPipelineCreateInfoKHR,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    get_handles:
        unsafe extern "system" fn(*mut c_void, u64, u32, u32, usize, *mut c_void) -> RawResult,
}

impl Fns {
    fn resolve(table: &VkDeviceDispatchTable) -> Result<Self, InitError> {
        Ok(Self {
            cmd_trace_rays: required(table.vkCmdTraceRaysKHR, "vkCmdTraceRaysKHR")?,
            create: required(
                table.vkCreateRayTracingPipelinesKHR,
                "vkCreateRayTracingPipelinesKHR",
            )?,
            get_handles: required(
                table.vkGetRayTracingShaderGroupHandlesKHR,
                "vkGetRayTracingShaderGroupHandlesKHR",
            )?,
        })
    }
}

pub struct RayTracingPipeline {
    device: Device,
    fns: Fns,
}

impl RayTracingPipeline {
    /// Resolves the commands from the device table. Fails when the extension commands
    /// are missing (extension not enabled at device creation).
    pub fn new(device: &Device) -> Result<Self, InitError> {
        Ok(Self {
            fns: Fns::resolve(device.table())?,
            device: device.clone(),
        })
    }

    pub unsafe fn cmd_trace_rays(
        &self,
        command_buffer: CommandBuffer,
        raygen: &VkStridedDeviceAddressRegionKHR,
        miss: &VkStridedDeviceAddressRegionKHR,
        hit: &VkStridedDeviceAddressRegionKHR,
        callable: &VkStridedDeviceAddressRegionKHR,
        width: u32,
        height: u32,
        depth: u32,
    ) {
        unsafe {
            (self.fns.cmd_trace_rays)(
                command_buffer.raw(),
                raygen,
                miss,
                hit,
                callable,
                width,
                height,
                depth,
            )
        };
    }

    /// On failure the handles created so far are returned with the error.
    pub unsafe fn create_ray_tracing_pipelines(
        &self,
        deferred_operation: DeferredOperation,
        cache: PipelineCache,
        infos: &[VkRayTracingPipelineCreateInfoKHR],
    ) -> Result<Vec<Pipeline>, (Vec<Pipeline>, Error)> {
        let len = count(infos.len()).map_err(|error| (Vec::new(), error))?;
        let mut pipelines = vec![Pipeline::NULL; infos.len()];
        let result = unsafe {
            (self.fns.create)(
                self.device.handle().raw(),
                deferred_operation.raw(),
                cache.raw(),
                len,
                infos.as_ptr(),
                ptr::null(),
                pipelines.as_mut_ptr().cast::<u64>(),
            )
        };
        match check(result) {
            Ok(()) => Ok(pipelines),
            Err(error) => Err((pipelines, error)),
        }
    }

    pub unsafe fn get_ray_tracing_shader_group_handles(
        &self,
        pipeline: Pipeline,
        first_group: u32,
        group_count: u32,
        data_size: usize,
    ) -> Result<Vec<u8>> {
        let mut data = vec![0u8; data_size];
        check(unsafe {
            (self.fns.get_handles)(
                self.device.handle().raw(),
                pipeline.raw(),
                first_group,
                group_count,
                data_size,
                data.as_mut_ptr().cast::<c_void>(),
            )
        })?;
        Ok(data)
    }
}
