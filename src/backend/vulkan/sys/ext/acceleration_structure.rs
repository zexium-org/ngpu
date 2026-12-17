//! `VK_KHR_acceleration_structure` commands.

use core::ffi::c_void;
use core::ptr;

use vulkane::raw::bindings::{
    VkAccelerationStructureBuildGeometryInfoKHR, VkAccelerationStructureBuildRangeInfoKHR,
    VkAccelerationStructureBuildSizesInfoKHR, VkAccelerationStructureBuildTypeKHR,
    VkAccelerationStructureCreateInfoKHR, VkAccelerationStructureDeviceAddressInfoKHR,
    VkAllocationCallbacks, VkDeviceDispatchTable,
};

use crate::backend::vulkan::sys::command::{count, required};
use crate::backend::vulkan::sys::device::Device;
use crate::backend::vulkan::sys::error::{Error, InitError, RawResult, Result, check};
use crate::backend::vulkan::sys::handle::{AccelerationStructureHandle, CommandBuffer};

/// `VK_KHR_acceleration_structure` commands.
#[derive(Clone, Copy)]
struct Fns {
    create: unsafe extern "system" fn(
        *mut c_void,
        *const VkAccelerationStructureCreateInfoKHR,
        *const VkAllocationCallbacks,
        *mut u64,
    ) -> RawResult,
    destroy: unsafe extern "system" fn(*mut c_void, u64, *const VkAllocationCallbacks),
    cmd_build: unsafe extern "system" fn(
        *mut c_void,
        u32,
        *const VkAccelerationStructureBuildGeometryInfoKHR,
        *const *const VkAccelerationStructureBuildRangeInfoKHR,
    ),
    get_address: unsafe extern "system" fn(
        *mut c_void,
        *const VkAccelerationStructureDeviceAddressInfoKHR,
    ) -> u64,
    get_build_sizes: unsafe extern "system" fn(
        *mut c_void,
        VkAccelerationStructureBuildTypeKHR,
        *const VkAccelerationStructureBuildGeometryInfoKHR,
        *const u32,
        *mut VkAccelerationStructureBuildSizesInfoKHR,
    ),
}

impl Fns {
    fn resolve(table: &VkDeviceDispatchTable) -> Result<Self, InitError> {
        Ok(Self {
            create: required(
                table.vkCreateAccelerationStructureKHR,
                "vkCreateAccelerationStructureKHR",
            )?,
            destroy: required(
                table.vkDestroyAccelerationStructureKHR,
                "vkDestroyAccelerationStructureKHR",
            )?,
            cmd_build: required(
                table.vkCmdBuildAccelerationStructuresKHR,
                "vkCmdBuildAccelerationStructuresKHR",
            )?,
            get_address: required(
                table.vkGetAccelerationStructureDeviceAddressKHR,
                "vkGetAccelerationStructureDeviceAddressKHR",
            )?,
            get_build_sizes: required(
                table.vkGetAccelerationStructureBuildSizesKHR,
                "vkGetAccelerationStructureBuildSizesKHR",
            )?,
        })
    }
}

pub struct AccelerationStructure {
    device: Device,
    fns: Fns,
}

impl AccelerationStructure {
    /// Resolves the commands from the device table. Fails when the extension commands
    /// are missing (extension not enabled at device creation).
    pub fn new(device: &Device) -> Result<Self, InitError> {
        Ok(Self {
            fns: Fns::resolve(device.table())?,
            device: device.clone(),
        })
    }

    pub unsafe fn create_acceleration_structure(
        &self,
        info: &VkAccelerationStructureCreateInfoKHR,
    ) -> Result<AccelerationStructureHandle> {
        let mut raw = 0u64;
        check(unsafe {
            (self.fns.create)(self.device.handle().raw(), info, ptr::null(), &raw mut raw)
        })?;
        Ok(AccelerationStructureHandle::from_raw(raw))
    }

    pub unsafe fn destroy_acceleration_structure(&self, accel: AccelerationStructureHandle) {
        unsafe { (self.fns.destroy)(self.device.handle().raw(), accel.raw(), ptr::null()) };
    }

    /// Builds `min(infos.len(), ranges.len())` structures. Each range slice must hold
    /// `geometryCount` entries of its info, otherwise `INVALID_ARGUMENT`.
    pub unsafe fn cmd_build_acceleration_structures(
        &self,
        command_buffer: CommandBuffer,
        infos: &[VkAccelerationStructureBuildGeometryInfoKHR],
        ranges: &[&[VkAccelerationStructureBuildRangeInfoKHR]],
    ) -> Result<()> {
        let len = infos.len().min(ranges.len());
        let short = infos
            .iter()
            .zip(ranges)
            .any(|(info, range)| range.len() < info.geometryCount as usize);
        if short {
            return Err(Error::INVALID_ARGUMENT);
        }
        let pointers: Vec<*const VkAccelerationStructureBuildRangeInfoKHR> = ranges
            .iter()
            .take(len)
            .map(|range| range.as_ptr())
            .collect();
        unsafe {
            (self.fns.cmd_build)(
                command_buffer.raw(),
                count(len)?,
                infos.as_ptr(),
                pointers.as_ptr(),
            );
        };
        Ok(())
    }

    pub unsafe fn get_acceleration_structure_device_address(
        &self,
        info: &VkAccelerationStructureDeviceAddressInfoKHR,
    ) -> u64 {
        unsafe { (self.fns.get_address)(self.device.handle().raw(), info) }
    }

    /// `max_primitive_counts` must hold `build_info.geometryCount` entries, otherwise
    /// `INVALID_ARGUMENT`.
    pub unsafe fn get_acceleration_structure_build_sizes(
        &self,
        build_type: VkAccelerationStructureBuildTypeKHR,
        build_info: &VkAccelerationStructureBuildGeometryInfoKHR,
        max_primitive_counts: &[u32],
        size_info: &mut VkAccelerationStructureBuildSizesInfoKHR,
    ) -> Result<()> {
        if max_primitive_counts.len() < build_info.geometryCount as usize {
            return Err(Error::INVALID_ARGUMENT);
        }
        unsafe {
            (self.fns.get_build_sizes)(
                self.device.handle().raw(),
                build_type,
                build_info,
                max_primitive_counts.as_ptr(),
                size_info,
            );
        };
        Ok(())
    }
}
