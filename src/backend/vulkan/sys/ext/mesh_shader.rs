use core::ffi::c_void;

use vulkane::raw::bindings::VkDeviceDispatchTable;

use crate::backend::vulkan::sys::command::required;
use crate::backend::vulkan::sys::device::Device;
use crate::backend::vulkan::sys::error::{InitError, Result};
use crate::backend::vulkan::sys::handle::CommandBuffer;

#[derive(Clone, Copy)]
struct Fns {
    cmd_draw_mesh_tasks: unsafe extern "system" fn(*mut c_void, u32, u32, u32),
}

impl Fns {
    fn resolve(table: &VkDeviceDispatchTable) -> Result<Self, InitError> {
        Ok(Self {
            cmd_draw_mesh_tasks: required(table.vkCmdDrawMeshTasksEXT, "vkCmdDrawMeshTasksEXT")?,
        })
    }
}

pub struct MeshShader {
    /// Keeps the library alive for the resolved pointers.
    _device: Device,
    fns: Fns,
}

impl MeshShader {
    pub fn new(device: &Device) -> Result<Self, InitError> {
        Ok(Self {
            fns: Fns::resolve(device.table())?,
            _device: device.clone(),
        })
    }

    pub unsafe fn cmd_draw_mesh_tasks(
        &self,
        command_buffer: CommandBuffer,
        x: u32,
        y: u32,
        z: u32,
    ) {
        unsafe { (self.fns.cmd_draw_mesh_tasks)(command_buffer.raw(), x, y, z) };
    }
}
