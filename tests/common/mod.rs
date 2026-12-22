//! Shared GPU test setup; tests skip when no adapter is available.

use ngpu::api::{Device, Queue};
use ngpu::api::{Instance, RequestAdapterOptions, RuntimeDescriptor};

/// Fields drop in declaration order: `Instance` last, never before the device.
pub struct Gpu {
    pub device: Device,
    pub queue: Queue,
    _instance: Instance,
}

impl Gpu {
    pub fn acquire() -> Option<Self> {
        let instance = Instance::new().ok()?;
        let runtime = instance
            .request_adapter(&RequestAdapterOptions::default())
            .ok()?
            .request_runtime(&RuntimeDescriptor::default())
            .ok()?;
        let (device, queue) = Device::new(runtime).ok()?;
        Some(Self {
            device,
            queue,
            _instance: instance,
        })
    }
}
