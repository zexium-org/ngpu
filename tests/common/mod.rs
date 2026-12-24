//! Shared GPU test setup; tests skip when no adapter is available.

use ngpu::api::{Device, Queue};
use ngpu::api::{Instance, RequestAdapterOptions, RuntimeDescriptor};

/// Fields drop in declaration order: `Instance` last, never before the device.
pub struct Gpu {
    pub device: Device,
    pub queue: Queue,
    pub adapter_name: String,
    _instance: Instance,
}

impl Gpu {
    pub fn acquire() -> Option<Self> {
        let instance = Instance::new().ok()?;
        let adapter = instance
            .request_adapter(&RequestAdapterOptions::default())
            .ok()?;
        let adapter_name = adapter.get_info().name;
        let runtime = adapter
            .request_runtime(&RuntimeDescriptor::default())
            .ok()?;
        let (device, queue) = Device::new(runtime).ok()?;
        Some(Self {
            device,
            queue,
            adapter_name,
            _instance: instance,
        })
    }
}
