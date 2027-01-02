//! Shared GPU test setup; tests skip when no adapter is available.

use ngpu::api::{Device, Queue};
use ngpu::api::{Instance, RequestAdapterOptions, RuntimeDescriptor};

/// Fields drop in declaration order: `Instance` last, never before the device.
pub struct Gpu {
    /// For tests that skip on specific devices (e.g. mipmap on the
    /// Apple Paravirtual device).
    pub adapter_name: String,
    pub device: Device<'static>,
    pub queue: Queue<'static>,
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
        let gpu = Self {
            adapter_name,
            device,
            queue,
            _instance: instance,
        };
        eprintln!("adapter: {}", gpu.adapter_name);
        Some(gpu)
    }
}
