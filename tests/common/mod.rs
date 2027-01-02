//! Shared GPU test setup; tests skip when no adapter is available.

use ngpu::api::{Device, Queue};
use ngpu::api::{Instance, RequestAdapterOptions, RuntimeDescriptor};

/// Fields drop in declaration order: `Instance` last, never before the device.
pub struct Gpu<'d> {
    pub device: Device<'d>,
    pub queue: Queue<'d>,
    _instance: Instance,
}

/// Run `f` with a branded device/queue pair; `None` (test skips)
/// when no adapter/runtime/device is available. Branded values
/// cannot escape `f`, so the whole test body lives in the closure.
pub fn with_gpu<R>(f: impl for<'d> FnOnce(Gpu<'d>, &str) -> R) -> Option<R> {
    let instance = Instance::new().ok()?;
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .ok()?;
    let adapter_name = adapter.get_info().name;
    let runtime = adapter
        .request_runtime(&RuntimeDescriptor::default())
        .ok()?;
    eprintln!("adapter: {adapter_name}");
    Device::with(runtime, |device, queue| {
        f(
            Gpu {
                device,
                queue,
                _instance: instance,
            },
            &adapter_name,
        )
    })
    .ok()
}
