//! GPU 統合テスト共通部。アダプターが無い環境ではテストを素通りさせる。

use ngpu::api::{Device, Queue};
use ngpu::types::BackendType;
use ngpu::{Instance, RequestAdapterOptions, RuntimeDescriptor};

/// 既定アダプター上の [`Device`] と [`Queue`]。
///
/// フィールドは宣言順に破棄される。`Instance` を最後に置き、デバイスより先に落とさない。
pub struct Gpu {
    pub device: Device,
    pub queue: Queue,
    pub backend: BackendType,
    _instance: Instance,
}

impl Gpu {
    /// 既定アダプターを開く。使用不能なら `None`。
    pub fn acquire() -> Option<Self> {
        let instance = Instance::new().ok()?;
        let runtime = instance
            .request_adapter(&RequestAdapterOptions::default())
            .ok()?
            .request_runtime(&RuntimeDescriptor::default())
            .ok()?;
        let backend = runtime.backend_type();
        let (device, queue) = Device::new(runtime).ok()?;
        Some(Self {
            device,
            queue,
            backend,
            _instance: instance,
        })
    }
}
