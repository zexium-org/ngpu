//! `MetalBackend` construction and shutdown.

use super::super::{
    Context, METAL_VALIDATION_INIT, MetalBackend, MetalState, Result, all_devices, api_log, device,
    metal_capture, ngpu_event, ngpu_span, types,
};

impl MetalBackend {
    #[cfg(test)]
    pub fn new() -> Result<Self> {
        Self::with_validation(crate::validation_env::Validation::from_env())
    }

    /// `MTL_SHADER_VALIDATION` is process-wide; only the first backend's choice applies.
    pub fn with_validation(validation: crate::validation_env::Validation) -> Result<Self> {
        let _span = ngpu_span!("backend.metal.init").entered();
        tracing::info!("Initializing Metal backend");

        api_log::init();

        METAL_VALIDATION_INIT.call_once(|| {
            if validation.contains(crate::validation_env::Validation::GPU_API)
                && std::env::var_os("MTL_SHADER_VALIDATION").is_none()
            {
                unsafe { std::env::set_var("MTL_SHADER_VALIDATION", "1") };
                tracing::info!("Set MTL_SHADER_VALIDATION=1 (NGPU_VALIDATION api)");
            }
            if metal_capture::enabled() && std::env::var_os("METAL_CAPTURE_ENABLED").is_none() {
                unsafe { std::env::set_var("METAL_CAPTURE_ENABLED", "1") };
                tracing::info!("Set METAL_CAPTURE_ENABLED=1 (NGPU_METAL_CAPTURE)");
            }
        });
        let shader_validation = std::env::var_os("MTL_SHADER_VALIDATION").is_some_and(|v| v != "0");
        if shader_validation != validation.contains(crate::validation_env::Validation::GPU_API) {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    target: "ngpu::validation",
                    "Metal shader validation is {} for the whole process (MTL_SHADER_VALIDATION), \
                     but this backend requested GPU API validation {}",
                    if shader_validation { "on" } else { "off" },
                    if validation.contains(crate::validation_env::Validation::GPU_API) { "on" } else { "off" },
                );
            });
        }

        let slang_compiler =
            crate::slang::SlangCompiler::new().context("Failed to create Slang compiler")?;

        let adapters: Vec<types::MetalAdapterInfo> = all_devices()
            .into_iter()
            .enumerate()
            .map(|(idx, device)| {
                Ok(types::MetalAdapterInfo {
                    device,
                    adapter_id: u32::try_from(idx)?,
                })
            })
            .collect::<Result<_>>()?;

        ngpu_event!("backend.metal.init", success = true);

        Ok(Self {
            shared: types::MetalShared::new(MetalState {
                adapters,
                device_lost: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                devices: types::DeviceState::new(),
                contexts: types::ContextState::new(),
                resources: types::ResourceTables::new(),
                slang_compiler: Some(slang_compiler),
                validation,
            }),
        })
    }
}

impl Drop for MetalBackend {
    fn drop(&mut self) {
        tracing::info!("Shutting down Metal backend");
        // Write guard waits for in-flight recording; earlier sessions then fail invalid.
        let mut state = self.shared.write();
        let device_handles: Vec<_> = state.devices.logical.keys().copied().collect();
        for handle in device_handles {
            device::destroy(&mut state, handle);
        }
        drop(state);
    }
}
