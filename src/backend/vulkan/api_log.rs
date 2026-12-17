//! Vulkan native-API call trace via `VK_LAYER_LUNARG_api_dump`.
//!
//! Enabled by setting `NGPU_API_LOG=<path.json>` (JSON output only for now).
//! The `LunarG` `api_dump` layer intercepts every Vulkan call and writes structured
//! JSON to the given path — no manual `vk*` hooks in Ngpu.
//!
//! Must be configured before `vkCreateInstance` (called from `VulkanBackend::with_validation`).

use crate::backend::vulkan::sys;
use std::ffi::CStr;
use std::ffi::c_char;

const API_DUMP_LAYER: &str = "VK_LAYER_LUNARG_api_dump";

/// If `NGPU_API_LOG` is set to a `.json` path and the `api_dump` layer is available,
/// configure layer env vars and return its name for `enabled_layer_names`.
pub(super) fn configure_and_layer(entry: &sys::Library) -> Option<*const c_char> {
    let path = std::env::var("NGPU_API_LOG")
        .ok()
        .filter(|s| !s.is_empty())?;

    if !std::path::Path::new(&path)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
    {
        tracing::warn!(
            "NGPU_API_LOG for Vulkan requires a `.json` path (got {path:?}); skipping api_dump"
        );
        return None;
    }

    if !api_dump_layer_available(entry) {
        tracing::warn!(
            "NGPU_API_LOG is set to {path:?}, but `{API_DUMP_LAYER}` is not available \
             (install Vulkan SDK validation layers or set VK_LAYER_PATH)"
        );
        return None;
    }

    unsafe {
        std::env::set_var("VK_LUNARG_API_DUMP_FILE", "true");
        std::env::set_var("VK_API_DUMP_FILE", "true");
        std::env::set_var("VK_LUNARG_API_DUMP_LOG_FILENAME", &path);
        std::env::set_var("VK_API_DUMP_LOG_FILENAME", &path);
        std::env::set_var("VK_LUNARG_API_DUMP_OUTPUT_FORMAT", "json");
        std::env::set_var("VK_API_DUMP_OUTPUT_FORMAT", "json");
        std::env::set_var("VK_LUNARG_API_DUMP_FLUSH", "true");
        std::env::set_var("VK_API_DUMP_FLUSH", "true");
    }

    tracing::info!("NGPU_API_LOG enabled (Vulkan api_dump JSON) → {path:?}");
    Some(c"VK_LAYER_LUNARG_api_dump".as_ptr())
}

fn api_dump_layer_available(entry: &sys::Library) -> bool {
    let layers = match unsafe { entry.enumerate_instance_layer_properties() } {
        Ok(layers) => layers,
        Err(e) => {
            tracing::warn!("NGPU_API_LOG: enumerate_instance_layer_properties failed: {e}");
            return false;
        }
    };

    layers.iter().any(|layer| {
        let name = unsafe { CStr::from_ptr(layer.layerName.as_ptr()) };
        name.to_bytes() == API_DUMP_LAYER.as_bytes()
    })
}
