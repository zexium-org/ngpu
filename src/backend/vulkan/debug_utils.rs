//! Khronos validation capture via `VK_EXT_debug_utils`. Messages are logged, not
//! fatal, unless `NGPU_VALIDATION_FATAL=1` (then later `Result` calls fail and drop panics).

use crate::backend::vulkan::sys;
use crate::sync::MutexExt;
use anyhow::Result;

use std::ffi::{CStr, c_void};
use std::sync::{Arc, Mutex};

const MAX_RECORDED_ERRORS: usize = 32;

pub(super) struct ValidationSink {
    errors: Mutex<Vec<String>>,
    fatal: bool,
}

impl ValidationSink {
    pub(super) const fn new(fatal: bool) -> Self {
        Self {
            errors: Mutex::new(Vec::new()),
            fatal,
        }
    }

    fn push_error(&self, message: String) {
        let mut errors = self.errors.lock_unpoisoned();
        if errors.len() >= MAX_RECORDED_ERRORS {
            return;
        }
        errors.push(message);
    }

    fn take_errors(&self) -> Vec<String> {
        std::mem::take(&mut *self.errors.lock_unpoisoned())
    }
}

pub(super) fn messenger_create_info(
    user_data: *mut c_void,
) -> sys::VkDebugUtilsMessengerCreateInfoEXT {
    sys::vk_struct!(sys::VkDebugUtilsMessengerCreateInfoEXT {
        messageSeverity: (sys::DebugUtilsMessageSeverity::ERROR
            | sys::DebugUtilsMessageSeverity::WARNING
            | sys::DebugUtilsMessageSeverity::INFO)
            .bits(),
        messageType: (sys::DebugUtilsMessageType::GENERAL
            | sys::DebugUtilsMessageType::VALIDATION
            | sys::DebugUtilsMessageType::PERFORMANCE)
            .bits(),
        pfnUserCallback: Some(unsafe {
            std::mem::transmute::<
                unsafe extern "system" fn(
                    sys::DebugUtilsMessageSeverity,
                    sys::DebugUtilsMessageType,
                    *const sys::VkDebugUtilsMessengerCallbackDataEXT,
                    *mut c_void,
                ) -> sys::VkBool32,
                unsafe extern "system" fn(),
            >(debug_callback)
        }),
        pUserData: user_data
    })
}

pub(super) fn sink_user_data(sink: &Arc<ValidationSink>) -> *mut c_void {
    Arc::as_ptr(sink) as *mut c_void
}

unsafe extern "system" fn debug_callback(
    severity: sys::DebugUtilsMessageSeverity,
    _types: sys::DebugUtilsMessageType,
    callback_data: *const sys::VkDebugUtilsMessengerCallbackDataEXT,
    user_data: *mut c_void,
) -> sys::VkBool32 {
    if callback_data.is_null() {
        return sys::VK_FALSE;
    }
    let data = unsafe { &*callback_data };
    let msg = if data.pMessage.is_null() {
        "<null message>".to_string()
    } else {
        unsafe { CStr::from_ptr(data.pMessage) }
            .to_string_lossy()
            .into_owned()
    };
    let name = if data.pMessageIdName.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(data.pMessageIdName) }
            .to_string_lossy()
            .into_owned()
    };
    let formatted = if name.is_empty() {
        format!("[{}] {msg}", data.messageIdNumber)
    } else {
        format!("[{}] {name}: {msg}", data.messageIdNumber)
    };

    if severity.contains(sys::DebugUtilsMessageSeverity::ERROR) {
        tracing::error!(target: "ngpu::validation", "{formatted}");
        if !user_data.is_null() {
            let sink = unsafe { &*(user_data as *const ValidationSink) };
            sink.push_error(formatted);
        }
    } else if severity.contains(sys::DebugUtilsMessageSeverity::WARNING) {
        tracing::warn!(target: "ngpu::validation", "{formatted}");
    } else {
        tracing::info!(target: "ngpu::validation", "{formatted}");
    }
    sys::VK_FALSE
}

fn fail_if_sink_fatal(sink: &ValidationSink) -> Result<()> {
    if !sink.fatal {
        return Ok(());
    }
    let errors = sink.take_errors();
    if errors.is_empty() {
        return Ok(());
    }
    anyhow::bail!(
        "GPU API validation error(s) (NGPU_VALIDATION_FATAL):\n{}",
        errors.join("\n---\n")
    )
}

pub(super) fn fail_if_validation_fatal(sink: Option<&Arc<ValidationSink>>) -> Result<()> {
    sink.map_or_else(|| Ok(()), |sink| fail_if_sink_fatal(sink))
}

pub(super) fn combine_validation<T>(
    sink: Option<&Arc<ValidationSink>>,
    result: Result<T>,
) -> Result<T> {
    match fail_if_validation_fatal(sink) {
        Ok(()) => result,
        Err(val_err) => match result {
            Ok(_) => Err(val_err),
            Err(e) => Err(anyhow::anyhow!("{e:#}\n{val_err:#}")),
        },
    }
}

/// Name one Vulkan object via `VK_EXT_debug_utils`. Caller guards
/// with validation being active (the extension is only enabled
/// then); failures are diagnostic-only and swallowed.
pub(super) fn set_object_name(
    instance: &sys::Instance,
    logical_device: &super::types::LogicalDevice,
    object_type: sys::VkObjectType,
    object_handle: u64,
    name: &str,
) {
    if object_handle == 0 {
        return;
    }
    let Ok(debug_utils) = sys::ext::DebugUtils::new(instance, Some(&logical_device.device)) else {
        return;
    };
    let Ok(name_cstr) = std::ffi::CString::new(name) else {
        return;
    };
    let name_info = sys::vk_struct!(sys::VkDebugUtilsObjectNameInfoEXT {
        objectType: object_type,
        objectHandle: object_handle,
        pObjectName: name_cstr.as_ptr()
    });
    unsafe {
        let _ = debug_utils.set_debug_utils_object_name(&name_info);
    }
}

pub(super) fn destroy_messenger(
    debug_utils: Option<&sys::ext::DebugUtils>,
    messenger: sys::DebugUtilsMessenger,
) {
    let Some(debug_utils) = debug_utils else {
        return;
    };
    if messenger == sys::DebugUtilsMessenger::NULL {
        return;
    }
    unsafe {
        debug_utils.destroy_debug_utils_messenger(messenger);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fatal_sink_fails_after_error() {
        let sink = ValidationSink::new(true);
        sink.push_error("VUID-test: synthetic".into());
        let err = fail_if_sink_fatal(&sink).expect_err("fatal should fail");
        let msg = format!("{err:#}");
        assert!(msg.contains("NGPU_VALIDATION_FATAL"), "{msg}");
        assert!(msg.contains("VUID-test"), "{msg}");
    }

    #[test]
    fn non_fatal_sink_ignores_recorded_errors() {
        let sink = ValidationSink::new(false);
        sink.push_error("VUID-test: synthetic".into());
        fail_if_sink_fatal(&sink).expect("non-fatal should not fail");
    }
}
