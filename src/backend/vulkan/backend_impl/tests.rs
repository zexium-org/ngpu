#[cfg(test)]
mod validation_fatal_tests {
    use super::super::super::{device, sys};
    use super::super::instance::VulkanBackend;

    /// Non-Vulkan CI compiles the feature but must not spawn a Khronos subprocess.
    fn selected_backend_is_vulkan() -> bool {
        if let Ok(s) = std::env::var("NGPU_BACKEND") {
            return matches!(s.to_ascii_lowercase().as_str(), "vulkan" | "vk");
        }
        #[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
        {
            false
        }
        #[cfg(all(
            feature = "dx12",
            target_os = "windows",
            not(all(feature = "metal", any(target_os = "macos", target_os = "ios")))
        ))]
        {
            false
        }
        #[cfg(not(any(
            all(feature = "metal", any(target_os = "macos", target_os = "ios")),
            all(feature = "dx12", target_os = "windows")
        )))]
        {
            cfg!(feature = "vulkan")
        }
    }

    #[test]
    fn vk_validation_fatal_zero_size_buffer() {
        if std::env::var("NGPU_SUBPROC").is_err() {
            if !selected_backend_is_vulkan() {
                return;
            }
            let test_name = std::thread::current()
                .name()
                .expect("cargo test thread name")
                .to_string();
            let exe = std::env::current_exe().expect("current_exe");
            let output = std::process::Command::new(exe)
                .args([&test_name, "--exact", "--nocapture"])
                .env("NGPU_SUBPROC", "1")
                .env("NGPU_VALIDATION", "api")
                .env("NGPU_VALIDATION_FATAL", "1")
                .env("NGPU_BACKEND", "vk")
                .env_remove("VK_LAYER_PATH")
                .output()
                .expect("spawn validation-fatal subprocess");
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            let combined = format!("{stdout}\n{stderr}");
            if combined.contains("NGPU_SKIP_VK_VALIDATION_FATAL") {
                return;
            }
            assert!(
                output.status.success(),
                "subprocess failed (exit {:?})\nstdout:\n{stdout}\nstderr:\n{stderr}",
                output.status.code()
            );
            assert!(
                combined.contains("NGPU_VALIDATION_FATAL") || combined.contains("VUID"),
                "expected validation fatal / VUID text\nstdout:\n{stdout}\nstderr:\n{stderr}"
            );
            return;
        }

        let mut backend =
            match VulkanBackend::with_validation(crate::validation_env::Validation::from_env()) {
                Ok(backend) => backend,
                Err(e) => {
                    eprintln!("NGPU_SKIP_VK_VALIDATION_FATAL: {e:#}");
                    return;
                }
            };
        assert!(
            backend.state.enable_validation,
            "subprocess should have enabled the debug messenger"
        );
        let handle = device::create(
            &mut backend.state,
            0,
            crate::backend::DeviceCreateParams::default(),
        )
        .unwrap_or_else(|e| panic!("create logical device: {e:#}"));
        let sys_device = backend
            .state
            .devices
            .logical
            .get(&handle)
            .unwrap()
            .device
            .clone();
        let info = sys::vk_struct!(sys::VkBufferCreateInfo {
            size: 0,
            usage: sys::BufferUsage::STORAGE_BUFFER.bits(),
            sharingMode: sys::VkSharingMode::SHARING_MODE_EXCLUSIVE
        });
        let created = unsafe { sys_device.create_buffer(&info) };
        eprintln!("vkCreateBuffer(size=0) => {created:?}");
        if let Ok(buf) = created {
            unsafe {
                sys_device.destroy_buffer(buf);
            }
        }
        device::destroy(&mut backend.state, handle);
        let err = backend
            .with_validation_errors(Ok(()))
            .expect_err("zero-size VkBuffer should record a fatal validation ERROR");
        let msg = format!("{err:#}");
        println!("{msg}");
        assert!(
            msg.contains("NGPU_VALIDATION_FATAL") || msg.contains("VUID"),
            "{msg}"
        );
    }
}

#[cfg(test)]
mod surface_extension_tests {
    use super::super::instance::push_advertised_surface_extensions;
    use std::collections::HashSet;

    #[test]
    fn headless_loader_skips_surface_extensions() {
        let mut extensions = Vec::new();
        push_advertised_surface_extensions(&mut extensions, &HashSet::new());
        assert_eq!(extensions, [] as [*const i8; 0]);
    }

    #[cfg(any(target_os = "windows", target_os = "linux", target_os = "android"))]
    #[test]
    fn advertised_surface_pair_is_enabled() {
        #[cfg(target_os = "linux")]
        let platform = "VK_KHR_wayland_surface";
        #[cfg(target_os = "windows")]
        let platform = "VK_KHR_win32_surface";
        #[cfg(target_os = "android")]
        let platform = "VK_KHR_android_surface";
        let available = HashSet::from(["VK_KHR_surface".to_string(), platform.to_string()]);
        let mut extensions = Vec::new();
        push_advertised_surface_extensions(&mut extensions, &available);
        assert_eq!(extensions.len(), 2);

        let only_surface = HashSet::from(["VK_KHR_surface".to_string()]);
        let mut extensions = Vec::new();
        push_advertised_surface_extensions(&mut extensions, &only_surface);
        assert_eq!(extensions, [] as [*const i8; 0]);
    }
}
