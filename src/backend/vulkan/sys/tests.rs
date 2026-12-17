//! Facade tests. Driver-dependent tests return early when no Vulkan loader or device
//! with the required API version exists.

use core::ffi::c_void;

use super::*;

#[test]
fn flags_combine_and_query() {
    let usage = BufferUsage::STORAGE_BUFFER | BufferUsage::TRANSFER_DST;
    assert!(usage.contains(BufferUsage::STORAGE_BUFFER));
    assert!(!usage.contains(BufferUsage::UNIFORM_BUFFER));
    assert_eq!(usage.bits(), (1 << 5) | (1 << 1));
    assert!(ImageUsage::empty().is_empty());
}

#[test]
fn error_reports_known_and_unknown_codes() {
    assert_eq!(Error::ERROR_OUT_OF_DATE_KHR.raw(), -1_000_001_004);
    assert_eq!(
        Error::from_raw(i32::MAX).to_string(),
        format!("VkResult({})", i32::MAX)
    );
}

#[test]
fn handles_are_distinct_and_null_by_default() {
    assert!(Buffer::default().is_null());
    assert!(Queue::default().is_null());
    assert_eq!(Image::from_raw(7).raw(), 7);
}

#[test]
fn unknown_enumerant_is_kept_as_integer() {
    assert_eq!(
        Reported::<VkFormat>::from_raw(i32::MAX),
        Reported::Unknown(i32::MAX)
    );
}

#[test]
fn chain_links_structures_in_order() {
    let mut f12 = vk_struct!(VkPhysicalDeviceVulkan12Features {});
    let mut f13 = vk_struct!(VkPhysicalDeviceVulkan13Features {});
    let p12 = (&raw mut f12).cast::<c_void>();
    let p13 = (&raw mut f13).cast::<c_void>();
    let chained = chain!(vk_struct!(VkPhysicalDeviceFeatures2 {}); &mut f12, &mut f13);
    assert_eq!(chained.pNext, p12);
    assert_eq!(f12.pNext, p13);
}

/// Acceptance: `Library` -> `Instance` -> `Device` -> destroy, through `sys` only.
#[test]
fn device_info_roundtrip() {
    let Ok(library) = Library::load() else {
        return;
    };
    let app = vk_struct!(VkApplicationInfo {
        apiVersion: (1 << 22) | (3 << 12),
    });
    let info = vk_struct!(VkInstanceCreateInfo {
        pApplicationInfo: &raw const app,
    });
    let Ok(instance) = (unsafe { library.create_instance(&info) }) else {
        return;
    };
    let run = || -> Result<(), InitError> {
        unsafe {
            let devices = instance.enumerate_physical_devices()?;
            let Some(&physical) = devices.first() else {
                return Ok(());
            };
            let priority = 1.0f32;
            let queue = vk_struct!(VkDeviceQueueCreateInfo {
                queueFamilyIndex: 0,
                queueCount: 1,
                pQueuePriorities: &raw const priority,
            });
            let create = vk_struct!(VkDeviceCreateInfo {
                queueCreateInfoCount: 1,
                pQueueCreateInfos: &raw const queue,
            });
            match instance.create_device(physical, &create) {
                Ok(device) => device.destroy_device(),
                Err(InitError::MissingCommand(_)) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    };
    let outcome = run();
    unsafe { instance.destroy_instance() };
    outcome.expect("device_info roundtrip");
}
