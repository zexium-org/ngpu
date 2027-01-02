use super::partition::select_compute_partition_split;
use super::*;
use crate::backend::mock::MockBackend;
use crate::shader_library::ShaderLibrary;

fn test_device() -> Runtime {
    Runtime::from_backend(Box::new(MockBackend::new())).unwrap()
}

#[test]
fn partition_split_override_parses() {
    use ComputePartitionSplit as S;
    assert_eq!(S::parse("none"), Some(S::None));
    assert_eq!(S::parse("barrier"), Some(S::BarrierCost));
    assert_eq!(S::parse("overlap"), Some(S::ENCODE_OVERLAP_DEFAULT));
    assert_eq!(
        S::parse("overlap:4, 3"),
        Some(S::EncodeOverlap {
            head: crate::types::nonzero_u32::<4>(),
            growth: crate::types::nonzero_u32::<3>(),
        })
    );
    assert_eq!(S::parse("overlap:0,2"), None);
    assert_eq!(S::parse("overlap:4"), None);
    assert_eq!(S::parse("fast"), None);
}

#[test]
fn partition_split_selection_prefers_env_then_descriptor_then_backend() {
    use ComputePartitionSplit as S;
    let backend = S::BarrierCost;
    let requested = Some(S::None);
    assert_eq!(
        select_compute_partition_split(backend, requested, None),
        S::None
    );
    assert_eq!(select_compute_partition_split(backend, None, None), backend);
    assert_eq!(
        select_compute_partition_split(backend, requested, Some("overlap")),
        S::ENCODE_OVERLAP_DEFAULT
    );
    assert_eq!(
        select_compute_partition_split(backend, requested, Some("overlap:4,3")),
        S::EncodeOverlap {
            head: crate::types::nonzero_u32::<4>(),
            growth: crate::types::nonzero_u32::<3>(),
        }
    );
    assert_eq!(
        select_compute_partition_split(backend, requested, Some("fast")),
        S::None
    );
}

/// Panic under the backend lock must not cause a second teardown panic.
#[test]
fn test_ngpu_library_registered_by_default() {
    let device = test_device();
    assert!(device.has_library("ngpu_std"));
}

#[test]
fn test_register_custom_library() {
    let device = test_device();

    let lib = ShaderLibrary::from_source("custom", "module custom;");
    device.register_library(lib).unwrap();

    assert!(device.has_library("custom"));
}

#[test]
fn test_register_duplicate_fails() {
    let device = test_device();

    let lib1 = ShaderLibrary::from_source("mylib", "module mylib;");
    let lib2 = ShaderLibrary::from_source("mylib", "module mylib;");

    device.register_library(lib1).unwrap();
    let result = device.register_library(lib2);

    assert!(result.is_err());
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("already registered")
    );
}

#[test]
fn test_unregister_library() {
    let device = test_device();

    let lib = ShaderLibrary::from_source("temp", "module temp;");
    device.register_library(lib).unwrap();
    assert!(device.has_library("temp"));

    assert!(device.unregister_library("temp"));
    assert!(!device.has_library("temp"));
}

#[test]
fn test_unregister_nonexistent_returns_false() {
    let device = test_device();
    assert!(!device.unregister_library("nonexistent"));
}

#[test]
fn test_list_libraries() {
    let device = test_device();

    let libs = device.list_libraries();
    assert!(libs.contains(&"ngpu_std".to_string()));

    device
        .register_library(ShaderLibrary::from_source("extra", "module extra;"))
        .unwrap();
    let libs = device.list_libraries();
    assert!(libs.contains(&"ngpu_std".to_string()));
    assert!(libs.contains(&"extra".to_string()));
}

#[test]
fn test_search_paths_writes_files() {
    let device = test_device();

    let paths = device.get_shader_search_paths().unwrap();
    assert_eq!(paths.len(), 1);

    let ngpu_file = paths[0].join("ngpu_std.slang");
    assert!(
        ngpu_file.exists(),
        "ngpu_std.slang should exist at {ngpu_file:?}"
    );

    let math_file = paths[0].join("ngpu_std/math.slang");
    assert!(
        math_file.exists(),
        "ngpu_std/math.slang should exist at {math_file:?}"
    );
}

#[test]
fn slot_policy_wait_retries_after_blockers_retire() {
    use crate::error::{SlotCategory, SlotExhaustion};
    use std::cell::Cell;
    let attempts = Cell::new(0);
    let waits = Cell::new(0);
    let value = super::methods::run_with_slot_policy(
        SlotPolicy::Wait,
        |_| 4,
        || {
            attempts.set(attempts.get() + 1);
            if attempts.get() == 1 {
                Err(anyhow::Error::new(SlotExhaustion::new(
                    SlotCategory::StorageImage,
                )))
            } else {
                Ok(7)
            }
        },
        || vec![(crate::handles::ContextHandle::from_raw(3), 9)],
        |blockers| {
            assert_eq!(blockers, [(crate::handles::ContextHandle::from_raw(3), 9)]);
            waits.set(waits.get() + 1);
            Ok(())
        },
        |_| Vec::new(),
    )
    .expect("second attempt succeeds");
    assert_eq!(value, 7);
    assert_eq!(attempts.get(), 2);
    assert_eq!(waits.get(), 1);
}

#[test]
fn slot_policy_wait_without_blockers_is_final() {
    use crate::error::{NgpuError, SlotCategory, SlotExhausted, SlotExhaustion};
    let error = super::methods::run_with_slot_policy::<()>(
        SlotPolicy::Wait,
        |_| 4,
        || {
            Err(anyhow::Error::new(SlotExhaustion::new(
                SlotCategory::StorageImage,
            )))
        },
        Vec::new,
        |_| panic!("no blockers, no wait"),
        |_| panic!("wait form reports no retry hints"),
    )
    .expect_err("permanent exhaustion");
    assert!(
        matches!(
            error,
            NgpuError::SlotExhausted(SlotExhausted {
                category: SlotCategory::StorageImage,
                needed: 4,
                ref retry_after,
            }) if retry_after.is_empty()
        ),
        "{error:?}"
    );
}

#[test]
fn slot_policy_try_reports_retry_after_without_waiting() {
    use crate::error::{NgpuError, SlotCategory, SlotExhausted, SlotExhaustion};
    use crate::timeline::SubmissionIndex;
    let error = super::methods::run_with_slot_policy::<()>(
        SlotPolicy::Try,
        |_| 2,
        || {
            Err(anyhow::Error::new(SlotExhaustion {
                category: SlotCategory::CbvSrvUav,
                needed: 1,
                blockers: vec![(crate::handles::ContextHandle::from_raw(3), 9)],
            })
            .context("creating buffer"))
        },
        || panic!("marker blockers win over the scan"),
        |_| panic!("try form never waits"),
        |blockers| {
            assert_eq!(blockers, [(crate::handles::ContextHandle::from_raw(3), 9)]);
            vec![SubmissionIndex::new(5, 9)]
        },
    )
    .expect_err("try exhaustion");
    assert!(
        matches!(
            error,
            NgpuError::SlotExhausted(SlotExhausted {
                category: SlotCategory::CbvSrvUav,
                needed: 2,
                ref retry_after,
            }) if retry_after.len() == 1
        ),
        "{error:?}"
    );
}

#[test]
fn storage_binding_range_validation() {
    use super::adapter::validate_storage_binding_range;
    // Zero is rejected; there is no other minimum, so one aligned
    // step (2 * alignment) is accepted however small.
    assert!(validate_storage_binding_range(0, 1 << 20, 256).is_err());
    assert_eq!(
        validate_storage_binding_range(512, 1 << 20, 256).unwrap(),
        512
    );
    assert_eq!(validate_storage_binding_range(2, 1 << 20, 1).unwrap(), 2);
    // Not a multiple of 2 * alignment: half-range window steps would
    // land off the offset alignment.
    assert!(validate_storage_binding_range(256, 1 << 20, 256).is_err());
    assert!(validate_storage_binding_range(768, 1 << 20, 256).is_err());
    assert!(validate_storage_binding_range(3, 1 << 20, 1).is_err());
    // Above the cap: rounded down to the aligned step, not rejected
    // and never above the cap.
    assert_eq!(
        validate_storage_binding_range(1 << 21, 1_000_000, 256).unwrap(),
        999_936
    );
    assert_eq!(
        validate_storage_binding_range(1 << 21, 1 << 20, 256).unwrap(),
        1 << 20
    );
    // A cap below one aligned step cannot serve any range.
    assert!(validate_storage_binding_range(512, 511, 256).is_err());
    assert!(validate_storage_binding_range(512, 1 << 20, 0).is_err());
}
