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
        Some(S::EncodeOverlap { head: 4, growth: 3 })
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
        S::EncodeOverlap { head: 4, growth: 3 }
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
