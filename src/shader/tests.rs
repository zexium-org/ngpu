use super::module::{ShaderModule, Unstaged};
use super::provenance::{PRECISE_MATH_DEFINE, SUBGROUP_WIDTH_DEFINE};
use crate::backend::mock::MockBackend;
use crate::compute::ComputePipeline;
use crate::runtime::Runtime;
use std::sync::Arc;

fn mock_runtime() -> Runtime {
    Runtime::from_backend(Box::new(MockBackend::new())).expect("mock device")
}

#[test]
fn entry_scalar_overflow_is_rejected_at_module_creation() {
    let device = mock_runtime();
    let source = "[ngpu_compute]\n[numthreads(1, 1, 1)]\n\
                  void cs_main(uint a, uint b, uint c, uint d, uint e, uint f, uint g, \
                  uint h, uint i) {}";
    let error = ShaderModule::from_slang(&device, source)
        .err()
        .expect("scalar overflow must be rejected before backend compile");
    assert!(
        matches!(&error, crate::error::NgpuError::Validation(message)
            if message.contains("entry point `cs_main` (Compute) uses 9 user words")),
        "unexpected error: {error}"
    );
}

#[test]
fn variant_merges_defines_and_keeps_original() {
    let device = mock_runtime();
    let base = ShaderModule::from_slang_with_paths_and_defines(
        &device,
        "void main() {}",
        &[],
        &[("A", "1"), ("B", "2")],
    )
    .expect("shader");
    let variant = base.variant(&[("B", "9"), ("C", "3")]).expect("variant");

    assert_ne!(base.handle(), variant.handle());
    assert_eq!(
        base.defines(),
        &[
            ("A".to_string(), "1".to_string()),
            ("B".to_string(), "2".to_string())
        ]
    );
    assert_eq!(
        variant.defines(),
        &[
            ("A".to_string(), "1".to_string()),
            ("B".to_string(), "9".to_string()),
            ("C".to_string(), "3".to_string()),
        ]
    );
    assert_eq!(variant.source(), base.source());
    assert_eq!(variant.search_paths(), base.search_paths());
}

#[test]
fn precise_arithmetic_marker_survives_variants() {
    let device = mock_runtime();
    let precise = ShaderModule::from_slang_with_arithmetic(&device, "void main() {}", true)
        .expect("precise shader");
    let relaxed = ShaderModule::from_slang_with_arithmetic(&device, "void main() {}", false)
        .expect("relaxed shader");
    let marked = |module: &ShaderModule<'_, Unstaged>| {
        module
            .defines()
            .iter()
            .any(|(name, _)| name == PRECISE_MATH_DEFINE)
    };
    assert!(marked(&precise));
    assert!(!marked(&relaxed));
    assert!(marked(
        &precise.variant(&[("SPECIALIZED", "1")]).expect("variant")
    ));
}

#[test]
fn modules_carry_the_device_subgroup_width() {
    let width = |defines: &[(String, String)]| {
        defines
            .iter()
            .filter(|(k, _)| k == SUBGROUP_WIDTH_DEFINE)
            .map(|(_, v)| v.clone())
            .collect::<Vec<_>>()
    };
    let base = ShaderModule::from_slang(&mock_runtime(), "void main() {}").expect("shader");
    assert_eq!(width(base.defines()), [] as [std::string::String; 0]);

    let mut backend = MockBackend::new();
    backend.subgroup_width = Some(crate::types::nonzero_u32::<32>());
    let device = Runtime::from_backend(Box::new(backend)).expect("mock device");
    let base = ShaderModule::from_slang(&device, "void main() {}").expect("shader");
    assert_eq!(width(base.defines()), ["32"]);
    let variant = base.variant(&[("A", "1")]).expect("variant");
    assert_eq!(width(variant.defines()), ["32"]);
    let pinned = ShaderModule::from_slang_with_paths_and_defines(
        &device,
        "void main() {}",
        &[],
        &[("NGPU_SUBGROUP_WIDTH", "16")],
    )
    .expect("shader");
    assert_eq!(width(pinned.defines()), ["16"]);
}

#[test]
fn effective_source_is_cached_per_module() {
    let device = mock_runtime();
    let shader = ShaderModule::from_slang(
        &device,
        r"
import ngpu_std;
[ngpu_compute]
[numthreads(1,1,1)]
void cs_main(Scattered<uint> buf, ThreadId id) { buf[0] = 1; }
",
    )
    .expect("shader");
    let first = shader.effective_source_arc();
    let second = shader.effective_source_arc();
    assert!(Arc::ptr_eq(&first, &second));
    assert_ne!(first.as_ref(), shader.source());
}

#[test]
fn compute_pipeline_new_on_mock_does_not_need_slang_target() {
    let device = mock_runtime();
    let shader = ShaderModule::from_slang(&device, "[ngpu_compute] void cs_main() {}")
        .expect("shader")
        .stage::<super::module::ComputeStage>()
        .expect("compute stage");
    assert!(device.inner.backend.compute_shader_target().is_none());
    ComputePipeline::new_with_label(&device, &shader, None).expect("mock compute pipeline");
}
