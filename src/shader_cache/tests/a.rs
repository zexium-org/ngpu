use super::super::*;
use crate::slang::{
    CompiledShader, CompiledShaderWithReflection, OwnedLayoutCheck, ShaderReflection, ShaderTarget,
    ffi::SlangStage,
    virtual_main::{effective_slang_source_for_compile, transform_virtual_main},
};
use crate::types::OptimizationLevel;

pub(super) type BaseCompileArgs = (
    &'static str,
    ShaderTarget,
    Vec<(&'static str, SlangStage)>,
    Vec<(&'static str, &'static str)>,
    Vec<OwnedLayoutCheck>,
    OptimizationLevel,
);

pub(super) fn dummy_compiled() -> CompiledShaderWithReflection {
    CompiledShaderWithReflection {
        shader: CompiledShader {
            data: vec![0xDE, 0xAD, 0xBE, 0xEF],
            target: ShaderTarget::Spirv,
        },
        reflection: ShaderReflection::default(),
        extra_entry_points: Vec::new(),
    }
}

pub(super) fn base_compile_args() -> BaseCompileArgs {
    (
        "float4 main() : SV_Target0 { return 0; }",
        ShaderTarget::Spirv,
        vec![("main", SlangStage::Fragment)],
        vec![("A", "1"), ("B", "2")],
        vec![OwnedLayoutCheck {
            type_name: "Foo".to_string(),
            rust_size: 16,
            rust_fields: vec![("x".to_string(), 0, 4)],
        }],
        OptimizationLevel::default(),
    )
}

#[test]
fn compile_cache_key_deterministic() {
    let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
    let k1 = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
    let k2 = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
    assert_eq!(k1, k2);
}

#[test]
fn compile_cache_key_define_order_independent() {
    let (src, tgt, eps, _defs, layouts, opt) = base_compile_args();
    let d1 = vec![("a", "x"), ("b", "y")];
    let d2 = vec![("b", "y"), ("a", "x")];
    assert_eq!(
        compile_cache_key(src, tgt, &eps, &[], &d1, &layouts, opt),
        compile_cache_key(src, tgt, &eps, &[], &d2, &layouts, opt),
    );
}

#[test]
fn compile_cache_key_sensitive_to_source() {
    let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
    let base_key = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
    let alt = "float4 main() : SV_Target0 { return 1; }";
    assert_ne!(
        base_key,
        compile_cache_key(alt, tgt, &eps, &[], &defs, &layouts, opt)
    );
}

#[test]
fn compile_cache_key_sensitive_to_target() {
    let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
    let base_key = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
    assert_ne!(
        base_key,
        compile_cache_key(src, ShaderTarget::Dxil, &eps, &[], &defs, &layouts, opt),
    );
}

#[test]
fn compile_cache_key_sensitive_to_entry_point() {
    let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
    let base_key = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
    let eps2 = vec![("other", SlangStage::Fragment)];
    assert_ne!(
        base_key,
        compile_cache_key(src, tgt, &eps2, &[], &defs, &layouts, opt)
    );
}

#[test]
fn compile_cache_key_sensitive_to_defines() {
    let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
    let base_key = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
    let defs2 = vec![("A", "2"), ("B", "2")];
    assert_ne!(
        base_key,
        compile_cache_key(src, tgt, &eps, &[], &defs2, &layouts, opt)
    );
}

#[test]
fn compile_cache_key_sensitive_to_optimization_level() {
    let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
    let base_key = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
    assert_ne!(
        base_key,
        compile_cache_key(
            src,
            tgt,
            &eps,
            &[],
            &defs,
            &layouts,
            OptimizationLevel::Maximal,
        ),
    );
}

#[test]
fn compile_cache_key_sensitive_to_layout_checks() {
    let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
    let base_key = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
    let mut layouts2 = layouts;
    layouts2[0].rust_size = 32;
    assert_ne!(
        base_key,
        compile_cache_key(src, tgt, &eps, &[], &defs, &layouts2, opt)
    );
}

/// Disk cache keys must follow the same effective source as Slang (`compile_with_reflection`).
#[test]
fn compile_cache_key_stable_for_effective_ngpu_source() {
    let ngpu_src = r"import ngpu_std;

[ngpu_compute]
[numthreads(64, 1, 1)]
void cs_main(Scattered<uint> data, ThreadId id) {
data[id.x] = data[id.x] * 2;
}
";
    let (tgt, eps, defs, layouts, opt) = (
        ShaderTarget::Spirv,
        vec![("cs_main", SlangStage::Compute)],
        vec![("X", "1")],
        Vec::<OwnedLayoutCheck>::new(),
        OptimizationLevel::None,
    );
    let transformed = transform_virtual_main(ngpu_src);
    let k_effective = compile_cache_key(
        effective_slang_source_for_compile(ngpu_src).as_ref(),
        tgt,
        &eps,
        &[],
        &defs,
        &layouts,
        opt,
    );
    let k_transformed_only =
        compile_cache_key(transformed.as_str(), tgt, &eps, &[], &defs, &layouts, opt);
    assert_eq!(
        k_effective, k_transformed_only,
        "cache key must hash post-transform source, matching transform_virtual_main output"
    );
}

/// Raw `[ngpu_*]` source differs from what Slang compiles; keys must not use raw alone.
#[test]
fn compile_cache_key_ngpu_raw_differs_from_effective() {
    let ngpu_src = r"[ngpu_compute]
[numthreads(8, 8, 1)]
void cs_main(Scattered<uint> buf, ThreadId id) { buf[id.x] = 0; }
";
    let (tgt, eps, defs, layouts, opt) = (
        ShaderTarget::Spirv,
        vec![("cs_main", SlangStage::Compute)],
        vec![] as Vec<(&str, &str)>,
        Vec::<OwnedLayoutCheck>::new(),
        OptimizationLevel::Default,
    );
    assert_ne!(
        compile_cache_key(ngpu_src, tgt, &eps, &[], &defs, &layouts, opt),
        compile_cache_key(
            effective_slang_source_for_compile(ngpu_src).as_ref(),
            tgt,
            &eps,
            &[],
            &defs,
            &layouts,
            opt,
        ),
        "pre-transform and effective sources must not collide in the cache key"
    );
}

#[test]
fn compile_cache_key_plain_source_matches_effective_helper() {
    let src = "float4 main() : SV_Target0 { return 0; }";
    let (tgt, eps, defs, layouts, opt) = (
        ShaderTarget::Spirv,
        vec![("main", SlangStage::Fragment)],
        vec![] as Vec<(&str, &str)>,
        Vec::<OwnedLayoutCheck>::new(),
        OptimizationLevel::Default,
    );
    assert_eq!(
        compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt),
        compile_cache_key(
            effective_slang_source_for_compile(src).as_ref(),
            tgt,
            &eps,
            &[],
            &defs,
            &layouts,
            opt,
        )
    );
}
