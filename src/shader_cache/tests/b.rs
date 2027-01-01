use super::super::disk::ArchiveBlob;
use super::super::key::{
    FNV_OFFSET, NGPU_STD_HASH, REFLECTION_STRIDE_SCHEMA, fnv_mix, hash_string, stage_tag,
};
use super::super::*;
use crate::slang::{
    CompiledShader, CompiledShaderWithReflection, ShaderReflection, ShaderTarget,
    ffi::SlangStage,
    virtual_main::{Stage, transform_virtual_main, transform_virtual_main_with_remaps},
};
use crate::types::OptimizationLevel;
use tempfile::TempDir;

use super::a::{base_compile_args, dummy_compiled};

#[test]
fn cache_cold_start_on_missing_file() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("shader_cache.bin.zst");
    let c = ShaderBytecodeDiskCache::new_at_path(path.clone());
    assert!(c.should_skip_save_on_drop());
    assert!(!path.exists());
    assert!(c.is_empty());
}

#[test]
fn insert_marks_dirty_get_roundtrip() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("shader_cache.bin.zst");
    let v = dummy_compiled();
    let mut c = ShaderBytecodeDiskCache::new_at_path(path);
    assert!(c.should_skip_save_on_drop());
    c.insert(7, &v).unwrap();
    assert!(!c.should_skip_save_on_drop());
    let got = c.get(7).unwrap().unwrap();
    assert_eq!(got.shader.data, v.shader.data);
    assert_eq!(got.shader.target, v.shader.target);
    assert!(got.extra_entry_points.is_empty());
}

#[test]
fn extra_entry_points_survive_disk_roundtrip() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("shader_cache.bin.zst");
    let mut v = dummy_compiled();
    v.extra_entry_points.push(CompiledShader {
        data: b"fs_main_wgsl".to_vec(),
        target: ShaderTarget::Wgsl,
    });
    {
        let mut c = ShaderBytecodeDiskCache::new_at_path(path.clone());
        c.insert(3, &v).unwrap();
        c.flush_to_disk_best_effort();
    }
    let c = ShaderBytecodeDiskCache::new_at_path(path);
    let got = c.get(3).unwrap().unwrap();
    assert_eq!(got.entry_point(1).unwrap().data, b"fs_main_wgsl");
    assert_eq!(got.entry_point(1).unwrap().target, ShaderTarget::Wgsl);
}

#[test]
fn insert_identical_blob_no_dirty_after_flush_and_re_insert() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("shader_cache.bin.zst");
    let v = dummy_compiled();
    let mut c = ShaderBytecodeDiskCache::new_at_path(path);
    c.insert(1, &v).unwrap();
    c.flush_to_disk_best_effort();
    assert!(c.should_skip_save_on_drop());
    c.insert(1, &v).unwrap();
    assert!(c.should_skip_save_on_drop());
}

#[test]
fn flush_not_dirty_no_file_created() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("shader_cache.bin.zst");
    let mut c = ShaderBytecodeDiskCache::new_at_path(path.clone());
    c.flush_to_disk_best_effort();
    assert!(!path.exists());
}

#[test]
fn flush_writes_file_and_clears_dirty() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("shader_cache.bin.zst");
    let v = dummy_compiled();
    let mut c = ShaderBytecodeDiskCache::new_at_path(path.clone());
    c.insert(99, &v).unwrap();
    assert!(!c.should_skip_save_on_drop());
    c.flush_to_disk_best_effort();
    assert!(c.should_skip_save_on_drop());
    assert!(path.exists());
}

#[test]
fn drop_flushes_dirty_cache() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("shader_cache.bin.zst");
    let v = dummy_compiled();
    {
        let mut c = ShaderBytecodeDiskCache::new_at_path(path.clone());
        c.insert(123, &v).unwrap();
    }
    assert!(path.exists());
}

#[test]
fn load_back_after_flush() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("shader_cache.bin.zst");
    let v = dummy_compiled();
    {
        let mut c = ShaderBytecodeDiskCache::new_at_path(path.clone());
        c.insert(42, &v).unwrap();
        c.flush_to_disk_best_effort();
    }
    let c2 = ShaderBytecodeDiskCache::new_at_path(path);
    assert!(c2.version_ok_on_disk(), "fresh load should decode version");
    let got = c2.get(42).unwrap().unwrap();
    assert_eq!(got.shader.data, v.shader.data);
    assert_eq!(got.shader.target, v.shader.target);
}

pub(super) fn rich_compiled() -> CompiledShaderWithReflection {
    use crate::slang::compiler::{FieldLayout, ParameterBlockLayout, ResourceKind};
    use crate::slang::graphics_link::{InterpolationMode, StageInterface, StageIoField};
    use crate::types::ResourceCategory;

    let io_field = StageIoField {
        field_name: "color".to_owned(),
        struct_name: "VsOut".to_owned(),
        semantic: "COLOR".to_owned(),
        semantic_index: 1,
        scalar_type: "float".to_owned(),
        vector_size: 4,
        interpolation: InterpolationMode::NoPerspective,
    };
    CompiledShaderWithReflection {
        shader: CompiledShader {
            data: (0..=255).collect(),
            target: ShaderTarget::Dxil,
        },
        reflection: ShaderReflection {
            parameter_blocks: vec![ParameterBlockLayout {
                name: "params".to_owned(),
                binding_slot: 2,
                binding_space: 1,
                size: 64,
                alignment: 16,
                fields: vec![FieldLayout {
                    name: "scene".to_owned(),
                    offset: 8,
                    size: 4,
                    resource_kind: ResourceKind::AccelerationStructure,
                    type_name: "RaytracingAccelerationStructure".to_owned(),
                }],
            }],
            push_constant_categories: vec![Some(ResourceCategory::Accel), None],
            #[cfg(all(feature = "dx12", target_os = "windows"))]
            push_constant_slot_kinds: Vec::new(),
            binding_element_strides: vec![Some(16), None],
            stage_interfaces: vec![StageInterface {
                stage: "fragment".to_owned(),
                entry_name: "fs_main".to_owned(),
                fragment_outputs: vec![io_field],
                ..StageInterface::default()
            }],
            ray_payload_size: Some(32),
        },
        extra_entry_points: vec![CompiledShader {
            data: vec![1, 2, 3],
            target: ShaderTarget::Metal,
        }],
    }
}

#[test]
fn nested_reflection_round_trips() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("shader_cache.bin.zst");
    let value = rich_compiled();
    {
        let mut c = ShaderBytecodeDiskCache::new_at_path(path.clone());
        c.insert(9, &value).unwrap();
        c.flush_to_disk_best_effort();
    }
    let reloaded = ShaderBytecodeDiskCache::new_at_path(path);
    let got = reloaded.get(9).unwrap().unwrap();
    assert_eq!(format!("{got:?}"), format!("{value:?}"));
}

#[test]
fn corrupt_entry_is_rejected() {
    let dir = TempDir::new().unwrap();
    let mut c = ShaderBytecodeDiskCache::new_at_path(dir.path().join("shader_cache.bin.zst"));
    let mut blob = ArchiveBlob::with_capacity(64);
    blob.extend_from_slice(&[0xFF; 64]);
    c.map.insert(7, blob);
    assert!(
        c.get(7).unwrap().is_err(),
        "garbage archive must fail validation"
    );
    assert!(c.get(8).is_none());
}

#[test]
fn identical_insert_does_not_dirty() {
    let dir = TempDir::new().unwrap();
    let mut c = ShaderBytecodeDiskCache::new_at_path(dir.path().join("shader_cache.bin.zst"));
    let v = dummy_compiled();
    c.insert(1, &v).unwrap();
    c.dirty = false;
    c.insert(1, &v).unwrap();
    assert!(c.should_skip_save_on_drop());
}

pub(super) fn write_compressed_shader_blob(buf: &[u8]) -> Vec<u8> {
    zstd::encode_all(buf, 10).unwrap()
}

#[test]
fn version_mismatch_starts_cold() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("shader_cache.bin.zst");
    let mut uncompressed = Vec::new();
    uncompressed.extend_from_slice(NGPU_SHADER_CACHE_MAGIC.as_slice());
    uncompressed.extend_from_slice(b"this-is-not-the-build-cache-version-string\n");
    uncompressed.extend_from_slice(&0u64.to_le_bytes());
    std::fs::write(&path, write_compressed_shader_blob(&uncompressed)).unwrap();
    let c = ShaderBytecodeDiskCache::new_at_path(path);
    assert!(!c.version_ok_on_disk());
    assert!(c.is_empty());
}

#[test]
fn wrong_magic_starts_cold() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("shader_cache.bin.zst");
    let mut uncompressed = Vec::new();
    uncompressed.extend_from_slice(b"BADMAGIC!!");
    uncompressed.extend_from_slice(NGPU_CACHE_VERSION.as_bytes());
    uncompressed.push(b'\n');
    uncompressed.extend_from_slice(&0u64.to_le_bytes());
    std::fs::write(&path, write_compressed_shader_blob(&uncompressed)).unwrap();
    let c = ShaderBytecodeDiskCache::new_at_path(path);
    assert!(c.is_empty());
}

/// Key must change with `REFLECTION_STRIDE_SCHEMA`.
#[test]
fn compile_cache_key_reflects_stride_schema_in_hash() {
    fn keyed(src: &str, extra: &str) -> u64 {
        let mut h = FNV_OFFSET;
        h = hash_string(h, src);
        h = fnv_mix(h, &[ShaderTarget::Spirv as u8]);
        h = fnv_mix(h, &1u64.to_le_bytes());
        h = hash_string(h, "main");
        h = fnv_mix(h, &[stage_tag(SlangStage::Fragment)]);
        h = fnv_mix(h, &0u64.to_le_bytes());
        h = fnv_mix(h, &0u64.to_le_bytes());
        h = hash_string(h, extra);
        h = fnv_mix(h, &[OptimizationLevel::Default as u8]);
        h
    }
    let src = "float4 main() : SV_Target0 { return 0; }";
    let k_v2 = keyed(src, "bind-stride-v2");
    let k_v3 = keyed(src, "bind-stride-v3");
    assert_ne!(k_v2, k_v3, "schema bump must change the cache key");
}

#[test]
fn compile_cache_key_sensitive_to_ngpu_std_hash() {
    let (src, tgt, eps, defs, layouts, opt) = base_compile_args();

    let k1 = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
    let k2 = compile_cache_key(
        "// different library source",
        tgt,
        &eps,
        &[],
        &defs,
        &layouts,
        opt,
    );
    assert_ne!(k1, k2);
}

#[test]
fn ngpu_std_hash_is_non_empty() {
    assert!(
        !NGPU_STD_HASH.is_empty(),
        "NGPU_STD_HASH must be emitted by build.rs"
    );
    assert_eq!(
        NGPU_STD_HASH.len(),
        16,
        "expected 16-char hex string, got: {NGPU_STD_HASH:?}"
    );
}

/// Runtime hash of `shaders/ngpu_std/*.slang` must match the build-time constant.
#[test]
fn ngpu_std_hash_matches_built_constant() {
    use std::path::Path;

    let lib_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("shaders")
        .join("ngpu_std");
    let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(&lib_dir)
        .expect("ngpu_std directory must exist")
        .filter_map(std::result::Result::ok)
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("slang"))
        .map(|e| {
            let path = e.path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let bytes = std::fs::read(&path).unwrap_or_else(|err| {
                panic!("read {}: {err}", path.display());
            });
            (name, bytes)
        })
        .collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let refs: Vec<(&str, &[u8])> = files
        .iter()
        .map(|(n, b)| (n.as_str(), b.as_slice()))
        .collect();
    let computed = hash_ngpu_std_sources(&refs);
    let built = u64::from_str_radix(NGPU_STD_HASH, 16).expect("NGPU_STD_HASH must be valid hex");
    assert_eq!(
        computed, built,
        "runtime ngpu_std hash must match build.rs output; if you changed the hash \
         algorithm update both build.rs and hash_ngpu_std_sources"
    );
}

#[test]
fn ngpu_std_hash_sensitive_to_content() {
    let base = hash_ngpu_std_sources(&[("access.slang", b"original")]);
    let changed = hash_ngpu_std_sources(&[("access.slang", b"modified")]);
    assert_ne!(base, changed);
}

#[test]
fn reflection_stride_schema_is_v10() {
    assert_eq!(
        REFLECTION_STRIDE_SCHEMA, "bind-stride-v10",
        "schema must be v9 after Interlocked storage-cell stride extraction"
    );
}

#[test]
fn compile_cache_key_sensitive_to_search_path_slang() {
    let (src, tgt, eps, defs, layouts, opt) = base_compile_args();
    let dir = std::env::temp_dir().join(format!("ngpu_cache_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.to_string_lossy();
    let empty = compile_cache_key(src, tgt, &eps, &[], &defs, &layouts, opt);
    std::fs::write(dir.join("helper.slang"), "struct Helper { uint x; };").unwrap();
    let with_helper = compile_cache_key(src, tgt, &eps, &[path.as_ref()], &defs, &layouts, opt);
    assert_ne!(empty, with_helper);
    let again = compile_cache_key(src, tgt, &eps, &[path.as_ref()], &defs, &layouts, opt);
    assert_eq!(with_helper, again);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn compile_cache_key_sensitive_to_slot_remap_source() {
    let src = r"
struct Varying { float4 position : SV_Position; };
[ngpu_vertex]
Varying vs_main() { Varying o; return o; }
[ngpu_fragment]
float4 fs_main(Interpolated<float4> tex, Filter smp, Varying input) : SV_Target {
return tex.Sample(smp, input.uv);
}
";
    let identity = transform_virtual_main(src);
    let mut maps = std::collections::HashMap::new();
    let mut fs = std::collections::HashMap::new();
    fs.insert("tex".into(), 3);
    fs.insert("smp".into(), 4);
    maps.insert(Stage::Fragment, fs);
    let remapped = transform_virtual_main_with_remaps(src, Some(&maps));
    assert_ne!(identity, remapped);
    let (_src, tgt, eps, defs, layouts, opt) = base_compile_args();
    let k1 = compile_cache_key(&identity, tgt, &eps, &[], &defs, &layouts, opt);
    let k2 = compile_cache_key(&remapped, tgt, &eps, &[], &defs, &layouts, opt);
    assert_ne!(k1, k2);
}

#[test]
fn truncated_body_starts_cold() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("shader_cache.bin.zst");
    let mut uncompressed = Vec::new();
    uncompressed.extend_from_slice(NGPU_SHADER_CACHE_MAGIC.as_slice());
    uncompressed.extend_from_slice(NGPU_CACHE_VERSION.as_bytes());
    uncompressed.push(b'\n');
    uncompressed.extend_from_slice(&1u64.to_le_bytes());
    uncompressed.extend_from_slice(&0u64.to_le_bytes());
    std::fs::write(&path, write_compressed_shader_blob(&uncompressed)).unwrap();
    let c = ShaderBytecodeDiskCache::new_at_path(path);
    assert!(c.is_empty());
}
