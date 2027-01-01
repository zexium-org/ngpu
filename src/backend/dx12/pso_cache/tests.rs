use super::super::types::PsoCache;
use super::*;
use crate::types::ColorTargetState;
use crate::types::{
    Blend, BlendState, ColorWrites, CompareFunction, DepthFormat, DepthStencilState, DepthWrite,
    PrimitiveTopology, RenderFormat, VertexAttribute, VertexBufferLayout, VertexFormat,
};
use std::collections::HashMap;
use tempfile::TempDir;

#[test]
fn fnv1a64_deterministic() {
    let b = b"hello_dx12_pso_hash";
    assert_eq!(fnv1a64(b), fnv1a64(b));
}

#[test]
fn fnv1a64_different_inputs_differ() {
    let mut a = vec![7u8, 42, 1, 2, 3];
    let h0 = fnv1a64(&a);
    let last = usize::checked_sub(a.len(), 1).unwrap();
    a[last] ^= 0xff;
    assert_ne!(h0, fnv1a64(&a));
}

fn sample_vertex_layout() -> VertexBufferLayout {
    VertexBufferLayout {
        stride: 16,
        attributes: vec![VertexAttribute {
            location: 0,
            format: VertexFormat::Float32x3,
            offset: 0,
        }],
    }
}

fn base_gfx_key_args() -> (
    &'static [u8],
    &'static [u8],
    VertexBufferLayout,
    PrimitiveTopology,
    RenderFormat,
    Option<DepthStencilState>,
) {
    (
        b"vs bytecode",
        b"fs bytecode",
        sample_vertex_layout(),
        PrimitiveTopology::TriangleList,
        RenderFormat::Rgba8Unorm,
        Some(DepthStencilState {
            format: DepthFormat::Depth24Plus,
            depth_write: DepthWrite::Enabled,
            depth_compare: CompareFunction::Less,
        }),
    )
}

fn tgt(format: RenderFormat, blend: Blend) -> [ColorTargetState; 1] {
    [ColorTargetState {
        format,
        blend,
        ..Default::default()
    }]
}

#[test]
fn graphics_pso_key_sensitive_to_vs() {
    let (_, fs, vl, topo, tf, ds) = base_gfx_key_args();
    let k0 = graphics_pso_key(
        b"vs_a",
        fs,
        &vl,
        topo,
        &tgt(tf, Blend::Replace),
        ds.as_ref(),
        crate::types::SampleCount::X1,
    );
    assert_ne!(
        k0,
        graphics_pso_key(
            b"vs_b",
            fs,
            &vl,
            topo,
            &tgt(tf, Blend::Replace),
            ds.as_ref(),
            crate::types::SampleCount::X1
        ),
    );
}

#[test]
fn graphics_pso_key_sensitive_to_fs() {
    let (vs, _, vl, topo, tf, ds) = base_gfx_key_args();
    let k0 = graphics_pso_key(
        vs,
        b"fs_a",
        &vl,
        topo,
        &tgt(tf, Blend::Replace),
        ds.as_ref(),
        crate::types::SampleCount::X1,
    );
    assert_ne!(
        k0,
        graphics_pso_key(
            vs,
            b"fs_b",
            &vl,
            topo,
            &tgt(tf, Blend::Replace),
            ds.as_ref(),
            crate::types::SampleCount::X1
        ),
    );
}

#[test]
fn graphics_pso_key_sensitive_to_topology() {
    let (vs, fs, vl, _, tf, ds) = base_gfx_key_args();
    let line = PrimitiveTopology::LineList;
    let tri = PrimitiveTopology::TriangleList;
    assert_ne!(
        graphics_pso_key(
            vs,
            fs,
            &vl,
            tri,
            &tgt(tf, Blend::Replace),
            ds.as_ref(),
            crate::types::SampleCount::X1
        ),
        graphics_pso_key(
            vs,
            fs,
            &vl,
            line,
            &tgt(tf, Blend::Replace),
            ds.as_ref(),
            crate::types::SampleCount::X1
        ),
    );
}

#[test]
fn graphics_pso_key_sensitive_to_target_format() {
    let (vs, fs, vl, topo, _, ds) = base_gfx_key_args();
    assert_ne!(
        graphics_pso_key(
            vs,
            fs,
            &vl,
            topo,
            &tgt(RenderFormat::Rgba8Unorm, Blend::Replace),
            ds.as_ref(),
            crate::types::SampleCount::X1
        ),
        graphics_pso_key(
            vs,
            fs,
            &vl,
            topo,
            &tgt(RenderFormat::Rgba32Float, Blend::Replace),
            ds.as_ref(),
            crate::types::SampleCount::X1
        ),
    );
}

#[test]
fn graphics_pso_key_sensitive_to_depth_stencil() {
    let (vs, fs, vl, topo, tf, _) = base_gfx_key_args();
    let ds = DepthStencilState {
        format: DepthFormat::Depth32Float,
        depth_write: DepthWrite::Disabled,
        depth_compare: CompareFunction::Always,
    };
    assert_ne!(
        graphics_pso_key(
            vs,
            fs,
            &vl,
            topo,
            &tgt(tf, Blend::Replace),
            None,
            crate::types::SampleCount::X1
        ),
        graphics_pso_key(
            vs,
            fs,
            &vl,
            topo,
            &tgt(tf, Blend::Replace),
            Some(&ds),
            crate::types::SampleCount::X1
        ),
    );
}

#[test]
fn graphics_pso_key_sensitive_to_blend() {
    let (vs, fs, vl, topo, tf, ds) = base_gfx_key_args();
    let opaque = graphics_pso_key(
        vs,
        fs,
        &vl,
        topo,
        &tgt(tf, Blend::Replace),
        ds.as_ref(),
        crate::types::SampleCount::X1,
    );
    let alpha = graphics_pso_key(
        vs,
        fs,
        &vl,
        topo,
        &tgt(tf, Blend::State(BlendState::ALPHA)),
        ds.as_ref(),
        crate::types::SampleCount::X1,
    );
    let additive = graphics_pso_key(
        vs,
        fs,
        &vl,
        topo,
        &tgt(tf, Blend::State(BlendState::ADDITIVE)),
        ds.as_ref(),
        crate::types::SampleCount::X1,
    );
    assert_ne!(opaque, alpha);
    assert_ne!(alpha, additive);
}

#[test]
fn graphics_pso_key_sensitive_to_target_count_and_mask() {
    let (vs, fs, vl, topo, tf, ds) = base_gfx_key_args();
    let one = tgt(tf, Blend::Replace)[0];
    let masked = ColorTargetState {
        write_mask: ColorWrites::RED,
        ..one
    };
    let base = graphics_pso_key(
        vs,
        fs,
        &vl,
        topo,
        &[one],
        ds.as_ref(),
        crate::types::SampleCount::X1,
    );
    assert_ne!(
        base,
        graphics_pso_key(
            vs,
            fs,
            &vl,
            topo,
            &[one, one],
            ds.as_ref(),
            crate::types::SampleCount::X1
        )
    );
    assert_ne!(
        base,
        graphics_pso_key(
            vs,
            fs,
            &vl,
            topo,
            &[masked],
            ds.as_ref(),
            crate::types::SampleCount::X1
        )
    );
}

#[test]
fn compute_pso_key_deterministic() {
    let cs = b"minimal_cs_blob";
    assert_eq!(compute_pso_key(cs), compute_pso_key(cs));
}

#[test]
fn compute_pso_key_differs_with_cs_change() {
    assert_ne!(compute_pso_key(b"aaa"), compute_pso_key(b"aab"));
}

const fn test_identity() -> PsoCacheIdentity {
    PsoCacheIdentity {
        driver_version: 0x20_0000_0010_0440,
        vendor_id: 0x10de,
        device_id: 0x2803,
    }
}

#[test]
fn save_load_roundtrip_empty() {
    let td = TempDir::new().unwrap();
    let path = td.path().join("pso.bin");
    let g_in = HashMap::<u64, Vec<u8>>::new();
    let c_in = HashMap::<u64, Vec<u8>>::new();
    save_maps(&path, test_identity(), &g_in, &c_in).unwrap();
    let (g_out, c_out) = load_maps(&path, test_identity());
    assert!(g_out.is_empty());
    assert!(c_out.is_empty());
}

#[test]
fn save_load_roundtrip_populated() {
    let td = TempDir::new().unwrap();
    let path = td.path().join("pso.bin");
    let mut g = HashMap::new();
    g.insert(1u64, vec![10, 20, 30]);
    g.insert(9u64, vec![255]);
    let mut c = HashMap::new();
    c.insert(100u64, vec![1, 2, 3, 4]);
    save_maps(&path, test_identity(), &g, &c).unwrap();
    let (g2, c2) = load_maps(&path, test_identity());
    assert_eq!(g2, g);
    assert_eq!(c2, c);
}

#[test]
fn load_maps_driver_mismatch_returns_empty() {
    let td = TempDir::new().unwrap();
    let path = td.path().join("pso.bin");
    let mut c = HashMap::new();
    c.insert(1u64, vec![9, 9, 9]);
    save_maps(&path, test_identity(), &HashMap::new(), &c).unwrap();
    let other = PsoCacheIdentity {
        driver_version: test_identity().driver_version.wrapping_add(1),
        ..test_identity()
    };
    let (g, c_out) = load_maps(&path, other);
    assert!(g.is_empty());
    assert!(c_out.is_empty());
}

#[test]
fn load_maps_legacy_v1_still_loads() {
    let td = TempDir::new().unwrap();
    let path = td.path().join("pso.bin");
    let mut data = Vec::new();
    data.extend_from_slice(FILE_MAGIC);
    data.extend_from_slice(&FILE_VERSION_LEGACY.to_le_bytes());
    data.extend_from_slice(&1u64.to_le_bytes());
    data.extend_from_slice(&7u64.to_le_bytes());
    data.extend_from_slice(&3u32.to_le_bytes());
    data.extend_from_slice(&[1, 2, 3]);
    data.extend_from_slice(&0u64.to_le_bytes());
    std::fs::write(&path, data).unwrap();
    let (g, c) = load_maps(&path, test_identity());
    assert_eq!(g.get(&7), Some(&vec![1, 2, 3]));
    assert!(c.is_empty());
}

#[test]
fn driver_stamp_rejection_drops_whole_generation() {
    let mut cache = PsoCache::new(HashMap::new(), HashMap::new(), 1, 0x10de, 0x2803);
    let old = vec![0u8; DRIVER_STAMP_PREFIX];
    let mut kept = vec![1u8; DRIVER_STAMP_PREFIX];
    kept.extend_from_slice(&[9]);
    cache.graphics_blobs.insert(1, old.clone());
    cache.compute_blobs.insert(2, old.clone());
    cache.compute_blobs.insert(3, kept.clone());
    let dropped = drop_matching_driver_stamp(&mut cache, &old);
    assert_eq!(dropped, 2);
    assert!(cache.graphics_blobs.is_empty());
    assert_eq!(cache.compute_blobs.get(&3), Some(&kept));
    assert!(cache.dirty);
}

#[test]
fn live_driver_stamp_drops_foreign_entries_once() {
    let mut cache = PsoCache::new(HashMap::new(), HashMap::new(), 1, 0x10de, 0x2803);
    let mut old = vec![0u8; DRIVER_STAMP_PREFIX];
    old[0] = 2;
    let live = vec![7u8; DRIVER_STAMP_PREFIX + 4];
    cache.compute_blobs.insert(1, old);
    cache.compute_blobs.insert(2, live.clone());
    retain_live_driver_stamp(&mut cache, &live);
    assert_eq!(cache.compute_blobs.len(), 1);
    retain_live_driver_stamp(&mut cache, &live);
    assert!(cache.driver_stamp_aligned);
    assert_eq!(cache.compute_blobs.len(), 1);
}

#[test]
fn load_maps_missing_file_returns_empty() {
    let td = TempDir::new().unwrap();
    let path = td.path().join("never_written.bin");
    let (g, c) = load_maps(&path, test_identity());
    assert!(g.is_empty());
    assert!(c.is_empty());
}

#[test]
fn parse_file_bad_magic() {
    let mut data = vec![b'X'; 8];
    data.extend_from_slice(&FILE_VERSION.to_le_bytes());
    data.extend_from_slice(&0u64.to_le_bytes());
    assert!(parse_file(&data, None).is_err());
}

#[test]
fn parse_file_wrong_version() {
    let mut data = Vec::new();
    data.extend_from_slice(FILE_MAGIC);
    data.extend_from_slice(&0u32.to_le_bytes());
    data.extend_from_slice(&0u64.to_le_bytes());
    data.extend_from_slice(&0u64.to_le_bytes());
    assert!(parse_file(&data, None).is_err());
}

#[test]
fn parse_file_truncated() {
    let mut data = Vec::new();
    data.extend_from_slice(FILE_MAGIC);
    data.extend_from_slice(&FILE_VERSION.to_le_bytes());
    data.extend_from_slice(&0u64.to_le_bytes());
    assert!(parse_file(&data, None).is_err());
}
