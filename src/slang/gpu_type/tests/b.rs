use super::super::*;

#[test]
fn doom_static_vertex_spirv_bufro_stride_matches_array_stride() {
    use crate::slang::{ShaderTarget, SlangCompiler, SlangStage};
    use crate::types::OptimizationLevel;

    crate::gpu_struct! {
                struct StaticVertex {
                pos: [f32; 3],
                atlas_uv: [f32; 2],
                tile_uv: [f32; 2],
                tile_size: [f32; 2],
                scroll_rate: f32,
                row_height: f32,
                num_frames: u32,
                light: u32,
                use_flat_atlas: u32,
    }
            }

    assert_eq!(StaticVertex::GPU_TYPE.storage_stride().unwrap(), 64);
    let generated = StaticVertex::GPU_TYPE.generate().unwrap();
    let source = format!(
        "{}\nimport ngpu_std;\n\
         [ngpu_compute]\n[numthreads(1, 1, 1)]\n\
         void cs_main(BufRO<StaticVertex> verts, Scattered<uint> output, ThreadId id) {{\n\
             StaticVertex v = verts[id.x];\n\
             output[id.x] = asuint(v.atlas_uv.x) + v.use_flat_atlas;\n\
         }}",
        generated.source
    );
    let compiler = SlangCompiler::new().expect("Slang compiler");
    let shader_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("shaders")
        .to_string_lossy()
        .into_owned();
    let result = compiler
        .compile_with_reflection(
            &source,
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[&shader_path],
            &[("__SPIRV__", "1")],
            &[generated.check],
            OptimizationLevel::None,
        )
        .expect("StaticVertex BufRO SPIR-V");
    assert_eq!(
        result.reflection.binding_element_strides[0],
        Some(64),
        "Slang reflection BufRO<StaticVertex> stride"
    );
    let generated = StaticVertex::GPU_TYPE.generate().unwrap();
    compiler
        .compile_with_reflection(
            &source,
            ShaderTarget::Metal,
            &[("cs_main", SlangStage::Compute)],
            &[&shader_path],
            &[("__METAL__", "1")],
            &[generated.check],
            OptimizationLevel::None,
        )
        .expect("StaticVertex BufRO Metal");
    let spirv_strides = spirv_array_strides(&result.shader.data);
    assert!(
        spirv_strides.contains(&64),
        "SPIR-V ArrayStride must include packed 64, got {spirv_strides:?}"
    );
}

#[test]
fn float2_member_rounds_storage_stride_to_eight() {
    // Regression: contixion's GlyphRaw (float2 + uint * 5, 28 host bytes).
    // std430 rounds the SPIR-V ArrayStride of a struct containing a
    // float2 up to a multiple of 8, so the storage stride is 32; the
    // packer used to report 28 and every glyph after the first shifted.
    crate::gpu_struct! {
        struct GlyphRaw {
            origin: [f32; 2],
            a: u32,
            b: u32,
            c: u32,
            d: u32,
            e: u32,
        }
    }

    assert_eq!(std::mem::size_of::<GlyphRaw>(), 28);
    assert_eq!(GlyphRaw::GPU_TYPE.storage_stride().unwrap(), 32);
    assert!(!GlyphRaw::GPU_TYPE.storage_matches_host().unwrap());

    let generated = GlyphRaw::GPU_TYPE.generate().unwrap();
    assert!(
        generated.source.contains("uint __ngpu_pad0;"),
        "tail padding must force the 32-byte stride on every backend:\n{}",
        generated.source
    );
    assert_eq!(generated.check.rust_size, 32);
    assert_eq!(
        generated.check.rust_fields.last().unwrap(),
        &("__ngpu_pad0".to_string(), 28, 4)
    );

    let glyphs = [
        GlyphRaw {
            origin: [1.0, 2.0],
            a: 3,
            b: 4,
            c: 5,
            d: 6,
            e: 7,
        },
        GlyphRaw {
            origin: [8.0, 9.0],
            a: 10,
            b: 11,
            c: 12,
            d: 13,
            e: 14,
        },
    ];
    let bytes = GlyphRaw::GPU_TYPE.encode_pod_slice(&glyphs).unwrap();
    assert_eq!(bytes.len(), 64);
    assert_eq!(&bytes[28..32], &[0, 0, 0, 0]);
    let second_origin: [f32; 2] = bytemuck::pod_read_unaligned(&bytes[32..40]);
    assert_eq!(second_origin, [8.0, 9.0]);
    let second_e: u32 = bytemuck::pod_read_unaligned(&bytes[56..60]);
    assert_eq!(second_e, 14);
}

#[test]
fn storage_stride_rounds_to_max_member_alignment() {
    use GpuFieldType::{F32, F32x2, F32x2x2, F32x3, F32x4, I32x2, U32, U32x2};

    // (field types, expected storage offsets, expected stride)
    let cases: &[(&[GpuFieldType], &[usize], usize)] = &[
        // Align-8 members round the stride up to a multiple of 8.
        (&[F32x2, U32], &[0, 8], 16),
        (&[U32x2, U32, U32, U32], &[0, 8, 12, 16], 24),
        (&[I32x2, F32x2, U32], &[0, 8, 16], 24),
        // Align-8 member placement inside the struct is unchanged.
        (&[U32, F32x2], &[0, 8], 16),
        // Scalar-only structs keep 4-byte granularity.
        (&[F32, U32, F32], &[0, 4, 8], 12),
        // Align-16 members (and the float3 struct-alignment rule) still
        // round the stride up to a multiple of 16.
        (&[F32x4, U32], &[0, 16], 32),
        (&[F32x2x2, U32], &[0, 16], 32),
        (&[F32x3, U32, U32], &[0, 12, 16], 32),
    ];
    for (types, expected_offsets, expected_stride) in cases {
        let mut host_offset = 0usize;
        let fields: Vec<GpuField<'_>> = types
            .iter()
            .map(|ty| {
                let field = GpuField {
                    name: "f",
                    offset: host_offset,
                    size: ty.size(),
                    ty: *ty,
                };
                host_offset += ty.size();
                field
            })
            .collect();
        let packed = GpuType {
            type_name: "Case",
            rust_size: host_offset,
            fields: &fields,
        }
        .packed()
        .unwrap();
        let offsets: Vec<usize> = packed
            .fields
            .iter()
            .map(|field| field.storage_offset)
            .collect();
        assert_eq!(&offsets, expected_offsets, "offsets for {types:?}");
        assert_eq!(packed.stride, *expected_stride, "stride for {types:?}");
    }
}

#[test]
fn float2_glyph_stride_matches_backend_array_stride() {
    use crate::slang::{ShaderTarget, SlangCompiler, SlangStage};
    use crate::types::OptimizationLevel;

    crate::gpu_struct! {
        struct GlyphRaw {
            origin: [f32; 2],
            a: u32,
            b: u32,
            c: u32,
            d: u32,
            e: u32,
        }
    }

    assert_eq!(GlyphRaw::GPU_TYPE.storage_stride().unwrap(), 32);
    let generated = GlyphRaw::GPU_TYPE.generate().unwrap();
    let source = format!(
        "{}\nimport ngpu_std;\n\
         [ngpu_compute]\n[numthreads(1, 1, 1)]\n\
         void cs_main(BufRO<GlyphRaw> glyphs, Scattered<uint> output, ThreadId id) {{\n\
             GlyphRaw g = glyphs[id.x];\n\
             output[id.x] = asuint(g.origin.x) + g.e;\n\
         }}",
        generated.source
    );
    let compiler = SlangCompiler::new().expect("Slang compiler");
    let shader_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("shaders")
        .to_string_lossy()
        .into_owned();

    let result = compiler
        .compile_with_reflection(
            &source,
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[&shader_path],
            &[("__SPIRV__", "1")],
            &[generated.check],
            OptimizationLevel::None,
        )
        .expect("GlyphRaw BufRO SPIR-V");
    assert_eq!(result.reflection.binding_element_strides[0], Some(32));
    let spirv_strides = spirv_array_strides(&result.shader.data);
    assert!(
        spirv_strides.contains(&32),
        "SPIR-V ArrayStride must be the packed 32, got {spirv_strides:?}"
    );

    let generated = GlyphRaw::GPU_TYPE.generate().unwrap();
    let result = compiler
        .compile_with_reflection(
            &source,
            ShaderTarget::Metal,
            &[("cs_main", SlangStage::Compute)],
            &[&shader_path],
            &[("__METAL__", "1")],
            &[generated.check],
            OptimizationLevel::None,
        )
        .expect("GlyphRaw BufRO Metal");
    assert_eq!(result.reflection.binding_element_strides[0], Some(32));

    #[cfg(windows)]
    {
        let generated = GlyphRaw::GPU_TYPE.generate().unwrap();
        let result = compiler
            .compile_with_reflection(
                &source,
                ShaderTarget::Dxil,
                &[("cs_main", SlangStage::Compute)],
                &[&shader_path],
                &[("__DX12__", "1")],
                &[generated.check],
                OptimizationLevel::None,
            )
            .expect("GlyphRaw BufRO DXIL");
        assert_eq!(result.reflection.binding_element_strides[0], Some(32));
    }
}

fn spirv_array_strides(spirv: &[u8]) -> Vec<u32> {
    let words: Vec<u32> = spirv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if words.first().copied() != Some(0x0723_0203) {
        return Vec::new();
    }
    let mut strides = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if wc == 0 {
            break;
        }
        // OpDecorate = 71, Decoration ArrayStride = 6
        if op == 71 && wc >= 4 && words.get(i + 2) == Some(&6) {
            strides.push(words[i + 3]);
        }
        i += wc;
    }
    strides
}
