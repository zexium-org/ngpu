use super::super::*;

#[test]
fn packer_inserts_float3_then_float2_gap() {
    let fields = [
        GpuField {
            name: "position",
            offset: 0,
            size: 12,
            ty: GpuFieldType::F32x3,
        },
        GpuField {
            name: "uv",
            offset: 12,
            size: 8,
            ty: GpuFieldType::F32x2,
        },
    ];
    let packed = GpuType {
        type_name: "Vertex",
        rust_size: 20,
        fields: &fields,
    }
    .packed()
    .unwrap();
    assert_eq!(packed.fields[1].storage_offset, 16);
    assert_eq!(packed.stride, 32);
}

#[test]
fn generated_struct_inserts_internal_and_tail_padding() {
    let fields = [
        GpuField {
            name: "position",
            offset: 0,
            size: 12,
            ty: GpuFieldType::F32x3,
        },
        GpuField {
            name: "uv",
            offset: 12,
            size: 8,
            ty: GpuFieldType::F32x2,
        },
    ];
    let generated = GpuType {
        type_name: "Vertex",
        rust_size: 20,
        fields: &fields,
    }
    .generate()
    .unwrap();

    assert!(generated.source.contains("__ngpu_c3_position_x;"));
    assert!(generated.source.contains("property position : float3"));
    assert!(generated.source.contains("uint __ngpu_pad0;"));
    assert!(generated.source.contains("float2 uv;"));
    assert_eq!(
        generated.check.rust_fields,
        vec![
            ("__ngpu_c3_position_x".into(), 0, 4),
            ("__ngpu_c3_position_y".into(), 4, 4),
            ("__ngpu_c3_position_z".into(), 8, 4),
            ("__ngpu_pad0".into(), 12, 4),
            ("uv".into(), 16, 8),
            ("__ngpu_pad1".into(), 24, 4),
            ("__ngpu_pad2".into(), 28, 4),
        ]
    );
    assert_eq!(generated.check.rust_size, 32);
}

#[test]
fn generated_struct_rejects_reserved_field_names() {
    let fields = [GpuField {
        name: "__ngpu_pad7",
        offset: 0,
        size: 4,
        ty: GpuFieldType::U32,
    }];
    let err = GpuType {
        type_name: "Bad",
        rust_size: 4,
        fields: &fields,
    }
    .generate()
    .unwrap_err()
    .to_string();
    assert!(err.contains("reserved prefix"), "{err}");
}

#[test]
fn scalar_triple_needs_no_author_padding() {
    crate::gpu_struct! {
                struct Uniforms {
                width: u32,
                height: u32,
                time: f32,
    }
            }

    assert_eq!(std::mem::size_of::<Uniforms>(), 12);
    assert_eq!(Uniforms::GPU_TYPE.storage_stride().unwrap(), 12);
    assert!(Uniforms::GPU_TYPE.storage_matches_host().unwrap());
    let generated = Uniforms::GPU_TYPE.generate().unwrap();
    assert!(
        !generated.source.contains("__ngpu_pad"),
        "scalar triple must not inject pad fields:\n{}",
        generated.source
    );
    assert!(
        !generated.source.contains("_padding"),
        "author padding must not appear:\n{}",
        generated.source
    );
    let host = Uniforms {
        width: 8,
        height: 4,
        time: 1.5,
    };
    let bytes = Uniforms::GPU_TYPE.encode_pod_slice(&[host]).unwrap();
    assert_eq!(bytes.len(), 12);
    assert_eq!(&bytes[..], bytemuck::bytes_of(&host));
}

#[test]
fn gpu_attr_supplies_pod_without_direct_bytemuck_derive() {
    crate::gpu_struct! {
        struct Uniforms {
            width: u32,
            height: u32,
            time: f32,
        }
    }

    fn assert_pod<T: crate::__private::Pod>() {}
    assert_pod::<Uniforms>();
    assert_eq!(std::mem::size_of::<Uniforms>(), 12);
    assert_eq!(Uniforms::GPU_TYPE.storage_stride().unwrap(), 12);
    let host = Uniforms {
        width: 8,
        height: 4,
        time: 1.5,
    };
    let bytes = Uniforms::GPU_TYPE.encode_pod_slice(&[host]).unwrap();
    assert_eq!(bytes.len(), 12);
    assert_eq!(&bytes[..], bytemuck::bytes_of(&host));
}

#[test]
fn encode_copies_logical_fields_into_storage_gaps() {
    crate::gpu_struct! {
                struct TightVertex {
                position: [f32; 3],
                uv: [f32; 2],
    }
            }

    let host = TightVertex {
        position: [1.0, 2.0, 3.0],
        uv: [4.0, 5.0],
    };
    let bytes = TightVertex::GPU_TYPE.encode_pod_slice(&[host]).unwrap();
    assert_eq!(bytes.len(), 32);
    let pos: [f32; 3] = bytemuck::pod_read_unaligned(&bytes[0..12]);
    let uv: [f32; 2] = bytemuck::pod_read_unaligned(&bytes[16..24]);
    assert_eq!(pos, [1.0, 2.0, 3.0]);
    assert_eq!(uv, [4.0, 5.0]);
    assert_eq!(&bytes[12..16], &[0, 0, 0, 0]);
    assert_eq!(&bytes[24..32], &[0, 0, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn tight_float3_then_float2_matches_structured_buffer_stride() {
    use crate::slang::{ShaderTarget, SlangCompiler, SlangStage};
    use crate::types::OptimizationLevel;

    crate::gpu_struct! {
                struct TightVertex {
                position: [f32; 3],
                uv: [f32; 2],
                light: u32,
    }
            }

    let generated = TightVertex::GPU_TYPE.generate().unwrap();
    assert!(
        generated.source.contains("uint __ngpu_pad0;"),
        "packer must insert reserved padding:\n{}",
        generated.source
    );
    let source = format!(
        "{}\nimport ngpu_std;\n\
         [ngpu_compute]\n[numthreads(1, 1, 1)]\n\
         void cs_main(BufRO<TightVertex> input, Scattered<uint> output, ThreadId id) {{\n\
             TightVertex v = input[id.x];\n\
             output[id.x] = asuint(v.position.x + v.uv.x) + v.light;\n\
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
        .expect("generated struct must compile and reflect");
    assert_eq!(result.reflection.binding_element_strides[0], Some(32));

    let generated = TightVertex::GPU_TYPE.generate().unwrap();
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
        .expect("generated struct must compile and reflect for Metal");
    assert_eq!(result.reflection.binding_element_strides[0], Some(32));

    #[cfg(windows)]
    {
        let generated = TightVertex::GPU_TYPE.generate().unwrap();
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
            .expect("generated struct must compile and reflect for DXIL");
        assert_eq!(result.reflection.binding_element_strides[0], Some(32));
    }
}

#[test]
fn matrix_after_float3_gets_storage_padding() {
    crate::gpu_struct! {
                struct Camera {
                origin: [f32; 3],
                transform: [[f32; 4]; 4],
    }
            }

    let packed = Camera::GPU_TYPE.packed().unwrap();
    assert_eq!(packed.fields[0].storage_offset, 0);
    assert_eq!(packed.fields[1].storage_offset, 16);
    assert_eq!(packed.stride, 80);
    let generated = Camera::GPU_TYPE.generate().unwrap();
    assert!(generated.source.contains("uint __ngpu_pad0;"));
}

#[test]
fn vertex_buffer_layout_uses_storage_offsets_not_host() {
    use crate::buffer::StructuredBufferElement;

    crate::gpu_struct! {
                struct MeshVertex {
                pos: [f32; 3],
                uv: [f32; 2],
                extra: u32,
    }
            }

    assert_eq!(std::mem::size_of::<MeshVertex>(), 24);
    assert_eq!(MeshVertex::GPU_TYPE.fields[1].offset, 12);
    assert_eq!(MeshVertex::gpu_element_stride(), 32);

    let packed = MeshVertex::GPU_TYPE.packed().unwrap();
    assert_eq!(packed.stride, 32);
    assert_eq!(packed.fields[1].storage_offset, 16);

    let layout = MeshVertex::GPU_TYPE.vertex_buffer_layout().unwrap();
    assert_eq!(layout.stride, 32);
    assert_eq!(
        layout
            .attributes
            .iter()
            .map(|attribute| (attribute.location, attribute.offset))
            .collect::<Vec<_>>(),
        vec![(0, 0), (1, 16), (2, 24)]
    );
}
