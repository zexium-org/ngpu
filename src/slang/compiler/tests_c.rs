use super::{OptimizationLevel, ShaderTarget, SlangCompiler, SlangStage};

/// A minimal compute shader with typed params and no gNgpuDynamic.
const TEST_SHADER: &str = r"
    import ngpu_std;

    [ngpu_compute]
    [numthreads(64, 1, 1)]
    void cs_main(BufRO<uint> src, Scattered<uint> dst, uint base, ThreadId id) {
        uint ix = id.x + base;
        dst[ix] = src[ix];
    }
";

fn shader_path() -> String {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir.join("shaders").to_string_lossy().into_owned()
}

/// `OpCapability` operands. Float16 is 9, Int64 is 11, Int16 is 22, Int8 is 39.
fn spirv_capabilities(words: &[u32]) -> Vec<u32> {
    let mut caps = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let word = words[i];
        let opcode = word & 0xffff;
        let count = (word >> 16) as usize;
        if count == 0 || i + count > words.len() {
            break;
        }
        if opcode == 17 && count >= 2 {
            caps.push(words[i + 1]);
        }
        i += count;
    }
    caps
}

#[test]
fn pretransformed_source_matches_default_spirv_compile() {
    let compiler = SlangCompiler::new().expect("Slang unavailable");
    let path = shader_path();
    let effective = crate::slang::virtual_main::effective_slang_source_for_compile(TEST_SHADER);
    let via_default = compiler
        .compile_bindless_with_reflection_and_defines(
            TEST_SHADER,
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("default SPIR-V compile");
    let via_effective = compiler
        .compile_bindless_with_reflection_effective(
            TEST_SHADER,
            effective.as_ref(),
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("effective SPIR-V compile");
    assert_eq!(via_default.shader.data, via_effective.shader.data);
    assert_eq!(
        via_default.reflection.push_constant_categories,
        via_effective.reflection.push_constant_categories
    );
}

#[test]
fn uniform_params_compile_spirv() {
    let compiler = SlangCompiler::new().expect("Slang unavailable");
    let path = shader_path();

    let output = compiler
        .compile_bindless_with_reflection_and_defines(
            TEST_SHADER,
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("SPIR-V compilation failed for uniform entry-point params");

    assert!(!output.shader.data.is_empty(), "SPIR-V output is empty");

    // Verify SPIR-V magic word (0x0723_0203).
    let words = output.shader.as_spirv().expect("should be valid SPIR-V");
    assert_eq!(words[0], 0x0723_0203, "SPIR-V magic number mismatch");

    // A plain integer compute shader must not drag in half or 64-bit integer
    // capabilities. Device creation enables those features only when the
    // device has them; this kernel has to load without them.
    let caps = spirv_capabilities(words);
    assert!(
        !caps.contains(&9) && !caps.contains(&11) && !caps.contains(&22),
        "integer copy shader requested Float16/Int64/Int16 capabilities {caps:?}"
    );

    // StorageClass::PushConstant == 9. This value should appear as a word in
    // the SPIR-V binary when uniform entry-point params are mapped to resource slots.
    assert!(
        words.contains(&9),
        "Expected PushConstant storage class (9) in SPIR-V for uniform params"
    );
}

#[test]
fn tanh_sigmoid_spirv_stays_f32() {
    let compiler = SlangCompiler::new().expect("Slang unavailable");
    let path = shader_path();
    let source = r"
        import ngpu_std;
        [ngpu_compute]
        [numthreads(64, 1, 1)]
        void cs_main(BufRO<float> src, Scattered<float> dst, ThreadId id) {
            dst[id.x] = ngpu_tanh(src[id.x]) + ngpu_sigmoid(src[id.x]);
        }
    ";
    let output = compiler
        .compile_bindless_with_reflection_and_defines(
            source,
            ShaderTarget::Spirv,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("tanh/sigmoid SPIR-V");
    let words = output.shader.as_spirv().expect("spirv");
    let caps = spirv_capabilities(words);
    assert!(
        !caps.contains(&9) && !caps.contains(&11) && !caps.contains(&22) && !caps.contains(&39),
        "tanh/sigmoid shader requested Float16/Int64/Int16/Int8 capabilities {caps:?}"
    );
}

#[cfg(target_os = "windows")]
#[test]
fn uniform_params_compile_dxil() {
    let compiler = SlangCompiler::new().expect("Slang unavailable");
    let path = shader_path();

    let output = compiler
        .compile_bindless_with_reflection_and_defines(
            TEST_SHADER,
            ShaderTarget::Dxil,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("DXIL compilation failed for uniform entry-point params");

    assert!(!output.shader.data.is_empty(), "DXIL output is empty");
    // DXIL container magic: "DXBC" = 0x43425844 at byte offset 0.
    let magic = u32::from_le_bytes(output.shader.data[..4].try_into().unwrap());
    assert_eq!(magic, 0x4342_5844, "DXIL magic 'DXBC' mismatch");
}

#[test]
fn uniform_params_compile_metal() {
    let compiler = SlangCompiler::new().expect("Slang unavailable");
    let path = shader_path();

    let output = compiler
        .compile_bindless_with_reflection_and_defines(
            TEST_SHADER,
            ShaderTarget::Metal,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("Metal MSL compilation failed for uniform entry-point params");

    let msl = String::from_utf8_lossy(&output.shader.data);
    assert!(!msl.is_empty(), "Metal MSL output is empty");

    // Slang emits uniform entry-point params as a generated struct (EntryPointParams
    // or similar) passed at a specific buffer slot. The struct name may vary by Slang
    // version, but the kernel's argument list should contain a [[buffer(...)]] binding.
    assert!(
        msl.contains("[[buffer(") || msl.contains("buffer("),
        "Expected Metal buffer binding for uniform params in MSL:\n{msl}"
    );
}

/// Regression: bindless sampled/storage textures whose texel type differs
/// from the argument-buffer storage type (`float4`) must not emit an
/// `as_type` cast between a texture handle and `uint2`; MSL rejects it.
#[test]
fn metal_bindless_texture_texel_types_compile() {
    let compiler = SlangCompiler::new().expect("Slang unavailable");
    let path = shader_path();
    let src = r"
        import ngpu_std;

        [ngpu_compute]
        [numthreads(8, 8, 1)]
        void cs_main(Interpolated<float> atlas, DirectSpatial<float> dst,
                     DirectSpatial<float4> color, Filter filter, ThreadId id) {
            float v = atlas.Sample(filter, float2(0.5, 0.5));
            dst[id.xy] = v;
            color[id.xy] = float4(v);
        }
    ";
    let output = compiler
        .compile_bindless_with_reflection_and_defines(
            src,
            ShaderTarget::Metal,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[],
            &[],
            OptimizationLevel::Default,
        )
        .expect("Metal MSL compilation failed for bindless textures");
    let msl = String::from_utf8_lossy(&output.shader.data);
    assert!(
        !msl.contains("as_type<texture2d") && !msl.contains("as_type<uint2>"),
        "MSL must not cast texture handles through uint2:\n{msl}"
    );
    // The bindless storage array is declared read-write (baseline).
    // Narrowing it to sampled with a reinterpret at the accessor was
    // refuted on the Apple Paravirtual device (writes still zero,
    // sampled read regressed), so no cast helper may reappear.
    assert!(
        msl.contains("array<texture2d<float, access::read_write>")
            && !msl.contains("__ngpu_storage_image_cast"),
        "MSL bindless storage array must stay access::read_write:\n{msl}"
    );
}

/// Regression: compiled Metal output must not contain gNgpuDynamic or
/// `NgpuDynamicSlots` — both were removed in the gNgpuDynamic migration.
#[test]
fn no_gngpudynamic_in_compiled_output() {
    let compiler = SlangCompiler::new().expect("Slang unavailable");
    let path = shader_path();

    let output = compiler
        .compile_bindless_with_reflection_and_defines(
            TEST_SHADER,
            ShaderTarget::Metal,
            &[("cs_main", SlangStage::Compute)],
            &[&path],
            &[],
            &[],
            OptimizationLevel::None,
        )
        .expect("Metal MSL compilation failed");

    let msl = String::from_utf8_lossy(&output.shader.data);
    assert!(
        !msl.contains("gNgpuDynamic"),
        "gNgpuDynamic must not appear in output MSL"
    );
    assert!(
        !msl.contains("NgpuDynamicSlots"),
        "NgpuDynamicSlots must not appear in output MSL"
    );
}

#[test]
fn compile_vertex_and_fragment_wgsl_in_one_request() {
    let compiler = SlangCompiler::new().expect("Slang unavailable");
    let src = r#"
struct VertexInput {
float2 position : POSITION;
float4 color : COLOR;
};
struct VertexOutput {
float4 position : SV_Position;
float4 color : COLOR;
};
[shader("vertex")]
VertexOutput vs_main(VertexInput input) {
VertexOutput output;
output.position = float4(input.position, 0.0, 1.0);
output.color = input.color;
return output;
}
[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target {
return input.color;
}
"#;
    let combined = compiler
        .compile_bindless_with_reflection_and_defines(
            src,
            ShaderTarget::Wgsl,
            &[
                ("vs_main", SlangStage::Vertex),
                ("fs_main", SlangStage::Fragment),
            ],
            &[],
            &[],
            &[],
            OptimizationLevel::Default,
        )
        .expect("combined vs/fs WGSL compile");
    let vs = combined.shader.as_str().expect("vs WGSL");
    let fs = combined
        .entry_point(1)
        .and_then(|s| s.as_str())
        .expect("fs WGSL");
    assert!(vs.contains("@vertex"), "missing vertex entry:\n{vs}");
    assert!(fs.contains("@fragment"), "missing fragment entry:\n{fs}");
    assert_eq!(combined.extra_entry_points.len(), 1);
}
