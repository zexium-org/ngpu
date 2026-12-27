use super::patch::{
    patch_compute_msl, patch_compute_msl_entry_point_params, patch_mesh_msl_user_semantics,
    patch_msl_threadgroup_copies, patch_vertex_msl_entry_point_params,
    patch_vertex_stage_in_pointer,
};

/// Strip wrapper `[[stage_in]]` on `thread*`; keep the entry point's.
#[test]
fn stage_in_stripped_from_internal_thread_pointer_fn() {
    let msl = concat!(
        "StaticVarying_0 vs_main_0(",
        "const StaticVertexIn_0 thread* _pt0_0 [[stage_in]], ",
        "KernelContext_0 thread* kernelContext_4)\n",
        "{\n    return _pt0_0;\n}\n",
        "[[vertex]] vs_main_Result_0 vs_main(",
        "vertexInput_0 _S19 [[stage_in]], ",
        "NgpuBindlessResources_default_0 constant* gNgpu_1 [[buffer(0)]], ",
        "EntryPointParams_0 constant* _ngpu_ep [[buffer(1)]])\n",
        "{\n    return _S19;\n}\n",
    );

    let out = patch_vertex_stage_in_pointer(msl);

    assert!(
        out.contains("thread* _pt0_0,"),
        "thread pointer parameter should remain without [[stage_in]]"
    );
    assert!(
        !out.contains("_pt0_0 [[stage_in]]"),
        "[[stage_in]] must be stripped from the thread* pointer parameter"
    );

    assert!(
        out.contains("_S19 [[stage_in]]"),
        "[[stage_in]] on the real vertex entry point must not be touched"
    );
}

/// Regression: helper `thread*` without `[[stage_in]]` must not trigger stripping.
#[test]
fn stage_in_preserved_when_thread_star_only_in_helper_fn() {
    let msl = concat!(
        "VertexOutput_0 _ngpu_user_vs_main_0(const VertexInput_0 thread* input_0)\n",
        "{\n    return *input_0;\n}\n",
        "[[vertex]] vs_main_Result_0 vs_main(vertexInput_0 _S1 [[stage_in]])\n",
        "{\n    return _S1;\n}\n",
    );

    let out = patch_vertex_stage_in_pointer(msl);

    assert_eq!(
        out, msl,
        "MSL must be unchanged when [[stage_in]] is only on a value-type entry point"
    );
}

#[test]
fn stage_in_noop_when_absent() {
    let msl = "[[kernel]] void cs_main(device uint* buf [[buffer(0)]])\n{\n}\n";
    let out = patch_vertex_stage_in_pointer(msl);
    assert_eq!(
        out, msl,
        "MSL without [[stage_in]] must pass through unchanged"
    );
}

#[test]
fn mesh_user_semantics_match_fragment_stage_in() {
    let mesh = concat!(
        "struct Varying_0 {\n",
        "    float4 position_0 [[position]];\n",
        "    float dist_0 [[user(TEXCOORD0)]];\n",
        "    float2 tile_uv_0 [[user(TEXCOORD1)]];\n",
        "    uint flag_0 [[user(TEXCOORD2)]];\n",
        "};\n",
    );
    let out = patch_mesh_msl_user_semantics(mesh);
    assert!(out.contains("[[user(TEXCOORD)]]"), "{out}");
    assert!(out.contains("[[user(TEXCOORD_1)]]"), "{out}");
    assert!(out.contains("[[user(TEXCOORD_2)]]"), "{out}");
    assert!(!out.contains("[[user(TEXCOORD0)]]"), "{out}");
    assert!(!out.contains("[[user(TEXCOORD1)]]"), "{out}");
    assert_eq!(patch_mesh_msl_user_semantics(&out), out);
}

/// Inject `[[buffer(1)]]` and wire `entryPointParams_0`.
#[test]
fn vertex_ep_params_injected_when_buffer1_missing() {
    let msl = concat!(
        "struct EntryPointParams_0 { uint _bw0_0; };\n",
        "struct KernelContext_0 {\n",
        "    NgpuBindlessResources_default_0 constant* gNgpu_0;\n",
        "    EntryPointParams_0 constant* entryPointParams_0;\n",
        "};\n",
        "[[vertex]] vs_main_Result_0 vs_main(",
        "vertexInput_0 _S19 [[stage_in]], ",
        "NgpuBindlessResources_default_0 constant* gNgpu_1 [[buffer(0)]])\n",
        "{\n",
        "    KernelContext_0 kernelContext_5;\n",
        "    (&kernelContext_5)->gNgpu_0 = gNgpu_1;\n",
        "    return _S19;\n",
        "}\n",
    );

    let out = patch_vertex_msl_entry_point_params(msl);

    assert!(
        out.contains("EntryPointParams_0 constant* _ngpu_ep [[buffer(1)]])"),
        "[[buffer(1)]] parameter must be injected into the entry-point signature"
    );
    assert!(
        out.contains("(&kernelContext_5)->entryPointParams_0 = _ngpu_ep;"),
        "entryPointParams_0 field must be wired to _ngpu_ep in the entry-point body"
    );
    assert!(
        out.contains("[[buffer(0)]]"),
        "[[buffer(0)]] binding must remain after the patch"
    );
}

#[test]
fn vertex_ep_params_noop_when_already_correct() {
    let msl = concat!(
        "struct EntryPointParams_0 { uint _bw0_0; };\n",
        "[[vertex]] vs_main_Result_0 vs_main(",
        "vertexInput_0 _S19 [[stage_in]], ",
        "NgpuBindlessResources_default_0 constant* gNgpu_1 [[buffer(0)]], ",
        "EntryPointParams_0 constant* _ngpu_ep [[buffer(1)]])\n",
        "{\n    return _S19;\n}\n",
    );

    let out = patch_vertex_msl_entry_point_params(msl);
    assert_eq!(
        out, msl,
        "MSL with correct [[buffer(1)]] must pass through unchanged"
    );
}

#[test]
fn vertex_ep_params_noop_when_no_entry_point_params() {
    let msl = concat!(
        "[[vertex]] vs_main_Result_0 vs_main(vertexInput_0 _S1 [[stage_in]])\n",
        "{\n    return _S1;\n}\n",
    );

    let out = patch_vertex_msl_entry_point_params(msl);
    assert_eq!(
        out, msl,
        "MSL without EntryPointParams_0 must pass through unchanged"
    );
}

/// Fragment stages already emit `[[buffer(1)]]`: no-op.
#[test]
fn vertex_ep_params_noop_for_correctly_bound_fragment_shader() {
    let msl = concat!(
        "struct EntryPointParams_0 { uint _bw0_0; };\n",
        "[[fragment]] pixelOutput_0 fs_main(",
        "pixelInput_0 _S11 [[stage_in]], ",
        "NgpuBindlessResources_default_0 constant* gNgpu_1 [[buffer(0)]], ",
        "EntryPointParams_0 constant* entryPointParams_1 [[buffer(1)]])\n",
        "{\n    return _S11;\n}\n",
    );

    let out = patch_vertex_msl_entry_point_params(msl);
    assert_eq!(
        out, msl,
        "Fragment shader with correct [[buffer(1)]] must pass through unchanged"
    );
}

/// Bug A: fix signature, member access, and struct copy.
#[test]
fn compute_ep_params_patched_when_missing_constant_ptr() {
    let msl = concat!(
        "struct EntryPointParams_0 { uint _bw0_0; };\n",
        "[[kernel]] void cs_main(\n",
        "    device uint* buf [[buffer(0)]],\n",
        "    EntryPointParams_0 epVar0)\n",
        "{\n",
        "    uint v = epVar0._bw0_0;\n",
        "    uint w = epVar0._bw0_0;\n",
        "    KernelContext_0 kc2 = epVar0;\n",
        "}\n",
    );

    let out = patch_compute_msl_entry_point_params(msl);

    assert!(
        out.contains("EntryPointParams_0 constant* epVar0 [[buffer(1)]])"),
        "entry-point parameter must be fixed to `constant* epVar0 [[buffer(1)]]`"
    );
    assert!(
        out.contains("epVar0->_bw0_0"),
        "member access must be rewritten from . to ->"
    );
    assert!(
        out.contains("= *epVar0;"),
        "struct-copy assignment must be rewritten to dereference the pointer"
    );
}

#[test]
fn compute_ep_params_noop_when_already_correct() {
    let msl = concat!(
        "struct EntryPointParams_0 { uint _bw0_0; };\n",
        "[[kernel]] void cs_main(\n",
        "    device uint* buf [[buffer(0)]],\n",
        "    EntryPointParams_0 constant* epVar0 [[buffer(1)]])\n",
        "{\n}\n",
    );

    let out = patch_compute_msl_entry_point_params(msl);
    assert_eq!(
        out, msl,
        "MSL with correct constant* must pass through unchanged"
    );
}

#[test]
fn compute_ep_params_noop_when_absent() {
    let msl = concat!(
        "[[kernel]] void cs_main(device uint* buf [[buffer(0)]])\n",
        "{\n    buf[0] = 42;\n}\n",
    );

    let out = patch_compute_msl_entry_point_params(msl);
    assert_eq!(
        out, msl,
        "MSL without EntryPointParams_0 must pass through unchanged"
    );
}

/// Pattern 1a: explicit `thread` copy becomes a reference.
#[test]
fn threadgroup_copies_explicit_thread_patched() {
    let msl = concat!(
        "[[kernel]] void cs_main()\n",
        "{\n",
        "    thread array<uint, int(64)> scratch = *kernelContext_0->shared_data;\n",
        "    scratch[0] = 1;\n",
        "}\n",
    );

    let out = patch_msl_threadgroup_copies(msl);

    assert!(
        out.contains("threadgroup array<uint, int(64)>& scratch"),
        "explicit thread copy must become a threadgroup reference"
    );
    assert!(
        !out.contains("thread array<uint"),
        "thread address space must be replaced by threadgroup"
    );
}

/// Pattern 1b: implicit `thread` copy becomes a reference.
#[test]
fn threadgroup_copies_implicit_thread_patched() {
    let msl = concat!(
        "[[kernel]] void cs_main()\n",
        "{\n",
        "    array<uint, int(64)> scratch = *kernelContext_0->shared_data;\n",
        "    scratch[0] = 1;\n",
        "}\n",
    );

    let out = patch_msl_threadgroup_copies(msl);

    assert!(
        out.contains("threadgroup array<uint, int(64)>& scratch"),
        "implicit thread copy must become a threadgroup reference"
    );
}

/// Pattern 2: secondary copy of a fixed variable is also patched.
#[test]
fn threadgroup_copies_secondary_copy_also_patched() {
    let msl = concat!(
        "[[kernel]] void cs_main()\n",
        "{\n",
        "    thread array<uint, int(64)> scratch = *kernelContext_0->shared_data;\n",
        "    thread array<uint, int(64)> local = scratch;\n",
        "    local[0] = 1;\n",
        "}\n",
    );

    let out = patch_msl_threadgroup_copies(msl);

    assert!(
        out.contains("threadgroup array<uint, int(64)>& scratch"),
        "pattern-1 variable must become a threadgroup reference"
    );
    assert!(
        out.contains("threadgroup array<uint, int(64)>& local"),
        "pattern-2 copy of a tg-ref variable must also become a threadgroup reference"
    );
    assert!(
        !out.contains("thread array<uint"),
        "no thread array copies must remain after patching"
    );
}

#[test]
fn threadgroup_copies_noop_when_no_kernelcontext_copy() {
    let msl = concat!(
        "[[kernel]] void cs_main()\n",
        "{\n",
        "    thread uint x = 0;\n",
        "    x = 1;\n",
        "}\n",
    );

    let out = patch_msl_threadgroup_copies(msl);
    assert_eq!(
        out, msl,
        "MSL without kernelContext copies must pass through unchanged"
    );
}

/// Both bugs present: one call fixes both.
#[test]
fn patch_compute_msl_fixes_both_bugs() {
    let msl = concat!(
        "struct EntryPointParams_0 { uint _bw0_0; };\n",
        "[[kernel]] void cs_main(\n",
        "    device uint* buf [[buffer(0)]],\n",
        "    EntryPointParams_0 epVar0)\n",
        "{\n",
        "    thread array<uint, int(32)> scratch = *kernelContext_0->shared_data;\n",
        "    buf[0] = epVar0._bw0_0 + scratch[0];\n",
        "}\n",
    );

    let out = patch_compute_msl(msl);

    assert!(
        out.contains("EntryPointParams_0 constant* epVar0 [[buffer(1)]])"),
        "Bug A: entry-point parameter must be fixed to constant*"
    );
    assert!(
        out.contains("epVar0->_bw0_0"),
        "Bug A: member access must be rewritten to ->"
    );

    assert!(
        out.contains("threadgroup array<uint, int(32)>& scratch"),
        "Bug B: thread array copy must become a threadgroup reference"
    );
}

#[test]
fn patch_compute_msl_noop_when_clean() {
    let msl = concat!(
        "[[kernel]] void cs_main(device uint* buf [[buffer(0)]])\n",
        "{\n",
        "    buf[0] = 42;\n",
        "}\n",
    );

    let out = patch_compute_msl(msl);
    assert_eq!(
        out, msl,
        "clean MSL must pass through the orchestrator unchanged"
    );
}
