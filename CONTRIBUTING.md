# Contributing

## Naming

- Crate name: `ngpu`
- The `goldy` / `slangpu` names and terms are abolished (env vars, logs, and shader prefixes unified under `NGPU_*`)
- Abolished vocabulary: `Scheme`, `Parcel`, `Ledger`, `Fondaco`, `Deposit`, `Claim`, `Petition`

## Purpose

GPU foundation for a UI crate (9-pass compute-shader UI) and a video editor (Zexium): a Slang-native `wgpu`.

## Core concepts

### 1. Slang-native

- Public API: `Instance` / `Adapter` / `Device` / `Queue` / `CommandEncoder` / `ComputePass` / `RenderPass` / `RayTracingPass`
- Shaders: Slang directly to SPIR-V / DXIL / MSL; no `naga`, no WGSL conversion
- Use generics, modules, HLSL assets, and hardware ray tracing (BLAS/TLAS, ray query, RT pipeline)

### 2. Modern, fully bindless

- Targets: Vulkan 1.4 / DX12 Enhanced Barriers / Metal Argument Buffers Tier 2
- Non-targets: Web, older hardware
- No `BindGroup` or layout objects; resources are bindless IDs (`BindlessId(u32)`) passed in push constants

### 3. Strict, lean codebase

- Removed: LLM inference, tensors, kernel fusion, CPU dispatch, yield/petition
- Kept: `accel`, `rt_pipeline` (3D, shadows, ray query)
- To remove: proc-macro `derive` (replaced by `gpu_struct!`)
- UI: explicit command recording and barrier control for the 9-pass compute UI (no graph rebuild)
- Video: native NV12 / YUV420P / P010, Slang-side color conversion, async ring-buffer readback

## Quality gate

```sh
cargo clippy --all-targets --all-features --workspace -- \
  -W clippy::all -W clippy::pedantic -W clippy::nursery -W clippy::cargo \
  -W clippy::unwrap_used -W clippy::expect_used -W clippy::panic \
  -W clippy::todo -W clippy::unimplemented -W clippy::allow_attributes \
  -W clippy::string_slice -W clippy::unreachable -W clippy::indexing_slicing \
  -D warnings
```

- Fix warnings in code; `#[allow]` is banned
- `unsafe` sites document their safety argument

## Coding rules

- Minimal `pub` and trait bounds
- Tests isolated in `#[cfg(test)]` modules
- Propagate errors with `Result` and `?`; prefer borrows (`&T`, `&str`, `&[T]`)
- Model invalid states with `enum`s and newtypes (e.g. `BindlessId(u32)`); express intent in names and types
- Aim for at most 500 lines per file, 50 per function
- Every named constant cites its provenance in a comment: the spec clause,
  the queried device value it derives from, or the caller-supplied
  descriptor. A constant that can cite none of these is ungrounded
  hardcoding: derive it, take it from the caller, or remove the limit
  (see `REFACTOR_BASELINE.md`)
