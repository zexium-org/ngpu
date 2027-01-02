# ngpu

Slang-native bindless GPU API for Vulkan 1.4, DX12 Enhanced Barriers, and Metal Argument Buffers Tier 2.

GPU foundation for contixion / Zexium, under development. The public API is not yet stable; breaking changes are possible.

- Shaders: Slang to SPIR-V / DXIL / MSL
- Resources: branded `BindlessId<'d, C, A>` (no raw slot number is exposed), bound via `set_bindings` or as a typed `PushWord` in push constants
- Synchronization: explicit barriers, or declared uses (`declare_uses`) from which the queue derives barriers at submit
- Public API: `ngpu::api` — every public type has exactly one canonical path, one level below `api`, grouped by purpose: `ngpu::api::{device, resource, encoder, pipeline, shader, accel, surface, pool, reflection, error, signal}`, plus specialized functionality under `ngpu::api::{readback, video, shader_cache, shaders, instrumentation, tracy}`. Nothing is re-exported flat at `ngpu::api::...`; capability tokens live with the feature they unlock and Slang GPU-layout/reflection types are under `reflection` (the `brand` and `slang` modules are crate-internal); macros only at the crate root
- Errors: `ngpu::api::error::Result<T>` / `ngpu::api::error::NgpuError`
- Design: [CONTRIBUTING.md](CONTRIBUTING.md)
- Roadmap: [PLAN.md](PLAN.md)

## Quick Start

```rust
use ngpu::api::device::{Device, Instance, AdapterRequestDesc, RuntimeDesc};

fn main() -> ngpu::api::error::Result<()> {
    let instance = Instance::new()?;
    let adapter = instance.request_adapter(&AdapterRequestDesc::default())?;
    let runtime = adapter.request_runtime(&RuntimeDesc::default())?;
    Device::with(runtime, |device, queue| {
        let _ = (device, queue);
    })?;
    Ok(())
}
```

## Examples

All examples require the `examples` feature.

```sh
cargo run --example triangle --features examples
cargo run --example compute_particles --features examples
cargo run --example game_of_life --features examples
cargo run --example textured_quad --features examples
cargo run --example solid_cube --features examples
cargo run --example depth_quads --features examples
cargo run --example ray_query --features examples
```

## Slang at build time

Every build checks the latest GitHub release and refetches Slang if a newer one exists; archives are verified against the SHA-256 digest from the GitHub API. A current, intact cache is not redownloaded.

- Set `GITHUB_TOKEN` or `GH_TOKEN` to avoid unauthenticated GitHub API rate limits.
- With no network and no verified cache, the build fails (`NGPU_ALLOW_MISSING_SLANG=1` only for builds intentionally without Slang).
- Tracking latest means no reproducibility guarantee: an upstream breaking change can break the build without an ngpu change.

## Testing

One test is skipped on the Apple Paravirtual device used by hosted macOS CI: `generated_levels_match_box_filter` in `tests/mipmap.rs`. That device does not land shader texture accesses reliably — a raw-Metal control with no ngpu code (direct binding, CPU-uploaded texel read back through a shader) failed 32/32, while CPU upload + blit readback and buffer-writing kernels passed 32/32. Mipmap generation is shader texture access, so it cannot be judged on that device. The test still runs on real hardware; a green macOS CI run therefore does not cover mipmap generation.

## License

| Scope | License |
| --- | --- |
| [Source derived from `Goldy`](https://github.com/koubaa/goldy) | [MIT](LICENSE.MIT) |
| [Source changed or added by `ngpu`](https://github.com/zexium-org/ngpu) | [MPL-2.0](LICENSE) |
