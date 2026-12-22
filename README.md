# ngpu

Slang-native bindless GPU API for Vulkan 1.4, DX12 Enhanced Barriers, and Metal Argument Buffers Tier 2.

GPU foundation for contixion / Zexium, under development. The public API is not yet stable; breaking changes are possible.

- Shaders: Slang to SPIR-V / DXIL / MSL
- Resources: `BindlessId(u32)` passed via push constants
- Synchronization: explicit barriers, or declared uses (`declare_uses`) from which the queue derives barriers at submit
- Public API: `ngpu::api` (specialized functionality under `ngpu::api::{readback, video, slang, shader_cache, shaders, instrumentation, tracy}`; macros only at the crate root)
- Errors: `ngpu::api::Result<T>` / `ngpu::api::NgpuError`
- Design: [CONTRIBUTING.md](CONTRIBUTING.md)
- Roadmap: [PLAN.md](PLAN.md)

## Quick Start

```rust
use ngpu::api::{Device, Instance, RequestAdapterOptions, RuntimeDescriptor};

fn main() -> ngpu::api::Result<()> {
    let instance = Instance::new()?;
    let adapter = instance.request_adapter(&RequestAdapterOptions::default())?;
    let runtime = adapter.request_runtime(&RuntimeDescriptor::default())?;
    let (device, queue) = Device::new(runtime)?;
    let _ = (device, queue);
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

## License

| Scope | License |
| --- | --- |
| [Source derived from `Goldy`](https://github.com/koubaa/goldy) | [MIT](LICENSE.MIT) |
| [Source changed or added by `ngpu`](https://github.com/zexium-org/ngpu) | [MPL-2.0](LICENSE) |
