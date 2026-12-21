# ngpu

Slang ネイティブの Vulkan 1.4 / DX12 Enhanced Barriers / Metal Argument Buffers Tier 2 向けバインドレス GPU API。

contixion / Zexium の GPU 基盤として開発中。公開 API はまだ安定しておらず、破壊的変更があり得る。

- シェーダー: Slang → SPIR-V / DXIL / MSL
- 資源参照: `BindlessId(u32)` を Push Constants で受け渡し
- 同期: 明示的バリア、または宣言使用（`declare_uses`）から提出時にキューがバリアを導出
- 公開 API: `ngpu::api`（専門機能は `ngpu::api::{readback, video, slang, shader_cache, shaders, instrumentation, tracy}`、マクロのみクレートルート）
- エラー: `ngpu::api::Result<T>` / `ngpu::api::NgpuError`
- 設計指針: [CONTRIBUTING.md](CONTRIBUTING.md)
- ロードマップ: [PLAN.md](PLAN.md)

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

全 example は `examples` feature が必要。

```sh
cargo run --example triangle --features examples
cargo run --example compute_particles --features examples
cargo run --example game_of_life --features examples
cargo run --example textured_quad --features examples
cargo run --example solid_cube --features examples
cargo run --example depth_quads --features examples
cargo run --example ray_query --features examples
```

## ビルド時の Slang 取得

ビルドのたびに GitHub Releases の latest を確認し、新しい Slang があれば取得し直す。ダウンロードしたアーカイブは GitHub API が返す SHA-256 digest と照合する。キャッシュが最新かつ無傷なら再ダウンロードしない。

- 未認証だと GitHub API の rate limit に当たりやすいので、`GITHUB_TOKEN` か `GH_TOKEN` の設定を推奨
- ネットワークに届かず検証済みキャッシュもない場合はビルドが失敗する（意図的に Slang なしでビルドする場合のみ `NGPU_ALLOW_MISSING_SLANG=1`）
- latest 追従のため、再現性は保証されない。上流の破壊的変更で ngpu 側の変更なしにビルドが壊れることがある

## ライセンス

| 範囲 | ライセンス |
| --- | --- |
| [`Goldy` 由来のソースコード](https://github.com/koubaa/goldy) | [MIT](LICENSE.MIT) |
| [`ngpu` が変更・追加したソースコード](https://github.com/zexium-org/ngpu) | [MPL-2.0](LICENSE) |
