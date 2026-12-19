# ngpu

Slang ネイティブの Vulkan 1.4 / DX12 Enhanced Barriers / Metal Argument Buffers Tier 2 向けバインドレス GPU API。

- シェーダー: Slang → SPIR-V / DXIL / MSL
- 資源参照: `BindlessId(u32)` を Push Constants で受け渡し
- 公開 API: `ngpu::api` が唯一の入口（専門機能は `ngpu::api::{readback, video, slang, shader_cache, instrumentation, tracy}`、マクロのみクレートルート）
- 設計指針: [CONTRIBUTING.md](CONTRIBUTING.md)
- ロードマップ: [PLAN.md](PLAN.md)

## ライセンス

| 範囲 | ライセンス |
| --- | --- |
| [`Goldy` 由来のソースコード](https://github.com/koubaa/goldy) | [MIT](LICENSE.MIT) |
| [`ngpu` が変更・追加したソースコード](https://github.com/zexium-org/ngpu) | [MPL-2.0](LICENSE)
