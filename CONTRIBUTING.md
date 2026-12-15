## 名称

- クレート名: `ngpu`
- `goldy`、`slangpu` の名称・用語は全廃（環境変数・ログ・シェーダープレフィックスも順次 `NGPU_*` へ統一）
- 廃止用語: `Scheme`、`Parcel`、`Ledger`、`Fondaco`、`Deposit`、`Claim`、`Petition`

## 目的

- UI クレート（9 パス Compute Shader UI）と動画編集ソフト（Zexium）の GPU 基盤
- Slang ネイティブ版 `wgpu`

## コアコンセプト

### 1. Slang ネイティブ `wgpu`

- 公開 API: `Instance` / `Adapter` / `Device` / `Queue` / `CommandEncoder` / `ComputePass` / `RenderPass` / `RayTracingPass`
- シェーダー: Slang から SPIR-V / DXIL / MSL を直接生成
- 禁止: `naga`、WGSL 変換
- 活用: ジェネリクス、モジュール、HLSL 資産、ハードウェアレイトレーシング（BLAS/TLAS・Ray Query・Ray Tracing Pipeline）

### 2. モダンネイティブ・完全バインドレス

- 対象: Vulkan 1.4 / DX12 Enhanced Barriers / Metal Argument Buffers Tier 2
- 非対象: Web、旧世代ハードウェア
- 廃止: `BindGroup`、レイアウトオブジェクト
- 資源参照: バインドレス ID（`BindlessId(u32)`）を Push Constants で直接渡す

### 3. 厳格・軽量コードベース

- 廃止済み: LLM 推論、テンソル、カーネル融合、CPU ディスパッチ、yield/petition
- 温存: `accel`、`rt_pipeline`（3D 表現・シャドウ・レイクエリ用途）
- 廃止対象: proc-macro `derive`（`gpu_struct!` へ置換）
- UI: 9 パス Compute Shader UI 向けの明示的コマンド記録・バリア制御（グラフ再構築なし）
- 動画: NV12 / YUV420P / P010 のネイティブ保持、Slang 側の色空間変換、非同期リングバッファ・リードバック

## 品質ゲート

```sh
cargo clippy --all-targets --all-features --workspace -- \
  -W clippy::all -W clippy::pedantic -W clippy::nursery -W clippy::cargo \
  -W clippy::unwrap_used -W clippy::expect_used -W clippy::panic \
  -W clippy::todo -W clippy::unimplemented -W clippy::allow_attributes \
  -W clippy::string_slice -W clippy::unreachable -W clippy::indexing_slicing \
  -D warnings
```

- 警告はコード修正で解消
- `#[allow]` 禁止
- `unsafe` 箇所: ドキュメントコメントで安全性の根拠を記述

## コーディング規則

- `pub` は必要最小限
- trait bound は必要最小限
- テストは `#[cfg(test)]` モジュールに隔離
- エラーは `Result` と `?` で伝播
- 借用（`&T`、`&str`、`&[T]`）を優先
- 不正状態は `enum` と Newtype で型表現（例: `BindlessId(u32)`）
- 意図は命名と型で表現
- 1 ファイル 500 行、1 関数 50 行を目安に分割・簡潔化
