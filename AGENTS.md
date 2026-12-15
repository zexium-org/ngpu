# AGENTS.md — ngpu 設計指針・実装計画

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

---

## 具体的な実装ロードマップ

### フェーズ 1: 大掃除とコンパイル基盤の確立（現在地）

#### 1-1. 不要資産の削除（即時実行可）

- 削除: `assets/goldy.png`、`clean.lua`、`export.lua`、`run_all_examples.sh`、`tree.txt`
- 削除: `tests/screenshots/`、`tests/scheme_screenshot_tests.rs`（`Cargo.toml` から `image` クレート依存を除去）
- 削除: `src/backend/cpu.rs` 等の残骸ファイル（モジュール宣言が外れているもの）

#### 1-2. `derive` クレート廃止と `macro_rules! gpu_struct!` 置換

- `src/slang/gpu_type.rs` に `macro_rules! gpu_struct!` と `GpuFieldKind` トレイト、`layout_check!` マクロを実装
- `examples/*.rs`（約 20 ファイル）の `#[goldy::gpu]` を `ngpu::gpu_struct! { ... }` へ一括置換
- ワークスペースおよび `Cargo.toml` から `derive`（`goldy_derive`）の依存を完全削除

#### 1-3. 名称変更とビルド・品質ゲート通過

- `Cargo.toml` のパッケージ名を `ngpu` に変更、`GoldyError` → `NgpuError` へリネーム
- `cargo check --all-targets` および上記品質ゲート（`cargo clippy`）を通過させ、ベースラインコミットを作成

---

### フェーズ 2: `wgpu` ライクな薄型公開 API 層の構築

既存の `backend::GpuBackend`（`GpuCommand` / `GraphCommand` / `RenderCommand`）を直接駆動する薄いフロントエンド層を `src/api/`（または `src/device.rs`, `src/encoder.rs`, `src/queue.rs`）に新規実装する。

#### 2-1. コアハンドルとリソース型

- **`Device`**（`Arc<RuntimeInner>` のラッパー）:
  - `create_buffer(&self, desc: &BufferDesc) -> Result<Buffer>`
  - `create_buffer_init(&self, desc: &BufferInitDesc) -> Result<Buffer>`
  - `create_texture(&self, desc: &TextureDesc) -> Result<Texture>`
  - `create_sampler(&self, desc: &SamplerDesc) -> Result<Sampler>`
  - `create_shader(&self, desc: &ShaderDesc) -> Result<ShaderModule>`
  - `create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> Result<ComputePipeline>`
  - `create_render_pipeline(&self, desc: &RenderPipelineDesc) -> Result<RenderPipeline>`
  - `create_command_encoder(&self, label: Option<&str>) -> CommandEncoder`
- **`Buffer` / `Texture` / `Sampler` / `AccelerationStructure`**:
  - `Arc` ベースの所有権管理。`Drop` 時にバックエンドの `destroy_*` を呼び出す。
  - `.bindless_id() -> BindlessId`（読み取り用 SRV / 書き込み用 UAV の取得メソッドを提供）

#### 2-2. 明示的コマンド記録

- **`CommandEncoder`**:
  - 内部に `Vec<GraphCommand>` を蓄積し、DAG 解析やハッシュ計算を一切行わず順番通りに記録する。
  - `begin_compute_pass(&mut self, label: Option<&str>) -> ComputePass<'_>`
  - `begin_render_pass(&mut self, desc: &RenderPassDesc) -> RenderPass<'_>`
  - `barrier(&mut self, barriers: &[ResourceBarrier])`（明示的な `GpuCommand::ResourceBarrier` 挿入）
  - `copy_buffer_to_buffer(...)`、`copy_buffer_to_texture(...)`、`copy_texture_to_buffer(...)`、`copy_texture_to_texture(...)`
  - `build_acceleration_structure(...)`
  - `finish(self) -> CommandBuffer`
- **`ComputePass<'a>`**:
  - `set_pipeline(&mut self, pipeline: &ComputePipeline)`
  - `set_push_constants(&mut self, words: &[u32])`（`BindlessId` や即時パラメータを直接渡す）
  - `dispatch_workgroups(&mut self, x: u32, y: u32, z: u32)`
  - `dispatch_workgroups_indirect(&mut self, buffer: &Buffer, offset: u64)`
- **`RenderPass<'a>`**:
  - `set_pipeline(&mut self, pipeline: &RenderPipeline)`
  - `set_push_constants(&mut self, words: &[u32])`
  - `set_vertex_buffer(&mut self, slot: u32, buffer: &Buffer, offset: u64)`
  - `set_index_buffer(&mut self, buffer: &Buffer, offset: u64, format: IndexFormat)`
  - `draw(&mut self, vertices: Range<u32>, instances: Range<u32>)`
  - `draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>)`

#### 2-3. 提出と同期（`Queue`）

- **`Queue`**:
  - `submit(&self, commands: impl IntoIterator<Item = CommandBuffer>) -> Result<SubmissionIndex>`（内部で `backend.submit_graph` を直接呼び出し）
  - `write_buffer(&self, buffer: &Buffer, offset: u64, data: &[u8]) -> Result<()>`
  - `write_texture(&self, texture: &Texture, data: &[u8], layout: TextureDataLayout) -> Result<()>`
  - `poll(&self, maintain: Maintain) -> Result<()>`

#### 2-4. 映像合成（Zexero）特化モジュール

- **`PlanarVideoFrame`（`src/video.rs`）**:
  - NV12 / YUV420P / P010 の Y・U・V（または Y・UV）プレーンを個別 `Texture` として束ね、バインドレス ID 配列を Slang へ渡すヘルパー。
  - `shaders/ngpu_std/color.slang` に BT.709 / BT.601 / BT.2020(PQ/HLG) → Linear RGB 変換関数を実装。
- **`ReadbackRing`（`src/readback.rs`）**:
  - トリプルバッファリングされたホスト可視リードバックバッファをローテーションし、エンコード書き出し時の GPU ストールをゼロにする。

---

### フェーズ 3: 旧 Fondaco 層の完全解体とサンプル移行

#### 3-1. サンプル・統合テストの書き換え

- `examples/*.rs`（`triangle`, `compute_particles`, `textured_quad`, `game_of_life`, `ray_query` 等）をすべて新 `Device` / `CommandEncoder` / `Queue` API へ書き換え、実機描画を確認。

#### 3-2. 旧層の一括削除

- 仮想マシン・グラフ解析: `scheme.rs`、`scheme_label.rs`、`parcel.rs`、`exchange.rs`、`frame_orchestrator.rs`、`task_graph/`
- 過剰なプール・仮想メモリ: `allocation_policy.rs`、`deposit_pool.rs`、`host_claim.rs`、`host_read_pool.rs`、`retained_pool.rs`、`swapchain_pool.rs`、`transient_pool.rs`、`vram_allocator.rs`、`temporary.rs`、`buffer_alloc_tests.rs`、`heap_tests.rs`
- `src/backend/mod.rs` から `SubmitSync` のグラフ解析依存（`task_graph::BarrierSet` 等）を切り離し、単純な `ResourceBarrier` 構造体へ置換。

#### 3-3. 最終検証

- 全サンプル起動確認・品質ゲート（厳格 `cargo clippy`）通過・`tokei` による行数スリム化確認。
