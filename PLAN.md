# ash → vulkane::raw 移行計画

前提: ビルド・clippy は未実行（指示 1-13）。P0 の項目 1〜6 は vulkane 0.49.1 の生成バインディングと検証クレートで確認済み。項目 7 は `build.rs` の debug ビルド 72 秒のみ計測。

## 1. 調査結果（事実）

### vulkane 0.49.1

- リポジトリ: `ThinkersJournal/vulkane`。旧表記 `ciresnave/vulkane` は同一プロジェクトの移管。
- `vk.xml` はクレートに同梱。ネットワーク不要。
- エントリ: `VulkanLibrary::new()` → `load_entry()` → `load_instance(instance)` → `load_device(instance, device)`。3 つの `load_*` は `unsafe`。
- 関数: `Option<fn>` フィールド。`VkResultExt::into_result()` が `VkResult` を `Result<(), VkResult>` に変換（`SUCCESS` のみ `Ok`）。
- `raw` に存在しないもの: ビルダー、拡張ローダー（`khr::*` / `ext::*`）、`Handle` トレイト、ハンドルの newtype。
- `raw::pnext::PNextChainable` が存在する。`pNext` を持つ構造体に `STRUCTURE_TYPE` 定数と `new_pnext()`（`sType` 設定＋残り 0 初期化）を提供。チェーン連結 API は無く、`pNext` の寿命は呼び出し側の責任。
- `safe` 層は対象外（`raw` のみ使用）。

### P0 項目 1〜6 の結果

| # | 項目 | 結果 |
|---|---|---|
| 1 | フラグ表現 | `VkBufferUsageFlagBits = VkBufferUsageFlags = u32`。定数は `BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 1 << 5`（モジュール直下）。64bit 系は `VkAccessFlags2` / `VkPipelineStageFlags2 = u64`、定数名は `ACCESS_2_*` / `PIPELINE_STAGE_2_*`。型の取り違えをコンパイラが検出しない |
| 2 | 列挙子命名 | 列挙型: `VkFormat::FORMAT_*`、`VkImageLayout::IMAGE_LAYOUT_*`、`VkStructureType::STRUCTURE_TYPE_*`、`VkResult::SUCCESS` / `ERROR_*`。フラグ定数: `Vk` と型名接頭辞を除いた名前（`IMAGE_USAGE_SAMPLED_BIT`）。列挙型は `#[repr(i32)]` の Rust enum で `from_raw(i32) -> Option<Self>` を持つ。拡張名は `&str` 定数 |
| 3 | `Default` | 構造体に `impl Default`（1,943 件）。全フィールド `mem::zeroed()`、`pNext` のみ null。`sType` は未設定（0） |
| 4 | 拡張コマンド | Device テーブル（648）: 加速構造、RT パイプライン、mesh、`vkMapMemory2` / `vkUnmapMemory2`、fd 系、swapchain、debug_utils（名前付け・ラベル）。Instance テーブル（111）: `vkCreateDebugUtilsMessengerEXT`、`vkDestroySurfaceKHR`、surface 照会、プラットフォーム別 surface 作成。`vkMapMemory2KHR` は無い。`vkCreateSurfaceKHR` は存在しない |
| 5 | 寿命・トレイト | `VulkanLibrary`: Send + Sync、Clone 不可（`Arc` で共有）。3 テーブル: Send + Sync、Clone 不可。ディスパッチ可能ハンドル（`*mut c_void`）: Send/Sync 不可、Clone 可。非ディスパッチ可能ハンドル: `u64` エイリアス（`VkBuffer` と `VkImage` が同一型） |
| 6 | 1.3/1.4 コア | Device テーブルに存在: `vkCmdPipelineBarrier2`、`vkQueueSubmit2`、`vkCmdBeginRendering`、`vkCmdEndRendering`、`vkCmdWaitEvents2`、`vkCmdWriteTimestamp2`、`vkCmdBlitImage2`、`vkCmdCopyBuffer2`、`vkCmdCopyBufferToImage2`、`vkCmdCopyImage2`、`vkCmdResolveImage2`、`vkCmdPushDescriptorSet`、`vkCmdBindIndexBuffer2`、`vkCmdPushConstants2`。KHR 別名（`*2KHR`、`*RenderingKHR`）は無い。全フィールドが `Option` で、非対応デバイスでは `None` |
| 7 | ビルド時間 | `build.rs` を含む debug ビルド 72 秒（`default-features = false` で検証クレートもビルド可）。許容 |

### ash 使用実態（本プロジェクト）

| 項目 | 数量 |
|---|---|
| ash / vk を使うファイル | 28 |
| `vk::` 参照 | 約 1,845 |
| `::default()` ビルダー | 328 |
| `push_next` | 43 |
| フラグ定数 | 約 498 |
| `ash::Instance` / `ash::Device` / `ash::Entry` | 37 / 22 / 8 |
| 拡張ローダー | acceleration_structure 5、debug_utils 7、mesh_shader 2、ray_tracing_pipeline 2、map_memory2 2、external_memory_fd 1、external_semaphore_fd 1 |
| ash のコマンド呼び出し | 異なるメソッド 113 種、延べ約 414 回 |
| `::NAME` 定数 | 21 |
| `as_raw` / `from_raw` | 10 |
| `ash::prelude::VkResult` | 8 |

- 最大の影響ファイル: `texture.rs`、`surface.rs`、`types.rs`、`compute/recorder.rs`、`device.rs`、`accel.rs`。
- `Cargo.toml`: `vulkan = ["dep:ash", ...]`。
- `edition = "2024"`: `unsafe_op_in_unsafe_fn` が有効。

## 2. 方針

1. 一括移行。`types.rs` 等の構造体フィールドに ash 型があるため、ファイル単位の段階移行は不可。1 ブランチで codemod + 手修正。
2. 内部ファサード `src/backend/vulkan/sys/` を新設。使用中の機能のみ実装。`vulkane::raw::bindings` の再エクスポートも集約。
3. 型名は機械変換で `vk::X` → `VkX`。
4. `unsafe` ラッパー（ポインタ・寿命・fn ポインタ呼び出し・`unsafe impl Send/Sync`）に Safety 証明コメントを付与（指示 1-07）。
5. 列挙型の読み出しは `from_raw` 経由。ドライバ由来の未知値を Rust enum に直接流入させない（未定義動作の回避）。

## 3. フェーズ

### P0: スパイク — 完了（項目 1〜6）

- 残件: `device_info` 相当（Entry → Instance → Device 生成 → 破棄）を `sys` 経由で通す。P1 の最小実装と同時に実施。
- 結果の P1 への反映:
  - `vk_struct!` は存続。`PNextChainable::new_pnext()` を内部で使用。
  - ディスパッチ可能ハンドルの newtype を追加。
  - 必須コマンド検証をデバイス API バージョンで分岐。

### P1: ファサード `sys`

- `sys::Library`: `Arc<VulkanLibrary>` を保持。`Instance` / `Device` がクローンして寿命を保証（ash の `Entry` の役割）。
- `sys::Instance` / `sys::Device`: `Arc<Vk*DispatchTable>` と生ハンドルを保持。テーブルは Clone 不可のため `Arc` 共有。
- ハンドル newtype:
  - ディスパッチ可能ハンドル（`VkInstance`、`VkDevice`、`VkQueue`、`VkCommandBuffer`、`VkPhysicalDevice`）を `Send` / `Sync` の newtype で包む。`unsafe impl` に Safety 証明を付与。
  - 非ディスパッチ可能ハンドル（`u64`）は、使用中の型（Buffer / Image / ImageView / Sampler / Semaphore / Fence 等）を newtype 化し、取り違えをコンパイル時に防ぐ。
- フラグ: 使用中のフラグ種別ごとに newtype（`BufferUsage`、`ImageUsage`、`AccessFlags2`、`PipelineStageFlags2` 等）を定義。`BitOr` 実装。
- 列挙型: ドライバ由来の値は `from_raw` 経由。未知値は `Err` または `Unknown(i32)` で保持。
- コマンド取得: `required(fp, "vkName") -> Result<PFN>`。欠落時は `Err`（`expect` / `unwrap` 不使用）。
- 構築時検証: デバイス API バージョンに応じた必須集合を検証。1.3 未満は 1.3 コアコマンドを必須から外す。KHR 別名は使用しない。
- `vk_struct!`: `new_pnext()` で `sType` を設定。`chain!` ヘルパーが `pNext` を連結し、借用寿命を保持。
- ash 名を維持した薄いメソッドを、使用中の 113 種に限って提供（例: `device.cmd_pipeline_barrier2(cb, &info)`）。
- 拡張は `sys::ext::{AccelerationStructure, RayTracingPipeline, MeshShader, MapMemory2, ExternalMemoryFd, ExternalSemaphoreFd, DebugUtils}` に分割。テーブルの該当フィールドを束ねる。
  - `MapMemory2` は `vkMapMemory2` / `vkUnmapMemory2`（1.4 コア名）を使用。
  - `DebugUtils` は Instance テーブル（messenger）と Device テーブル（名前付け・ラベル）の両方を束ねる。
- surface 作成: プラットフォーム別関数（`vkCreateWin32SurfaceKHR` 等）を Instance テーブルから使用。
- `NAME` 定数: `&str` 定数を `CStr` に変換（`c"VK_KHR_..."` リテラルで置換）。
- 受け入れ基準: ファサード単体で `check` が通る。`device_info` 相当が `sys` 経由で通る。

### P2: codemod（スクリプトは `scripts/` に隔離）

- `vk::X` → `sys::X`（実体 `VkX`）。
- `ash::Instance` / `Device` / `Entry` → `sys::Instance` / `Device` / `Library`。
- `ash::prelude::VkResult` → `sys` の `Result`。
- `T::default().a(x).b(y)` → `vk_struct!(T { a: x, b: y })`。`push_next` は `chain!` に変換。
- フラグ定数: `vk::BufferUsageFlags::STORAGE_BUFFER` → `sys::BufferUsage::STORAGE_BUFFER`（P1 の newtype）。
- 列挙子: `vk::Format::R8G8B8A8_UNORM` → `VkFormat::FORMAT_R8G8B8A8_UNORM`（`Vk型名::接頭辞付きスペック名`）。
- `as_raw` / `from_raw` の 10 箇所は手動対応。
- 受け入れ基準: 残存 `ash::` が 0 件、`vk::` 未変換が 0 件（`git grep`）。

### P3: 手動修正（依存順）

1. `utils.rs`、`sparse.rs`、`sampler.rs`、`shader.rs`、`staging.rs`
2. `types.rs`（`LogicalDevice` のフィールド型、`ExternalImageOwner`、`PendingDeletion`）
3. `buffer.rs`、`texture.rs`、`pipeline.rs`、`render_target.rs`
4. `compute.rs`、`compute/*`、`accel.rs`、`rt_pipeline.rs`
5. `surface.rs`、`present_split.rs`、`frame_table.rs`、`pending_submit.rs`
6. `external.rs`、`debug_utils.rs`、`api_log.rs`、`device.rs`、`mod.rs`

### P4: 依存関係の切替え

- `Cargo.toml`: `ash` を削除。`vulkane = { version = "=0.49.1", default-features = false }` を追加。追加 feature なし。
- `vulkan = ["dep:vulkane", "graphics", "gpu"]`。
- `Cargo.lock` を更新。
- `CHANGELOG.md`、`slang/README.md`、`shaders/README.md` の ash 言及を修正。

### P5: 検証（ユーザー環境で実行）

- `cargo clippy --no-default-features -- -D warnings`
- `cargo clippy --features vulkan -- -D warnings`
- `cargo test --features vulkan`（lavapipe。CI の `NGPU_VALIDATION=all` と `NGPU_VALIDATION_FATAL=1` を維持）
- `cargo test --lib backend::mock`
- Windows の `cargo build --features vulkan` / `dx12` / 両方
- Metal / DX12 パスは vulkane に依存しないため影響なし。

## 4. リスク

| リスク | 影響 | 対策 |
|---|---|---|
| `raw` に便利層が少なく、手書き `unsafe` が増える | 高 | ファサードに集約。Safety コメント必須 |
| 拡張コマンドがテーブルに無い | 解消 | P0 で全拡張の存在を確認済み |
| Rust enum への未知値流入（未定義動作） | 高 | ドライバ由来の値は `from_raw` 経由または整数で保持 |
| フラグ・非ディスパッチ可能ハンドルが同一型で取り違え検出不可 | 中 | `sys` で newtype 化 |
| `sType` 漏れ、`pNext` の寿命 | 中 | `vk_struct!`（`new_pnext()`）で `sType` を強制。`chain!` が借用寿命を保持 |
| 1.3 未満デバイスで 1.3 コアが `None` | 中 | 構築時にデバイス API バージョン別で必須集合を検証 |
| 命名規則の想定違いによる codemod 破綻 | 低 | P0 で規則確定済み（上記項目 1・2） |
| vulkane の API 変更頻度（0.4 → 0.49） | 中 | `=0.49.1` で固定。更新は別 PR |
| `build.rs` のビルド時間増 | 低 | 72 秒（debug）。許容 |

# 最適化

## Q1: ロック（Mutex）の撤廃と「ロックフリー化」

Goldy の変更履歴（CHANGELOG.md）では、`device.inner.backend.lock()` のようにバックエンド全体を守る巨大な Mutex があり、競合と毒化（poisoning）が問題だった。

- ngpu でできる最適化:
	- Scheme による複雑な動的スケジューリングが消えたため、リソーステーブル（BindlessId の割り当て）を アトミック操作（AtomicU32 によるフリーリスト） に置き換え、コマンド記録（CommandEncoder）を完全にスレッドローカル（ロックなし）にできる。
	- マルチスレッドで複数の動画トラックや UI パスを並列エンコードする際の CPU 待ち時間をゼロにできる。

## Q2: Push Constants の「96 バイト制限」のさらなるスリム化

Goldy の履歴では Push Constants が 128 バイト → 96 バイトに縮小されたが、「自動カーネル融合やルーティング用の予約領域（64 バイト分）」が残っていた。

- ngpu でできる最適化:
	- 自動融合やテンソルレイアウトの仕組みが廃止されたため、Push Constants には「ユーザーが渡す BindlessId(u32) とパラメータだけ」を詰めればよい。
	- 多くの描画や Compute パスは 16〜32 バイト程度で収まる。全バックエンド（特に Push Constant 領域が狭い Vulkan 環境や Root Signature のコストがかかる DX12）で最も高速なレジスタ渡し経路に乗せられる。

## Q3: メモリアロケータの「動画・UI 特化チューニング」

汎用 GPU アロケータは「どんなサイズのバッファがいつ消えるか分からない」前提で汎用アルゴリズム（TLSF 等）を使う。ngpu の用途（contixion と Zexium）はアクセスパターンが明確。

- フレーム単位のリニアアロケータ（Bump Allocator）:
	- UI の頂点・インスタンスデータや毎フレーム変わる定数データは、フレーム終了時に一括リセットできる。ポインタ加算のみ（数ナノ秒）のリニアアロケータに一本化できる。
- 動画フレーム用の固定サイズ・リングプール:
	- 4K / 1080p といった決まった解像度のレンダーターゲットや中間バッファは、サイズごとの専用プール（バケット）で使い回し、VRAM の断片化を防ぐ。

## Q4: バリア（同期）のバッチ結合と最適配置

Goldy では Scheme が裏側で自動的にバリアを挿入していたが、ngpu ではコマンド記録時に明示的な状態遷移を行う。

- ngpu でできる最適化:
	- 1 回の CommandEncoder 内で発生する複数のリソースバリアを配列にまとめ、1 回の API コール（`vkCmdPipelineBarrier2` や DX12 Barrier）で一括発行する。
	- S3（MRT）や S5（MSAA）のように「パス終了時の StoreOp::Discard と resolve」をハードウェアのタイルメモリ（オンチップキャッシュ）内で完結させ、VRAM への往復帯域を削る。
