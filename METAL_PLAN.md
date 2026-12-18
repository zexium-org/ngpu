# Metal Clippy 修正計画

## 1. 事実

- `clippy.log` の 497 件は、lint ではなく**コンパイルエラー**です。`metal` crate から `objc2-metal 0.3.2` への移行が途中で止まっています。
- `METAL_PLAN.md` が前提とする 162 件の lint 計画は、旧ログ向けです。コンパイル通過後にしか発生しないため、**後段**へ送ります。
- `mtl.rs`（56 行）は型エイリアスだけの shim です。呼び出し側は旧 `metal` crate のメソッド名（`new_buffer`、`set_width` 等）のままです。

## 2. 根本原因と件数

| # | 原因 | 件数 | 修正箇所 |
|---|---|---|---|
| R1 | `Retained<ProtocolObject<dyn MTLBuffer>>` 等が `Send`/`Sync` でない | 162（`cannot be sent` 81、`shared` 81） | `mtl.rs`、`types.rs` |
| R2 | 旧メソッド名（`no method named`）。142 種、306 箇所 | 306 | 全 Metal ファイル |
| R3 | trait 名の衝突（推定）。`types.rs:26` の `Buffer as MTLBuffer` が型名前空間で trait `MTLBuffer` を遮蔽し、trait メソッドが解決されません | R2 の一部 | `types.rs` ほか |
| R4 | API 形状の差（下表） | 約 29 | 個別 |
| R5 | `E0282` 型推論失敗（7 件） | 7 | 上流の修正後に自動解消（再確認のみ） |

R1 の型は 6 種で、`MTLCommandBuffer`（30）、`MTLTexture`・`MTLBuffer`・`MTLAccelerationStructure`（各 28）、`MTLHeap`・`MTLArgumentEncoder`（各 24）です。

## 3. 設計判断

### 3.1 R1: スレッド安全性を型で表現する

`mtl.rs` に 2 種のラッパーを追加します。各 `unsafe impl` に、1-07 に従う Lifetime とスレッド安全性のドキュメントコメントを付けます。

| 型 | 対象 | 実装 | 根拠 |
|---|---|---|---|
| `Shared<T>` | `Buffer`、`Texture`、`Heap`、`AccelerationStructure` | `Send` + `Sync` | Apple のドキュメント上、device と resource オブジェクトは複数スレッドから使用可能です |
| `Exclusive<T>` | `CommandBuffer`、`ArgumentEncoder` | `Send` のみ | encoder と command buffer は同時使用不可です。`Mutex<Exclusive<T>>` で `Sync` を得ます |

- `Deref<Target = T>` を実装し、呼び出し側の変更を最小化します。
- 型エイリアス `Buffer` 等は `Shared<Retained<…>>` に置換します。
- `LogicalDevice.argument_buffer`（`types.rs:741`）と `argument_encoder`（`types.rs:745`）が起点です。ここを直すと、`backend/mod.rs`、`shared.rs`、`submission_worker.rs`、`observer.rs` の連鎖エラーも解消します。

### 3.2 R3: 名前衝突の除去

`types.rs` の `Buffer as MTLBuffer` 等の別名 import（`Texture as MTLTexture`、`Device as MTLDevice` など）を廃止し、`mtl::Buffer` と修飾して使います。trait `MTLBuffer` を `mtl::*` から解決可能にします。

### 3.3 R2: メソッド名の機械置換

- コードモッドスクリプト 1 本（Python、正規表現）で、旧名から objc2 名への置換表（142 行）を適用します。
- 命名規則は次のとおりです。
  - setter は `set_foo` → `setFoo`。
  - `new_*` は selector 名に対応させ、`newBufferWithLength_options` のように `:` を `_` に置換します。
  - getter は `foo()` のままです。
- `unsafe` メソッドは、呼び出し箇所を `unsafe {}` で囲み、SAFETY コメントを付けます。
- 件数上位は `new_buffer`（15）、`contents`（10）、`new_texture`（8）、`storage_mode`／`set_storage_mode`（各 7）、`encoded_length`（7）です。この上位 15 種で全体の約 4 割を占めます。

### 3.4 R4: 個別修正

| 箇所 | 修正 |
|---|---|
| `device.rs:139` `MTLDevice::system_default` | `MTLCreateSystemDefaultDevice()` |
| `MTLDevice::all` | `MTLCopyAllDevices()` |
| `render_target.rs:85` `TextureDescriptor` 未定義 | `mtl::TextureDescriptorRef` を使用（`mtl.rs` に既存） |
| `compute.rs:558`、`1540`、`1546`（`MTLBuffer`／`MTLTexture` → `MTLResource` の型不一致） | `ProtocolObject::from_ref(&**buf)` の上位型変換。旧計画 D の `transmute` はこれで不要になります |
| `accel.rs:41`、`81`、`90`、`268`（`From`／`Into`） | `Retained::into_super()` |
| `accel.rs:281`（`transformationMatrix` 型不一致） | `MTLPackedFloat4x3` 型で構築 |
| `accel.rs:291`（`Default` 未実装） | 全フィールドを明示した構造体リテラル |
| `compute.rs:970`（`NSRange::new` が `usize` 要求） | `usize::try_from(x)?`（旧計画 C と同方式） |

## 4. 実施順

| 手順 | 内容 | 解消見込み |
|---|---|---|
| 1 | `mtl.rs` と `types.rs`（R1・R3） | 約 162 件と連鎖分 |
| 2 | R2 コードモッド（置換表 142 行） | 約 300 件 |
| 3 | R4 個別修正 | 約 29 件 |
| 4 | 再度 `cargo clippy` を実行し、R5 の残件を確認 | 7 件 |
| 5 | `METAL_PLAN.md` の A〜F（lint 162 件）を適用 | 別ログで計測 |

## 5. 制約と確認事項

- 指示 1-13 により、ビルドは実行しません。検証はユーザー側の `clippy.log` 再取得と `grep -c '^error'` で行います。
- 手順ごとに 1 回ログを取得してください。手順 1 の後に件数が大きく減るため、手順 2 のコードモッドは最新ログの `no method named` 一覧から生成します。
- objc2 の正確なメソッド名と `unsafe` 要否は、`objc2-metal-0.3.2` のソースで確認する必要があります。コードモッド生成前に `~/.cargo/registry` の該当ファイルを共有いただくか、`cargo doc` 出力をご用意ください。
