# Metal Clippy 残件 設計判断

未ビルド・未実行（指示 1-13）。根拠は `clippy.log` と添付ソースの静的比較です。

## 1. 事実

- `clippy-mac` の失敗は 162 件で、すべて `src/backend/metal/` と `src/tracy.rs` にあります。
- 品質ゲートは `CONTRIBUTING.md` の pedantic・nursery・restriction 一式に `-D warnings` を付けた構成です。
- Vulkan の `#[allow(clippy::…)]` は 1 件（`vulkan/mod.rs:15` の `unnecessary_cast`）で、DX12 と Metal は 0 件です。
- Vulkan は `CheckedAt::at` / `CheckedSpan::span`（`src/checked.rs`）と `usize::try_from`（Vulkan/DX12 合計 40 箇所）で境界と変換を処理しています。Metal は `checked.rs` を未使用です。
- Vulkan の `Recorder::record_gpu_command` は 73 行で、コマンドごとのメソッドへ委譲します（`compute/recorder.rs`）。
- DX12 の `record_gpu_command` は 1057 行の単一 `match` です（`dx12/compute.rs:1081`）。DX12 はログ対象外で、この規模ではゲートを通らない見込みです。DX12 は分割の参照先になりません。
- `ci.yml` の clippy は `-D warnings` のみで、`CONTRIBUTING.md` の `-W` 群を実行しません。Metal の 162 件の蓄積はこれが原因です。

## 2. 方針

- Vulkan の実装を基準にします。DX12 の巨大 `match` と `cast.rs` は採用しません。
- Metal 固有の構造差は型で表現します。差は encoder オブジェクトのライフサイクルです。Vulkan と DX12 は単一のコマンドリストです。
- 共通ヘルパーは `crate::checked` に置きます。`dx12/cast.rs` 型のバックエンド別コピーは作りません。
- `#[allow]` と `#[expect]` は使いません。現存する `#[expect(clippy::too_many_arguments)]` は構造変更で除去します。

## 3. 判断

| # | 原因 | 件数 | 判断 |
|---|---|---|---|
| A | `EncoderGuard { compute: Option, blit: Option }` と `ensure_*!` マクロ | unwrap 10、expect 6、too_many_lines 766 行、引数 8/7 | 下記 3.1 |
| B | 添字・スライス・文字列スライス | 65 | `.at()` / `.span()` に統一（Vulkan 方式） |
| C | 数値キャスト | 約 30 | 下記 3.2 |
| D | `&BufferRef → &ResourceRef` の `transmute` | 6 | deref 変換で `unsafe` を削除 |
| E | `*mut u8 → *mut u32`（`frame_table.rs` 162・335 行付近） | 2 | `u32` 単位のオフセット計算 |
| F | その他の単発指摘 | 約 12 | 各指摘どおりにコード修正 |

### 3.1 A: encoder 状態を型にする

- `EncoderGuard` を `enum ActiveEncoder<'a> { None, Compute(&ComputeCommandEncoderRef), Blit(&BlitCommandEncoderRef) }` に置換します。`ensure_compute` は blit を終了させ、`open_blit` は compute を終了させるため、両者は同時に開きません。
- `ensure_compute()` は `&ComputeCommandEncoderRef` を直接返します。再取得が不要になり、`expect`（6 件）と `unwrap`（10 件）の根が消えます。
- `Drop` は現行どおり、アクティブな encoder に `end_encoding` を呼びます。Metal は未終了の encoder を dealloc 時に assert するため、この性質を維持します。
- `record_commands_to_buffer` を `CommandRecorder<'a>` 構造体に置換します。
  - ローカル状態（`current_pipeline`、`blit_touched_*`、`timer`、`last_push_bytes`、`belt_idx`、`tex_idx` 等）をフィールドにします。
  - マクロ 5 個をメソッドにします。
  - 12 引数がフィールドになり、引数過多も同時に解消します。
  - `record_gpu_command` は Vulkan と同じく、コマンドごとのメソッドへ委譲する 100 行未満の `match` にします。
- 残り 12 関数（115〜235 行）は、段階単位で命名した private 関数に分割します。

### 3.2 C: 変換の規則

| 変換先の性質 | 手段 |
|---|---|
| 添字・インデックス値（取り違えると別リソースを指す） | `try_from` と `Result` 伝播。飽和させません |
| 下流 API が検証する個数・サイズ | `sat_u32`（既存） |
| `u64 → usize`（`buffer.rs`、`compute.rs`、`frame_table.rs`） | `usize::try_from(x)?`（Vulkan/DX12 と同方式） |
| `f64 → u32`（`surface.rs` 8 件） | `sat_u32_from_f64` を `checked.rs` に追加。既存 `sat_u64_from_f64` と同形 |
| `f32 → u64`（`sampler.rs`） | `sat_u64_from_f64(f64::from(x))`（既存） |
| `u64 → f64`（`dispatch_timing.rs`） | `f64_from_u64`（既存） |

- `accel.rs:280` の `as_refs.len() - 1` は acceleration structure の配列インデックスです。飽和すると誤った構造を参照するため、`u32::try_from(..)?` にします。
- `device.rs` の `i64 → u64` は値の意味で分岐します。負値が「未取得」なら `u64::try_from(v).unwrap_or(0)` にします。

### 3.3 D・E の詳細

- D: `metal` crate の `BufferRef`・`TextureRef`・`AccelerationStructureRef` が `ResourceRef` を `ParentType` に持つなら、deref 変換だけで足ります。実装時に crate のソースで確認します。持たない型があれば、`ForeignTypeRef::from_ptr(r.as_ptr().cast())` と SAFETY 文書コメントで代替します。
- E: `contents().cast::<u32>()` の戻りに `row_u32_offset(row)` を `.add` します。`u8` を経由しないためアライメント警告が消えます。Vulkan（`frame_table.rs:623`）と DX12（`frame_table.rs:515`）も `u32` 単位の加算です。`&staging_data[0..n]` は `.span(..n)?` にします。

### 3.4 B の補足

- `shader.rs` の 32 件は、MSL 文字列パッチの `s[..=gt]` や `msl[si_end..]` のようなバイトオフセット切り出しです。`find` 由来のオフセットでも lint は止まらないため、`.span(..)?` で Result 化し、パッチ関数の戻りを `Result<String>` にします。
- `surface.rs` の `drawable_slots[slot]` 等 15 件は `.at(slot)?` にします。固定長配列にしても lint は消えず、スロット専用型は過剰設計です。

### 3.5 F の内訳

- `similar_names`: `shader.rs:473` の `stage` を `shader_stage` に改名します。
- `unused_mut`: `tracy.rs:33` のマクロから `mut` を除去します。
- `expect` on `Result`: `api_log.rs` のスレッド起動失敗と `context.rs` の `panic` は `Result` で伝播します。
- `field_reassign_with_default`（`accel.rs:270`）: 構造体更新構文に直します。
- `option_if_let_else`、重複 `match` 腕、`format!` の追記、`ptrs` 接尾辞のフィールド名、末尾 `;`、先頭共通の if ブロック: 各指摘どおり修正します。
- `residency.rs` の「`is_none` 確認後の `expect`」は、`match` か `get_or_insert_with` に再構成します。

## 4. 実施順（費用対効果）

1. A: 約 40 件。以降の分割の土台になります。
2. B: 65 件。機械的な置換です。
3. C・D・E: 約 40 件。`checked.rs` に関数 1 つを追加します。
4. F: 約 12 件。

## 5. 横断所見（Metal 範囲外）

- Vulkan の `#![allow(clippy::unnecessary_cast)]` は `allow_attributes` ゲート違反です。
- `checked.rs` の `to_int_unchecked` 使用 2 箇所には SAFETY 文書コメントがありません（指示 1-07）。
- `ci.yml` に `CONTRIBUTING.md` のゲートを追加すれば、再蓄積を防げます。
- DX12 は `too_many_lines` の観点で別途ログ取得が必要です。
