# 最適化

## Q1: ロック（Mutex）の撤廃と「ロックフリー化」

Goldy の変更履歴（CHANGELOG.md）では、`device.inner.backend.lock()` のようにバックエンド全体を守る巨大な Mutex があり、競合と毒化（poisoning）が問題だった。

- ngpu でできる最適化:
	- Scheme による複雑な動的スケジューリングが消えたため、リソーステーブル（BindlessId の割り当て）を アトミック操作（AtomicU32 によるフリーリスト） に置き換え、コマンド記録（CommandEncoder）を完全にスレッドローカル（ロックなし）にできる。
	- マルチスレッドで複数の動画トラックや UI パスを並列エンコードする際の CPU 待ち時間をゼロにできる。

### バックエンド Mutex 撤廃計画

#### 計測結果
- ロック箇所は 522。大半は `Arc<Mutex<Box<dyn GpuBackend>>>` 自体ではなく、バックエンド内部の `lock_unpoisoned()`（上位は metal/dx12/vulkan の compute・mod・types）。
- `GpuBackend` トレイトは 98 メソッドで、`&mut self` が 58、`&self` が 40。
- `VulkanBackend` は `state.contexts.read_unpoisoned()` など、すでに部分的に内部可変である。

#### 方針
- 設計は 1 つに固定する。トレイトを `&self` + `Send + Sync` にして、`Arc<dyn GpuBackend>` に置換する。
- 可変状態は、バックエンド内部の「リソース種別ごとの表」に閉じ込める。
- ホットパスは次の 3 種類で扱う。
  - ハンドル表: `RwLock<HashMap>` を、シャード化したスロット表（`Vec<RwLock<Slab>>`）に置き換える。
  - 描画コンテキストごとの状態: コンテキスト単位の `Mutex`（競合なし）を使う。
  - ID 払い出し: Phase 0 の `SlotAllocator`（実装済み）を使う。
- 完全なロックフリーは目標にしない。「共有単一ロック」の撤廃を目標にし、表ごとの短いロックは許容する。

#### 工数最小化のルール
1. 機械的変換を優先する。`&mut self` → `&self`、`lock_unpoisoned()` 呼び出しの除去は、正規表現置換で処理する。
2. 手作業は「状態構造体の再設計」に限る。
3. 各 Phase の終了時に `cargo check` を 1 回だけ実行し、エラーを一括で修正する。
   - 58 メソッドの署名変更は、コンパイラなしでは誤りやすい。
   - 重い処理を省略する指示は維持する。ただし、ここだけは `cargo check` を許可してほしい。
4. 各 Phase の出力は 1 つの diff とする。

#### Phase 一覧
| Phase | 内容 | 対象 | 規模 |
|---|---|---|---|
| 0 | `SlotAllocator` ロックフリー化 | shared.rs | 完了 |
| 1 | トレイト `&self` 化と `Arc<dyn GpuBackend>` 置換。Mock のみ内部可変化して検証 | mod.rs, mock.rs, runtime.rs, api/*, resource.rs（`lock_backend` 全撤去） | 約 90 箇所 |
| 2 | Vulkan の状態分割（devices / contexts / resources / descriptors / staging）、`ResourceRegistry` のシャード化 | vulkan/* | 約 100 箇所 |
| 3 | DX12 に同じ分割を適用（devices / contexts / resources、`ResourceRegistry` シャード化は適用済み。RTV/DSV スロットを `LogicalDevice` 単位の `Mutex` へ移設） | dx12/* | 約 100 箇所 |
| 4 | Metal に同じ分割を適用 | metal/* | 約 110 箇所 |
| 5 | `submission_worker`、`Owned::drop`、`Instance` の残存 `lock` 除去と、並行性テスト追加 | submission_worker.rs, context.rs, api/surface.rs | 約 40 箇所 |

#### リスクと対策
- **ロック順序によるデッドロック**: 表ごとのロックが入れ子になる。取得順序を固定し、ドキュメントコメントに記載する。
- **`Owned::drop` の再入**: Drop 経路で `destroy` が他の表のロックを要求する。破棄を遅延キュー（既存の `DeferredQueue`）経由に統一する。
- **ポイズン**: `parking_lot` の `Mutex` / `RwLock` に統一し、ポイズンを構造的に排除する（`lock_unpoisoned` の置換も兼ねる）。
- **Metal / DX12 の検証不能**: 現環境では実機がなく、`cargo check` も該当 OS 限定である。Phase 3、4 は型検査までの保証になる。

#### 推奨順序
Phase 1 → 2 → 5 → 3 → 4 の順で進める。Vulkan までで主目的（マルチスレッド並列エンコード）が達成できる。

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

### 実装状況（動画フレーム用サイズ別プール）

- 共有: `src/backend/slot_heaps.rs`（サイズクラス `ClassKey`、等分スロット、`2^n` 成長、空ブロック解放）。
- Vulkan: `vulkan/image_heap.rs`（`VkDeviceMemory` ブロック）。
- DX12: `dx12/texture_heap.rs`（`ID3D12Heap` ブロック + `CreatePlacedResource`）。対象は `texture::create`（レンダーターゲットの色テクスチャを含む）。MSAA 色と深度は委託リソースのまま。
- Metal: `metal/texture_class_heap.rs`（クラス別 `MTLHeap`）。収まらない場合は従来の primary / overflow ヒープへ退避。

## Q4: バリア（同期）のバッチ結合と最適配置

Goldy では Scheme が裏側で自動的にバリアを挿入していたが、ngpu ではコマンド記録時に明示的な状態遷移を行う。

- ngpu でできる最適化:
	- 1 回の CommandEncoder 内で発生する複数のリソースバリアを配列にまとめ、1 回の API コール（`vkCmdPipelineBarrier2` や DX12 Barrier）で一括発行する。
	- S3（MRT）や S5（MSAA）のように「パス終了時の StoreOp::Discard と resolve」をハードウェアのタイルメモリ（オンチップキャッシュ）内で完結させ、VRAM への往復帯域を削る。
