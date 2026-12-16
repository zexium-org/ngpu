## 前提（コードで確認した事実）

- contixion の `present.rs` は次の 3 点だけを使います。
  - 非 sRGB 形式の優先
  - Fifo と Opaque
  - `Outdated | Lost` の再設定と `Occluded | Timeout` のスキップ
- contixion の描画は compute（`shader.wgsl`）です。
  - render pipeline は `present.wgsl` の全画面三角形 1 本だけで、`BlendState` は使いません。
  - 前回の「text atlas 用の合成」は、compute 内の自前合成で足ります。
  - ngpu には R8 の sampled テクスチャと `write_texture` の矩形更新が既にあります。
- 一方、NeoUtl は `BlendState` を使います（40 回超）。Zexium のエフェクト合成に必要です。
- 外部デバイス共有は不要です。ngpu の `Runtime` が単一デバイスになり、必要なのはデコーダ出力の取り込みです。
- egui 連携は計画から除外します。

## 工程

依存順に S1 から S6 です。各工程のバックエンド実装順は mock、Vulkan、DX12、Metal とし、テストは `tests/` と mock に隔離します。Metal は実機検証が別途必要です。

| 工程 | 内容 | 規模 |
|---|---|---|
| S1 | Surface 取り扱い | 小 |
| S2 | Blend 状態 | 中 |
| S3 | マルチターゲット | 大 |
| S4 | ミップ | 中 |
| S5 | MSAA | 大 |
| S6 | 外部テクスチャ共有 | 大 |

### S1 Surface 取り扱い（contixion 最優先）

状態: ngpu 側は実装済み。contixion の移植（`Presenter` と WGSL の Slang 化）は未実施。

- **型の追加**
  - `SurfaceError { Outdated, Lost, Timeout, Occluded }` を追加します。
  - `SurfaceFrame` に `suboptimal` を追加します。
  - `begin_frame` は `Result<SurfaceFrame>` とし、`NgpuError::Surface(SurfaceError)` で返します（エラー型を 1 種に統一）。
- **設定の追加（`SurfaceConfig`）**
  - `format_preference { Auto, NonSrgb, Srgb, Hdr }` を追加します。`Auto`（既定）は従来の選択です。未対応の指定は `Auto` へ戻ります。
    - Hdr は Vulkan のみ実装（`R16G16B16A16_SFLOAT` + 拡張 sRGB リニア）。DX12 と Metal は従来形式です。
  - `alpha_mode { Auto, Opaque, PreMultiplied }` を追加します。`Auto`（既定）は Opaque です。未対応の明示指定は作成エラーです（DX12 は PreMultiplied 非対応）。
- **取得 API**
  - `Surface::capabilities()` を追加します（形式、present mode、alpha mode の列挙）。
- **サイズ**
  - 幅または高さが 0 の `resize` はスワップチェーンを再作成せず、`begin_frame` が `Occluded` を返します（0 から 1 への切り上げは行いません）。
- **変更ファイル**
  - `src/types.rs`、`src/api/surface.rs`
  - `src/backend/{vulkan,dx12,metal}/surface.rs`、`src/backend/mod.rs`
- **確認結果**
  - `SurfaceFrame::texture()` は `Direct`（UAV 書き込み可）で、present 時にスワップチェーンへコピーされます。
  - contixion の compute 描画結果は、この経路で表示できます。
- **テスト**
  - mock で各 `SurfaceError` の伝播を検証します。
  - contixion の `Presenter` を ngpu で書き直した結果が既存挙動と一致することを確認します。
- **contixion の移植**
  - `present.wgsl` と `shader.wgsl` を Slang へ移植します。

### S2 Blend 状態

状態: 実装済み（mock、Vulkan、DX12、Metal）。`ColorWrites` は消費側（S3 の `ColorTargetState.write_mask`）で追加します。`shader_cache.rs` のキーは Slang バイトコード入力のみで blend に依存しないため変更しません。DX12 の `pso_cache.rs` キーに blend を含めます。実機検証は `tests/render_blend.rs` を GPU 環境で実行してください。

- **型**
  - `BlendFactor`、`BlendOp`、`BlendComponent`、`BlendState { color, alpha }`、`ColorWrites` を追加します。
  - プリセットは `ALPHA`、`PREMULTIPLIED`、`ADDITIVE` とします。
- **API**
  - `RenderPipelineDesc.blend: Option<BlendState>` を追加します。S3 で `targets` 配列へ拡張します。
- **置換する固定値**
  - Vulkan: `opaque_blend_attachment()`（3 箇所）
  - DX12: `ONE/ZERO` 固定（`pipeline.rs` の 3 箇所）
  - Metal: color attachment の `blendingEnabled`
- **キャッシュ**
  - `pso_cache.rs` と `shader_cache.rs` のキーに blend を含めます。
- **テスト**
  - 2 枚の半透明矩形を描画し、読み戻した画素値を CPU 計算と比較します（`tests/render_blend.rs`）。
- **除外**
  - dual-source blend（LCD サブピクセル文字）は対象外です。要件が出た時点で追加します。

### S3 マルチターゲット

状態: 実装済み（mock、Vulkan、DX12、Metal）。ビルドと実機検証は未実施です。色アタッチメントはバックエンドのテクスチャ表に置く sampled テクスチャで、`RenderTarget::texture(index)` が返します（`Result<Texture>`）。`StoreOp::Discard` は Vulkan と Metal のみ反映し、DX12 は無視します。mesh パイプラインは単一ターゲットのままです。

- **現状**
  - `RenderTarget` が色 1 枚と深度を所有します。
  - 結果の取り出しは `copy_render_target_to_texture` のみです。
- **API**
  - `RenderTargetDesc.color_formats: Vec<TextureFormat>`（上限 8）を追加します。
  - `RenderPassDesc` を `colors: &[ColorAttachment]` と `depth` へ分けます。
    - `ColorAttachment { target, index, load: LoadOp<Color>, store }`
  - `RenderPipelineDesc.targets: &[ColorTargetState { format, blend, write_mask }]` を追加します。
  - `TargetLoad` は `LoadOp<Color>` に置換します。これで描画ごとのクリア色が可能になります。
  - `RenderTarget::texture(index) -> Texture` を追加します。
    - 色 attachment をコピーなしで bindless の sampled として読めます。
    - エフェクトチェーンのコピーを削除できます。
- **バックエンド**
  - `create_render_target_with_depth` を `RenderTargetSpec` 引数へ変更します。
  - Vulkan は `begin_rendering` の attachment をループ化します。
  - DX12 は `OMSetRenderTargets(N)`、Metal は `colorAttachments[i]` を使います。
- **互換**
  - 既存呼び出しは `colors: &[single]` へ機械的に置換します。

### S4 ミップ（実装済み）

- **API**
  - `TextureDesc.mip_levels`（0 は全段を意味する自動指定）を追加します。
  - `TextureDataLayout.mip_level` を追加します。
  - `Texture::bindless_id` に `mip` を追加します。
    - sampled は全段、storage は段ごとです。
  - `CommandEncoder::generate_mipmaps(&Texture)` を追加します。
    - Slang の compute で縮小します（3 バックエンドで同一挙動）。
- **確認が必要な項目**
  - 現在 `.mip_levels(1)` が `texture.rs`、`render_target.rs`、`surface.rs` に固定されています。
  - `SamplerDesc` に LOD と mipmap フィルタは既にあります。
- **テスト**
  - 読み戻して 2×2 の平均値と一致することを確認します。

### S5 MSAA（実装済み）

- **対象**
  - render target のみです。MSAA テクスチャの直接サンプリングは対象外です。
- **API**
  - `RenderTargetDesc.sample_count`（1、2、4、8）と `RenderPipelineDesc.sample_count` を追加します。
  - パス終了時に、単一サンプルのテクスチャへ自動 resolve します。
  - `RuntimeCapabilities::supported_sample_counts(format)` を追加します。
- **バックエンド**
  - Vulkan は dynamic rendering の `resolve_image_view` を使います。
  - DX12 は `ResolveSubresource`、Metal は `multisampleResolve` を使います。
  - PSO キーに `sample_count` を含めます。
- **S3 の後に実施**
  - resolve 先が `RenderTarget::texture(i)` に一致します。

### S6 外部テクスチャ共有（Zexium 向け）

状態: 実装済み（mock、Vulkan、DX12、Metal）。ビルドと実機検証は一部のみです。`ExternalFence` は取り込み時にホストで値到達を待ちます（Vulkan は opaque fd の timeline semaphore、DX12 は共有 `ID3D12Fence`、Metal は `MTLSharedEvent`）。Vulkan は複数 fd の disjoint dma-buf に対応し、最後の plane の破棄時に外部キューへ release barrier を記録します。DX12 と Metal に release barrier はありません（共有 fence とハザード追跡が担います）。

- **目的**
  - デコーダ出力を、コピーなしで `PlanarVideoFrame` に取り込みます。
- **型**
  - `ExternalHandle` は次の 3 種です。
    - `DmaBuf { fds, modifier, planes }`（Linux）
    - `Win32Shared(HANDLE)`（Windows）
    - `IoSurface(ptr)`（macOS）
  - `ExternalFence` は同期用で、timeline semaphore と `ID3D12Fence` の共有ハンドルです。
- **API**
  - `Device::import_texture(&ExternalTextureDesc) -> Result<Texture>` を追加します。
  - `PlanarVideoFrame::from_external(...)` を追加します。
    - NV12 は 1 つの `VkImage` から plane view を 2 つ作り、R8 と Rg8 として bindless 登録します。
  - 能力は `RuntimeFeatures::EXTERNAL_TEXTURE` で検出します。
- **バックエンド**
  - Vulkan は `VK_KHR_external_memory_fd`、`VK_EXT_external_memory_dma_buf`、`VK_EXT_image_drm_format_modifier` を使います。
  - DX12 は `OpenSharedHandle` を使います。
  - Metal は IOSurface から `MTLTexture` を作ります。
- **所有権**
  - Vulkan は `VK_QUEUE_FAMILY_EXTERNAL` で取得・解放の barrier を記録します。
  - 取り込んだテクスチャは、寿命がデコーダ側のフレームバッファに従います。
  - `Texture` の `Owned` を外部所有フラグ付きに拡張し、解放しないようにします。
- **実施順**
  - Linux の dma-buf、Windows の共有ハンドル、Metal の順です。
  - Metal が最も検証コストが高く、macOS は NeoUtl 側でも将来対応の位置づけです。
- **unsafe**
  - fd と `HANDLE` の取り扱いは、所有権と寿命の根拠をドキュメントコメントに残します。

## 横断事項

- **WGSL の廃止**
  - ngpu は naga と WGSL を禁止しています。
  - contixion の `*.wgsl`（2 件）と、NeoUtl の `.wgsl`（4 件）を Slang へ移植します。
  - 並行作業として、S1 の直後に contixion を先行させます。
- **公開範囲**
  - 追加型は `ngpu::types` に置き、`pub` は必要最小限にします。
- **テスト**
  - 実 GPU テストは `tests/` に隔離し、本番バイナリへ入れません。
