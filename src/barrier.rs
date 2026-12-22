//! 明示的バリアの語彙と使用状況トラッカー。公開 API とバックエンドが共有する。
//!
//! [`Usage`] は「方向（[`Access::READ`] / [`Access::WRITE`]）＋アクセス種別
//! （`SAMPLED` / `STORAGE` / `ATTACHMENT` / …）」と「パイプライン段
//! （[`Stage`]）」の組。種別を省略した旧来の書き方（`Access::Read` /
//! `Access::Write` と `Stage::Compute` / `Stage::Transfer` / `Stage::Render`）は
//! そのまま使え、[`Usage::resolved`] が資源種別と段から種別を補完する。
//! バックエンドは補完済みの種別ビットを見てレイアウト／アクセスを決めること。

use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;

bitflags::bitflags! {
    /// バリア側のアクセス。方向ビット（`READ` / `WRITE`）と種別ビットの組。
    ///
    /// 旧来の `Access::Read` / `Access::Write` は方向のみのエイリアスで、
    /// 種別は [`Usage::resolved`] で補完される。`Write` は読み書き両方を含む
    /// （旧 enum の「書き込みを含む」意味を保存）。
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct Access: u32 {
        /// 読み取り方向。
        const READ = 1 << 0;
        /// 書き込み方向。
        const WRITE = 1 << 1;
        /// サンプリング読み取り（テクスチャ）。
        const SAMPLED = 1 << 2;
        /// ストレージ（UAV / SSBO）アクセス。
        const STORAGE = 1 << 3;
        /// レンダーアタッチメント（カラー／深度）アクセス。
        const ATTACHMENT = 1 << 4;
        /// コピー元／コピー先アクセス。
        const COPY = 1 << 5;
        /// ユニフォーム（定数バッファ）読み取り。
        const UNIFORM = 1 << 6;
        /// 間接引数バッファ読み取り。
        const INDIRECT = 1 << 7;
        /// 頂点バッファ読み取り。
        const VERTEX_FETCH = 1 << 8;
        /// インデックスバッファ読み取り。
        const INDEX_FETCH = 1 << 9;

        /// 旧 API: 読み取りのみ（種別未指定）。
        const Read = Self::READ.bits();
        /// 旧 API: 書き込みを含む（種別未指定）。
        const Write = Self::READ.bits() | Self::WRITE.bits();

        /// 方向ビット。
        const DIRECTION = Self::READ.bits() | Self::WRITE.bits();
        /// 種別ビット全体。
        const KIND = Self::SAMPLED.bits()
            | Self::STORAGE.bits()
            | Self::ATTACHMENT.bits()
            | Self::COPY.bits()
            | Self::UNIFORM.bits()
            | Self::INDIRECT.bits()
            | Self::VERTEX_FETCH.bits()
            | Self::INDEX_FETCH.bits();
    }
}

bitflags::bitflags! {
    /// バリア側のパイプライン段。複数段の同時指定が可能。
    ///
    /// 旧来の `Stage::Compute` / `Stage::Transfer` / `Stage::Render` は
    /// 段の集合へのエイリアス。
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct Stage: u32 {
        /// コンピュートシェーダ。
        const COMPUTE = 1 << 0;
        /// コピー／転送。
        const TRANSFER = 1 << 1;
        /// 頂点シェーダ。
        const VERTEX = 1 << 2;
        /// フラグメントシェーダ。
        const FRAGMENT = 1 << 3;
        /// メッシュ（＋増幅）シェーダ。
        const MESH = 1 << 4;
        /// レイトレーシングシェーダ。
        const RAY_TRACING = 1 << 5;
        /// 間接引数の読み取り段。
        const INDIRECT = 1 << 6;
        /// 頂点／インデックス入力段。
        const VERTEX_INPUT = 1 << 7;
        /// カラー出力段。
        const COLOR_OUTPUT = 1 << 8;
        /// 深度ステンシル段。
        const DEPTH_STENCIL = 1 << 9;
        /// プレゼント段。
        const PRESENT = 1 << 10;
        /// 加速構造ビルド段。
        const ACCEL_BUILD = 1 << 11;

        /// 旧 API: コンピュート系（RT と間接引数を含む）。
        const Compute = Self::COMPUTE.bits() | Self::RAY_TRACING.bits() | Self::INDIRECT.bits();
        /// 旧 API: コピー。
        const Transfer = Self::TRANSFER.bits();
        /// 旧 API: レンダー系全段。
        const Render = Self::VERTEX.bits()
            | Self::FRAGMENT.bits()
            | Self::MESH.bits()
            | Self::VERTEX_INPUT.bits()
            | Self::COLOR_OUTPUT.bits()
            | Self::DEPTH_STENCIL.bits();

        /// シェーダ段全体。
        const SHADER = Self::COMPUTE.bits()
            | Self::VERTEX.bits()
            | Self::FRAGMENT.bits()
            | Self::MESH.bits()
            | Self::RAY_TRACING.bits();
    }
}

/// バリアの片側の使用状況。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Usage {
    /// アクセス方向と種別。
    pub access: Access,
    /// パイプライン段。
    pub stage: Stage,
}

impl Usage {
    /// コンピュートのストレージ書き込み。
    pub const COMPUTE_STORAGE_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::STORAGE),
        stage: Stage::COMPUTE,
    };
    /// コンピュートのストレージ読み取り。
    pub const COMPUTE_STORAGE_READ: Self = Self {
        access: Access::READ.union(Access::STORAGE),
        stage: Stage::COMPUTE,
    };
    /// コンピュートのサンプリング読み取り（テクスチャ）。
    pub const COMPUTE_SAMPLED_READ: Self = Self {
        access: Access::READ.union(Access::SAMPLED),
        stage: Stage::COMPUTE,
    };
    /// フラグメントのサンプリング読み取り（テクスチャ）。
    pub const FRAGMENT_SAMPLED_READ: Self = Self {
        access: Access::READ.union(Access::SAMPLED),
        stage: Stage::FRAGMENT,
    };
    /// フラグメントのストレージ書き込み。
    pub const FRAGMENT_STORAGE_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::STORAGE),
        stage: Stage::FRAGMENT,
    };
    /// 頂点シェーダのストレージ読み取り。
    pub const VERTEX_STORAGE_READ: Self = Self {
        access: Access::READ.union(Access::STORAGE),
        stage: Stage::VERTEX,
    };
    /// 間接引数バッファの読み取り。
    pub const INDIRECT_READ: Self = Self {
        access: Access::READ.union(Access::INDIRECT),
        stage: Stage::INDIRECT,
    };
    /// 頂点バッファの読み取り。
    pub const VERTEX_FETCH: Self = Self {
        access: Access::READ.union(Access::VERTEX_FETCH),
        stage: Stage::VERTEX_INPUT,
    };
    /// インデックスバッファの読み取り。
    pub const INDEX_FETCH: Self = Self {
        access: Access::READ.union(Access::INDEX_FETCH),
        stage: Stage::VERTEX_INPUT,
    };
    /// コピー元の読み取り。
    pub const COPY_READ: Self = Self {
        access: Access::READ.union(Access::COPY),
        stage: Stage::TRANSFER,
    };
    /// コピー先の書き込み。
    pub const COPY_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::COPY),
        stage: Stage::TRANSFER,
    };
    /// カラーアタッチメントへの書き込み。
    pub const COLOR_ATTACHMENT_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::ATTACHMENT),
        stage: Stage::COLOR_OUTPUT,
    };
    /// 深度アタッチメントへの書き込み（クリア、または深度書き込み有効な描画）。
    pub const DEPTH_ATTACHMENT_WRITE: Self = Self {
        access: Access::READ.union(Access::WRITE).union(Access::ATTACHMENT),
        stage: Stage::DEPTH_STENCIL,
    };
    /// 深度アタッチメントの読み取りのみ（ロード＋深度テスト、書き込みなし）。
    pub const DEPTH_ATTACHMENT_READ: Self = Self {
        access: Access::READ.union(Access::ATTACHMENT),
        stage: Stage::DEPTH_STENCIL,
    };
    /// プレゼント用の読み取り。
    pub const PRESENT_READ: Self = Self {
        access: Access::READ.union(Access::SAMPLED),
        stage: Stage::PRESENT,
    };

    /// 書き込みを含むか。
    #[must_use]
    pub const fn writes(self) -> bool {
        self.access.contains(Access::WRITE)
    }

    /// 種別ビット（方向を除くアクセス種別）。
    #[must_use]
    pub fn kind(self) -> Access {
        self.access & Access::KIND
    }

    /// 種別が未指定なら、資源種別と段から補完した使用状況を返す。
    ///
    /// 補完規則:
    /// - 転送段 → `COPY`、間接段 → `INDIRECT`、頂点入力段 → `VERTEX_FETCH | INDEX_FETCH`
    /// - テクスチャのアタッチメント段（カラー出力／深度）書き込み → `ATTACHMENT`
    /// - テクスチャのレンダー／プレゼント段読み取り → `SAMPLED`
    /// - テクスチャのコンピュート系読み取り → `SAMPLED | STORAGE`（どちらか不明なため両方）
    /// - シェーダ書き込み → `STORAGE`
    /// - バッファのシェーダ読み取り → `STORAGE | UNIFORM`（どちらか不明なため両方）
    ///
    /// 種別が指定済みならそのまま返す（冪等）。
    #[must_use]
    pub fn resolved(self, is_texture: bool) -> Self {
        if !self.kind().is_empty() {
            return self;
        }
        // 旧エイリアスは複数段の集合（Compute = COMPUTE | RAY_TRACING |
        // INDIRECT、Render は VERTEX_INPUT を含む）なので、else-if で
        // 最初の段だけ拾うと種別が落ちる（例: Write + Compute が
        // INDIRECT のみになり STORAGE が消える）。該当規則は全部和集合。
        let mut kind = Access::empty();
        if self.stage.contains(Stage::TRANSFER) {
            kind |= Access::COPY;
        }
        if !is_texture && self.stage.contains(Stage::INDIRECT) {
            kind |= Access::INDIRECT;
        }
        if !is_texture && self.stage.contains(Stage::VERTEX_INPUT) {
            kind |= Access::VERTEX_FETCH | Access::INDEX_FETCH;
        }
        if self.writes() {
            if is_texture
                && self
                    .stage
                    .intersects(Stage::COLOR_OUTPUT | Stage::DEPTH_STENCIL)
            {
                kind |= Access::ATTACHMENT;
            } else if self.stage.intersects(Stage::SHADER) {
                kind |= Access::STORAGE;
            }
        } else if is_texture {
            if self.stage.intersects(
                Stage::VERTEX
                    | Stage::FRAGMENT
                    | Stage::MESH
                    | Stage::COLOR_OUTPUT
                    | Stage::DEPTH_STENCIL
                    | Stage::PRESENT,
            ) {
                kind |= Access::SAMPLED;
            } else if self.stage.intersects(Stage::SHADER) {
                kind |= Access::SAMPLED | Access::STORAGE;
            }
        } else if self.stage.intersects(Stage::SHADER) {
            kind |= Access::STORAGE | Access::UNIFORM;
        }
        if kind.is_empty() {
            // 段から種別が決まらない場合の従来フォールバック。
            kind = if self.writes() {
                Access::STORAGE
            } else if is_texture {
                Access::SAMPLED
            } else {
                Access::STORAGE | Access::UNIFORM
            };
        }
        Self {
            access: self.access | kind,
            stage: self.stage,
        }
    }

    /// 2 つの使用状況の和集合（アクセスと段のビット和）。
    ///
    /// 種別が混ざる場合（例: `SAMPLED` 読み取りと `STORAGE` 書き込み）は
    /// 両方のビットを保持する。[`Self::validate`] を通らない組み合わせも
    /// あり得るが、内部の集約用であり、バックエンドは全ビットを見ること。
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            access: self.access | other.access,
            stage: self.stage | other.stage,
        }
    }

    /// 使用状況として妥当か検証する。
    ///
    /// 段が空、方向（`READ` / `WRITE`）が無い、`SAMPLED` と `WRITE` の
    /// 同時指定（サンプリングは読み取り専用）は不正。
    ///
    /// # Errors
    /// 不正な組み合わせの場合、その理由を返す。
    pub const fn validate(self) -> Result<(), &'static str> {
        if self.stage.is_empty() {
            return Err("usage stage must be non-empty");
        }
        if !self.access.intersects(Access::DIRECTION) {
            return Err("usage access must contain READ or WRITE");
        }
        if self.access.contains(Access::SAMPLED) && self.writes() {
            return Err("usage access must not combine SAMPLED with WRITE");
        }
        Ok(())
    }
}

/// バリア規約違反の種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarrierViolationKind {
    /// 同期前の書き込み（pending write）の後に、バリアなしで次の使用が来た。
    PendingWrite,
    /// 同期前の読み取り（pending read）の後に、バリアなしで書き込みが来た。
    PendingReadBlocksWrite,
    /// 同期済み使用と異なる使用が、どちらかが書き込みを含むのにバリアなしで来た。
    SyncedMismatch,
    /// バリアの `before` が直前の使用と一致しない
    /// （直前が書き込み、または `after` が書き込みの場合に要求される）。
    BarrierBeforeMismatch,
}

/// [`UsageTracker`] が検出したバリア規約違反。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarrierViolation<K> {
    /// 対象資源。
    pub resource: K,
    /// 違反の種別。
    pub kind: BarrierViolationKind,
    /// 期待された使用状況（直前の使用）。記録が無ければ `None`。
    pub expected: Option<Usage>,
    /// 実際に来た使用状況（バリア違反では `before`）。
    pub actual: Usage,
}

impl<K: fmt::Debug> fmt::Display for BarrierViolation<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "barrier violation on {:?}: {:?}, expected {:?}, got {:?}",
            self.resource, self.kind, self.expected, self.actual
        )
    }
}

impl<K: fmt::Debug> std::error::Error for BarrierViolation<K> {}

#[derive(Debug, Clone, Copy, Default)]
struct TrackedUse {
    /// バリア（または提出境界）で同期済みの使用。次に許される使用の基準。
    synced: Option<Usage>,
    /// 最後のバリア以降に行われた未同期の使用。
    pending: Option<Usage>,
}

/// 資源ごとの使用状況を追跡し、バリアの要否と妥当性を判定する。
///
/// 意味論:
/// - 未同期の書き込み（pending write）は次のあらゆる使用をブロックする。
/// - 未同期の読み取り（pending read）は次の書き込みをブロックする。
/// - 同期済み使用と異なる使用は、どちらかが書き込みを含む場合にブロックされる。
/// - 読み取り → 読み取りは（種別・段が違っても）常に許される。
/// - バリアの `before` は、直前の使用が書き込みの場合、または `after` が
///   書き込みの場合に限り、直前の使用と一致しなければならない。
///   読み取り → 読み取りのバリアは `before` の不一致を許す（冗長だが無害）。
#[derive(Debug, Clone)]
pub struct UsageTracker<K> {
    entries: HashMap<K, TrackedUse>,
}

impl<K> Default for UsageTracker<K> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }
}

impl<K: Eq + Hash + Clone> UsageTracker<K> {
    /// 空のトラッカーを作る。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 同期済み使用（記録が無ければ `None`）。
    #[cfg_attr(
        not(any(test, feature = "mock")),
        expect(dead_code, reason = "diagnostics, mock backend, and tests")
    )]
    #[must_use]
    pub fn synced_usage(&self, resource: &K) -> Option<Usage> {
        self.entries.get(resource).and_then(|entry| entry.synced)
    }

    /// 未同期使用（記録が無ければ `None`）。
    #[cfg_attr(
        not(any(test, feature = "mock")),
        expect(dead_code, reason = "diagnostics, mock backend, and tests")
    )]
    #[must_use]
    pub fn pending_usage(&self, resource: &K) -> Option<Usage> {
        self.entries.get(resource).and_then(|entry| entry.pending)
    }

    /// `usage` の使用がバリアなしで許されるか判定し、許されれば未同期使用として記録する。
    ///
    /// # Errors
    /// バリアが必要な遷移の場合、違反を返す（状態は変更しない）。
    pub fn check_use(&mut self, resource: K, usage: Usage) -> Result<(), BarrierViolation<K>> {
        let entry = self.entries.entry(resource.clone()).or_default();
        if let Some(pending) = entry.pending {
            if pending.writes() {
                return Err(BarrierViolation {
                    resource,
                    kind: BarrierViolationKind::PendingWrite,
                    expected: Some(pending),
                    actual: usage,
                });
            }
            if usage.writes() {
                return Err(BarrierViolation {
                    resource,
                    kind: BarrierViolationKind::PendingReadBlocksWrite,
                    expected: Some(pending),
                    actual: usage,
                });
            }
            entry.pending = Some(pending.union(usage));
            return Ok(());
        }
        if let Some(synced) = entry.synced
            && synced != usage
            && (synced.writes() || usage.writes())
        {
            return Err(BarrierViolation {
                resource,
                kind: BarrierViolationKind::SyncedMismatch,
                expected: Some(synced),
                actual: usage,
            });
        }
        entry.pending = Some(usage);
        Ok(())
    }

    /// 明示的バリア `before -> after` を判定し、同期済み使用を `after` に進める。
    ///
    /// バリア自体は記録済みで実行されるため、違反時も状態は `after` へ進める
    /// （呼び出し側がエラーとして扱うか、警告に留めるか決める）。
    ///
    /// # Errors
    /// `before` が直前の使用と一致すべき場面で一致しない場合、違反を返す。
    pub fn check_barrier(
        &mut self,
        resource: K,
        before: Usage,
        after: Usage,
    ) -> Result<(), BarrierViolation<K>> {
        let entry = self.entries.entry(resource.clone()).or_default();
        let previous = entry.pending.or(entry.synced);
        let outcome = match previous {
            Some(previous) if (previous.writes() || after.writes()) && before != previous => {
                Err(BarrierViolation {
                    resource,
                    kind: BarrierViolationKind::BarrierBeforeMismatch,
                    expected: Some(previous),
                    actual: before,
                })
            }
            _ => Ok(()),
        };
        entry.synced = Some(after);
        entry.pending = None;
        outcome
    }

    /// `usage` の使用前に必要なバリア `(before, after)` を返す。不要なら `None`。
    ///
    /// 状態は変更しない。返ったバリアを [`Self::check_barrier`] に通してから
    /// [`Self::check_use`] すると、必ず成功する。
    #[must_use]
    pub fn needed_barrier(&self, resource: &K, usage: Usage) -> Option<(Usage, Usage)> {
        let entry = self.entries.get(resource)?;
        if let Some(pending) = entry.pending {
            if pending.writes() || usage.writes() {
                return Some((pending, usage));
            }
            return None;
        }
        let synced = entry.synced?;
        if synced != usage && (synced.writes() || usage.writes()) {
            return Some((synced, usage));
        }
        None
    }

    /// 暗黙同期を伴う使用（コピー等）を記録する。
    ///
    /// 直前の使用は暗黙に同期されたものとして扱い、`usage` を同期済みかつ
    /// 未同期の使用にする（次の使用は通常の規則で判定される）。
    pub fn record_implicit_use(&mut self, resource: K, usage: Usage) {
        let entry = self.entries.entry(resource).or_default();
        entry.synced = Some(usage);
        entry.pending = Some(usage);
    }

    /// 提出境界: 未同期使用を同期済みへ繰り上げる。
    ///
    /// 同期済み使用は保持されるため、次の提出で書き込みと異なる使用が来れば
    /// バリアが必要になる。
    pub fn submit_boundary(&mut self) {
        for entry in self.entries.values_mut() {
            if let Some(pending) = entry.pending.take() {
                entry.synced = Some(pending);
            }
        }
    }

    /// 資源の記録を忘れる（ホスト書き込みや破棄の後など）。
    pub fn forget(&mut self, resource: &K) {
        self.entries.remove(resource);
    }

    /// 記録中の資源数（診断とテスト用）。
    #[cfg_attr(not(test), expect(dead_code, reason = "diagnostics and tests"))]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// 記録が空か（診断とテスト用）。
    #[expect(dead_code, reason = "diagnostics and tests; pairs with `len`")]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_tracker() -> UsageTracker<u64> {
        UsageTracker::new()
    }

    #[test]
    fn legacy_aliases_match_spec() {
        assert_eq!(Access::Read, Access::READ);
        assert_eq!(Access::Write, Access::READ | Access::WRITE);
        assert_eq!(
            Stage::Compute,
            Stage::COMPUTE | Stage::RAY_TRACING | Stage::INDIRECT
        );
        assert_eq!(Stage::Transfer, Stage::TRANSFER);
        assert_eq!(
            Stage::Render,
            Stage::VERTEX
                | Stage::FRAGMENT
                | Stage::MESH
                | Stage::VERTEX_INPUT
                | Stage::COLOR_OUTPUT
                | Stage::DEPTH_STENCIL
        );
    }

    #[test]
    fn resolved_fills_kind_when_unspecified() {
        let usage = |access, stage| Usage { access, stage };
        // 転送・間接・頂点入力。
        assert_eq!(
            usage(Access::Write, Stage::Transfer).resolved(false),
            Usage::COPY_WRITE
        );
        assert_eq!(
            usage(Access::Read, Stage::INDIRECT).resolved(false),
            Usage::INDIRECT_READ
        );
        assert_eq!(
            usage(Access::Read, Stage::VERTEX_INPUT)
                .resolved(false)
                .kind(),
            Access::VERTEX_FETCH | Access::INDEX_FETCH
        );
        // テクスチャ: レンダー書き込みはアタッチメント、読み取りはサンプリング。
        assert_eq!(
            usage(Access::Write, Stage::Render).resolved(true).kind(),
            Access::ATTACHMENT
        );
        assert_eq!(
            usage(Access::Read, Stage::Render).resolved(true).kind(),
            Access::SAMPLED
        );
        assert_eq!(
            usage(Access::Read, Stage::FRAGMENT).resolved(true),
            Usage::FRAGMENT_SAMPLED_READ
        );
        // テクスチャのコンピュート読み取りは両候補、書き込みはストレージ。
        assert_eq!(
            usage(Access::Read, Stage::COMPUTE).resolved(true).kind(),
            Access::SAMPLED | Access::STORAGE
        );
        assert_eq!(
            usage(Access::Write, Stage::COMPUTE).resolved(true),
            Usage::COMPUTE_STORAGE_WRITE
        );
        // バッファのシェーダ読み取りは両候補。
        assert_eq!(
            usage(Access::Read, Stage::COMPUTE).resolved(false).kind(),
            Access::STORAGE | Access::UNIFORM
        );
        // 旧 Stage::Compute は INDIRECT を含むが、STORAGE を落とさない。
        assert!(
            usage(Access::Write, Stage::Compute)
                .resolved(false)
                .kind()
                .contains(Access::STORAGE)
        );
        assert!(
            usage(Access::Write, Stage::Compute)
                .resolved(true)
                .kind()
                .contains(Access::STORAGE)
        );
        assert!(
            usage(Access::Read, Stage::Compute)
                .resolved(false)
                .kind()
                .contains(Access::STORAGE)
        );
        // 指定済みは不変で冪等。
        assert_eq!(
            Usage::COMPUTE_SAMPLED_READ.resolved(true),
            Usage::COMPUTE_SAMPLED_READ
        );
        let once = usage(Access::Read, Stage::Compute).resolved(true);
        assert_eq!(once.resolved(true), once);
    }

    #[test]
    fn validate_rejects_bad_usages() {
        assert!(Usage::COMPUTE_STORAGE_WRITE.validate().is_ok());
        assert!(Usage::PRESENT_READ.validate().is_ok());
        assert!(
            Usage {
                access: Access::READ,
                stage: Stage::empty()
            }
            .validate()
            .is_err()
        );
        assert!(
            Usage {
                access: Access::STORAGE,
                stage: Stage::COMPUTE
            }
            .validate()
            .is_err()
        );
        assert!(
            Usage {
                access: Access::READ | Access::WRITE | Access::SAMPLED,
                stage: Stage::COMPUTE
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn pending_write_blocks_any_next_use() {
        let mut tracker = new_tracker();
        tracker
            .check_use(1, Usage::COMPUTE_STORAGE_WRITE)
            .expect("first use");
        let violation = tracker
            .check_use(1, Usage::COMPUTE_STORAGE_READ)
            .expect_err("read after pending write needs barrier");
        assert_eq!(violation.kind, BarrierViolationKind::PendingWrite);
        assert_eq!(violation.expected, Some(Usage::COMPUTE_STORAGE_WRITE));
        assert_eq!(
            tracker.needed_barrier(&1, Usage::COMPUTE_STORAGE_READ),
            Some((Usage::COMPUTE_STORAGE_WRITE, Usage::COMPUTE_STORAGE_READ))
        );
        // バリアを挟めば読める。
        tracker
            .check_barrier(1, Usage::COMPUTE_STORAGE_WRITE, Usage::COMPUTE_STORAGE_READ)
            .expect("barrier");
        tracker
            .check_use(1, Usage::COMPUTE_STORAGE_READ)
            .expect("read after barrier");
    }

    #[test]
    fn pending_read_blocks_write_but_not_read() {
        let mut tracker = new_tracker();
        tracker
            .check_use(1, Usage::FRAGMENT_SAMPLED_READ)
            .expect("first read");
        // 読み取り → 読み取りは種別・段が違っても可。pending は和集合になる。
        tracker
            .check_use(1, Usage::COMPUTE_SAMPLED_READ)
            .expect("read after read");
        assert_eq!(
            tracker.pending_usage(&1),
            Some(Usage::FRAGMENT_SAMPLED_READ.union(Usage::COMPUTE_SAMPLED_READ))
        );
        assert_eq!(
            tracker.needed_barrier(&1, Usage::COMPUTE_SAMPLED_READ),
            None
        );
        let violation = tracker
            .check_use(1, Usage::COMPUTE_STORAGE_WRITE)
            .expect_err("write after pending read needs barrier");
        assert_eq!(violation.kind, BarrierViolationKind::PendingReadBlocksWrite);
    }

    #[test]
    fn synced_mismatch_blocks_only_when_either_writes() {
        let mut tracker = new_tracker();
        tracker
            .check_barrier(1, Usage::COPY_WRITE, Usage::FRAGMENT_SAMPLED_READ)
            .expect("initial barrier");
        // 同期済み読み取りと異なる読み取りは可。
        tracker
            .check_use(1, Usage::COMPUTE_SAMPLED_READ)
            .expect("read after synced read");
        tracker.submit_boundary();

        let mut tracker = new_tracker();
        tracker
            .check_barrier(1, Usage::COPY_WRITE, Usage::COMPUTE_STORAGE_WRITE)
            .expect("initial barrier");
        // 同期済み書き込みと同一使用は可、異なる使用は不可。
        assert_eq!(
            tracker.needed_barrier(&1, Usage::COMPUTE_STORAGE_WRITE),
            None
        );
        let violation = tracker
            .check_use(1, Usage::FRAGMENT_SAMPLED_READ)
            .expect_err("read differing from synced write needs barrier");
        assert_eq!(violation.kind, BarrierViolationKind::SyncedMismatch);

        let mut tracker = new_tracker();
        tracker
            .check_barrier(1, Usage::COPY_WRITE, Usage::FRAGMENT_SAMPLED_READ)
            .expect("initial barrier");
        let violation = tracker
            .check_use(1, Usage::COMPUTE_STORAGE_WRITE)
            .expect_err("write differing from synced read needs barrier");
        assert_eq!(violation.kind, BarrierViolationKind::SyncedMismatch);
    }

    #[test]
    fn barrier_before_must_equal_pending_only_when_writing() {
        // pending write: before 不一致は違反。ただし状態は after へ進む。
        let mut tracker = new_tracker();
        tracker
            .check_use(1, Usage::COMPUTE_STORAGE_WRITE)
            .expect("write");
        let violation = tracker
            .check_barrier(1, Usage::COPY_WRITE, Usage::FRAGMENT_SAMPLED_READ)
            .expect_err("before must equal pending write");
        assert_eq!(violation.kind, BarrierViolationKind::BarrierBeforeMismatch);
        assert_eq!(violation.expected, Some(Usage::COMPUTE_STORAGE_WRITE));
        assert_eq!(violation.actual, Usage::COPY_WRITE);
        assert_eq!(tracker.synced_usage(&1), Some(Usage::FRAGMENT_SAMPLED_READ));
        assert_eq!(tracker.pending_usage(&1), None);

        // pending read + after write: before 不一致は違反。
        let mut tracker = new_tracker();
        tracker
            .check_use(1, Usage::FRAGMENT_SAMPLED_READ)
            .expect("read");
        assert!(
            tracker
                .check_barrier(1, Usage::COMPUTE_SAMPLED_READ, Usage::COMPUTE_STORAGE_WRITE)
                .is_err()
        );

        // pending read + after read: before 不一致でも可。
        let mut tracker = new_tracker();
        tracker
            .check_use(1, Usage::FRAGMENT_SAMPLED_READ)
            .expect("read");
        tracker
            .check_barrier(1, Usage::COPY_READ, Usage::COMPUTE_SAMPLED_READ)
            .expect("read to read barrier tolerates before mismatch");
    }

    #[test]
    fn submit_boundary_and_forget() {
        let mut tracker = new_tracker();
        tracker
            .check_use(1, Usage::COMPUTE_STORAGE_WRITE)
            .expect("write");
        tracker.submit_boundary();
        assert_eq!(tracker.pending_usage(&1), None);
        assert_eq!(tracker.synced_usage(&1), Some(Usage::COMPUTE_STORAGE_WRITE));
        // 境界後も同期済み書き込みと異なる読み取りにはバリアが要る。
        assert_eq!(
            tracker.needed_barrier(&1, Usage::FRAGMENT_SAMPLED_READ),
            Some((Usage::COMPUTE_STORAGE_WRITE, Usage::FRAGMENT_SAMPLED_READ))
        );
        tracker.forget(&1);
        assert_eq!(tracker.synced_usage(&1), None);
        assert_eq!(
            tracker.needed_barrier(&1, Usage::FRAGMENT_SAMPLED_READ),
            None
        );
        tracker
            .check_use(1, Usage::FRAGMENT_SAMPLED_READ)
            .expect("use after forget");
    }

    #[test]
    fn needed_barrier_then_apply_always_succeeds() {
        let mut tracker = new_tracker();
        tracker.record_implicit_use(1, Usage::COPY_WRITE);
        let (before, after) = tracker
            .needed_barrier(&1, Usage::COMPUTE_STORAGE_READ)
            .expect("barrier needed after copy write");
        assert_eq!(before, Usage::COPY_WRITE);
        tracker
            .check_barrier(1, before, after)
            .expect("derived barrier");
        tracker
            .check_use(1, Usage::COMPUTE_STORAGE_READ)
            .expect("use after derived barrier");
    }
}
