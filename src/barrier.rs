//! 明示的バリアの語彙。公開 API とバックエンドが共有する。

/// バリア側のアクセス方向。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// 読み取りのみ。
    Read,
    /// 書き込みを含む。
    Write,
}

/// バリア側のパイプライン種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// コンピュート。
    Compute,
    /// コピー。
    Transfer,
    /// レンダー。
    Render,
}

/// バリアの片側の使用状況。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Usage {
    /// アクセス方向。
    pub access: Access,
    /// パイプライン種別。
    pub stage: Stage,
}
