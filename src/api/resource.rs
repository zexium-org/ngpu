//! 参照カウント式 GPU 資源。最後の参照が落ちた時点でバックエンド資源を破棄する。

use super::Result;
use crate::backend::{BarrierResource, GpuBackend, SharedBackend, TextureExtent, TextureRegion};
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::runtime::RuntimeFeatures;
use crate::sync::RwLockExt;
use crate::types::{
    BufferFlags, BufferKind, ExternalTextureDesc, ResourceAccess, ResourceCategory, TextureFlags,
    TextureFormat, TextureKind,
};
use crate::use_stamp::{StampGuard, UseStamp};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock, RwLockReadGuard};

/// ランタイムの共有バックエンドを返す。
pub fn backend_of(runtime: &Runtime) -> &SharedBackend {
    &runtime.inner.backend
}

pub(super) fn check_same_runtime(expected: &Runtime, actual: &Runtime, what: &str) -> Result<()> {
    if Arc::ptr_eq(&expected.inner, &actual.inner) {
        Ok(())
    } else {
        Err(NgpuError::Validation(format!(
            "{what} was created on a different device"
        )))
    }
}

/// 資源参照用バインドレス ID。
///
/// 生のスロット番号だけでなく、資源の種別（[`ResourceCategory`]）、発行した
/// デバイス、サーフェス画像の場合はその有効期間（リースと世代）を保持する。
/// `set_bindings` は記録時にこれらを検証し、別デバイスの ID、シェーダの
/// スロット種別と合わない ID、present / resize / サーフェス破棄で失効した
/// サーフェス ID を検証エラーにする（[`CommandEncoder::finish`] で返る）。
/// 記録後に失効した場合も、提出時に再検証される。
///
/// [`CommandEncoder::finish`]: super::CommandEncoder::finish
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindlessId {
    /// バックエンドのバインドレススロット番号。種別ごとに独立した空間。
    index: u32,
    /// この ID が指す記述子の種別。
    category: ResourceCategory,
    /// 発行したデバイスの識別子（`Runtime::bindless_device_id`）。
    device: u64,
    /// 失効可能なリースのトークン。0 は失効しない資源。
    lease: u64,
    /// 発行時点のリース世代。失効で世代が進むため、スロットが再利用されても
    /// 古い ID は一致しない。
    generation: u64,
}

impl BindlessId {
    /// 資源から ID を発行する。リースが既に失効していれば `None`。
    pub(super) fn issue(
        runtime: &Runtime,
        category: ResourceCategory,
        index: u32,
        lease: Option<&Arc<TextureLease>>,
    ) -> Option<Self> {
        let (lease_token, generation) = match lease {
            Some(lease) => {
                if !lease.is_valid() {
                    return None;
                }
                runtime.register_bindless_lease(
                    lease.token,
                    &(Arc::clone(lease) as Arc<dyn std::any::Any + Send + Sync>),
                );
                (lease.token, lease.generation())
            }
            None => (0, 0),
        };
        Some(Self {
            index,
            category,
            device: runtime.bindless_device_id(),
            lease: lease_token,
            generation,
        })
    }

    /// push constants に書き込む生のスロット番号。
    ///
    /// これは検証を迂回する明示的な逃げ道である。生の値だけでは種別・
    /// デバイス・失効を判別できないため、別デバイスや失効後のサーフェス
    /// 画像へ渡すと、同じスロットを占める別資源を黙って参照しうる。
    /// 通常は ID そのものを `set_bindings` へ渡すこと。push constants へ
    /// 直接書く場合は、発行したデバイスと資源の有効期間を呼び出し側で
    /// 保証すること。
    #[must_use]
    pub const fn get(self) -> u32 {
        self.index
    }

    /// この ID が指す記述子の種別。
    #[must_use]
    pub const fn category(self) -> ResourceCategory {
        self.category
    }

    /// 記録先デバイス・スロット種別・リース世代を検証する。
    ///
    /// `expected` が `None` のスロット（リフレクションで種別が判明しない）
    /// では種別検証だけを省く。リース付き ID は、記録が提出まで保持できる
    /// ようリース自体を返す。
    pub(super) fn validate(
        self,
        runtime: &Runtime,
        slot: usize,
        expected: Option<ResourceCategory>,
    ) -> Result<Option<Arc<TextureLease>>> {
        if self.device != runtime.bindless_device_id() {
            return Err(NgpuError::Validation(
                "bindless id was created on a different device".to_owned(),
            ));
        }
        if let Some(expected) = expected
            && expected != self.category
        {
            return Err(NgpuError::Validation(format!(
                "bindless id kind mismatch at slot {slot}: shader expects {}, got {}",
                expected.name(),
                self.category.name()
            )));
        }
        if self.lease == 0 {
            return Ok(None);
        }
        let lease = runtime
            .bindless_lease(self.lease)
            .and_then(|lease| lease.downcast::<TextureLease>().ok())
            .filter(|lease| lease.generation() == self.generation && lease.is_valid())
            .ok_or_else(TextureLease::expired)?;
        Ok(Some(lease))
    }
}

/// スワップチェーン画像のように、所有者側の操作で失効するテクスチャの有効期間。
///
/// 提出・ホスト書き込みは読み取りロックを保持したままバックエンドへ渡すため、
/// present / resize / surface 破棄による失効と競合しない。記録だけでは提出を保証せず、
/// `Queue::submit` が提出直前に再検証する。
pub(super) struct TextureLease {
    valid: RwLock<bool>,
    /// 登録簿のキー。プロセス内で一意で、0 は使わない。
    token: u64,
    /// 失効のたびに進む世代。発行済み ID は発行時点の世代を持つ。
    generation: AtomicU64,
}

/// リース・トークンの採番。0 は「リースなし」用に空ける。
static NEXT_LEASE_TOKEN: AtomicU64 = AtomicU64::new(1);

impl TextureLease {
    #[cfg_attr(
        not(feature = "graphics"),
        expect(dead_code, reason = "surface leases are only created with graphics")
    )]
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            valid: RwLock::new(true),
            token: NEXT_LEASE_TOKEN.fetch_add(1, Ordering::Relaxed),
            generation: AtomicU64::new(0),
        })
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    #[cfg_attr(
        not(feature = "graphics"),
        expect(
            dead_code,
            reason = "surface leases are only invalidated with graphics"
        )
    )]
    pub(super) fn invalidate(&self) {
        *self.valid.write_unpoisoned() = false;
        // 世代を進め、発行済み ID をすべて失効させる。スロットが次の
        // フレームに再利用されても、古い ID は世代不一致で弾かれる。
        self.generation.fetch_add(1, Ordering::AcqRel);
    }

    pub(super) fn is_valid(&self) -> bool {
        *self.valid.read_unpoisoned()
    }

    pub(super) fn check(&self) -> Result<()> {
        if self.is_valid() {
            Ok(())
        } else {
            Err(Self::expired())
        }
    }

    pub(super) fn lock_valid(&self) -> Result<RwLockReadGuard<'_, bool>> {
        let guard = self.valid.read_unpoisoned();
        if *guard {
            Ok(guard)
        } else {
            Err(Self::expired())
        }
    }

    fn expired() -> NgpuError {
        NgpuError::Validation(
            "surface texture is no longer valid after present, resize, or surface destruction"
                .to_owned(),
        )
    }
}

/// Drop 時に `destroy` を呼ぶバックエンド資源。
///
/// `destroy` は `&self` で呼ばれる。バックエンドのロックが保持されている間
/// （別スレッドの操作中や `with_mock_backend` のクロージャ内など）は、破棄は
/// ロック外の遅延キューへ積まれ、ロック解放後の次のバックエンド操作・
/// クロージャ終了時・バックエンド終了時のいずれか早い時点で実行される。
/// そのため任意のスレッド・任意の Drop 順で呼んでもデッドロックしない。
/// GPU 上の退役待ちは各バックエンド自身の遅延破棄が担う。
struct Owned {
    runtime: Runtime,
    handle: u64,
    destroy: fn(&dyn GpuBackend, u64),
    /// `Some` for owning buffers/textures: forgotten from every context's
    /// usage tracker at destroy-request time, before the backend destroy
    /// runs, so a reused handle cannot inherit stale synced usage (see
    /// `Runtime::forget_barrier_resource`). `None` for borrowed textures
    /// (render-target colors, surface images), whose owner retires them
    /// (target destroy / present / resize): forgetting on a borrowed clone's
    /// drop would make the next use of the still-live handle skip a needed
    /// barrier. Samplers carry no barrier state.
    barrier: Option<BarrierResource>,
}

impl Owned {
    fn check_runtime(&self, runtime: &Runtime, what: &str) -> Result<()> {
        check_same_runtime(runtime, &self.runtime, what)
    }

    fn new(
        runtime: &Runtime,
        handle: u64,
        destroy: fn(&dyn GpuBackend, u64),
        barrier: Option<BarrierResource>,
    ) -> Self {
        Self {
            runtime: runtime.clone(),
            handle,
            destroy,
            barrier,
        }
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        if let Some(resource) = self.barrier {
            self.runtime.forget_barrier_resource(resource);
        }
        (self.destroy)(&*self.runtime.inner.backend, self.handle);
    }
}

/// [`Device::create_buffer`](super::Device::create_buffer) の記述子。
#[derive(Debug, Clone)]
pub struct BufferDesc<'a> {
    /// デバッグ名。
    pub label: Option<&'a str>,
    /// バイト数（0 不可）。
    pub size: u64,
    /// アクセスパターン。
    pub kind: BufferKind,
    /// 構造化バッファの要素ストライド。
    pub element_stride: Option<u32>,
    /// 追加フラグ。
    pub flags: BufferFlags,
}

/// [`Device::create_buffer_init`](super::Device::create_buffer_init) の記述子。
#[derive(Debug, Clone)]
pub struct BufferInitDesc<'a> {
    /// デバッグ名。
    pub label: Option<&'a str>,
    /// 初期内容（空不可）。サイズは内容長で決まる。
    pub contents: &'a [u8],
    /// アクセスパターン。
    pub kind: BufferKind,
    /// 構造化バッファの要素ストライド。
    pub element_stride: Option<u32>,
    /// 追加フラグ。
    pub flags: BufferFlags,
}

struct BufferShared {
    owned: Owned,
    size: u64,
    kind: BufferKind,
    flags: BufferFlags,
    uav: Option<u32>,
    srv: Option<u32>,
    cbv: Option<u32>,
}

/// GPU バッファ。複製は同一資源への参照。
#[derive(Clone)]
pub struct Buffer {
    shared: Arc<BufferShared>,
}

impl Buffer {
    pub(super) fn create(runtime: &Runtime, desc: &BufferDesc<'_>) -> Result<Self> {
        if desc.size == 0 {
            return Err(NgpuError::Validation(
                "buffer size must be non-zero".to_owned(),
            ));
        }
        tracing::trace!(label = ?desc.label, size = desc.size, "creating buffer");
        let backend = backend_of(runtime);
        let handle = backend
            .create_buffer(
                runtime.inner.handle,
                desc.size,
                desc.kind,
                desc.element_stride,
                desc.flags,
            )
            .map_err(crate::error::NgpuError::from_backend)?;
        let (uav, srv, cbv) = match desc.kind {
            BufferKind::Broadcast => (None, None, backend.buffer_bindless_index(handle)),
            BufferKind::Scattered => (
                backend.buffer_bindless_index(handle),
                backend.buffer_bindless_srv_index(handle),
                None,
            ),
        };
        Ok(Self {
            shared: Arc::new(BufferShared {
                owned: Owned::new(
                    runtime,
                    handle,
                    |backend, handle| backend.destroy_buffer(handle),
                    Some(BarrierResource::Buffer(handle)),
                ),
                size: desc.size,
                kind: desc.kind,
                flags: desc.flags,
                uav,
                srv,
                cbv,
            }),
        })
    }

    pub(super) fn raw(&self) -> u64 {
        self.shared.owned.handle
    }

    pub(super) fn check_runtime(&self, runtime: &Runtime) -> Result<()> {
        self.shared.owned.check_runtime(runtime, "buffer")
    }

    pub(super) fn keepalive(&self) -> super::encoder::Keepalive {
        Arc::clone(&self.shared) as super::encoder::Keepalive
    }

    pub(super) fn check_range(&self, offset: u64, len: u64) -> Result<()> {
        match offset.checked_add(len) {
            Some(end) if end <= self.shared.size => Ok(()),
            _ => Err(NgpuError::Validation(format!(
                "buffer range {offset}+{len} exceeds size {}",
                self.shared.size
            ))),
        }
    }

    /// バイト数。
    #[must_use]
    pub fn size(&self) -> u64 {
        self.shared.size
    }

    /// アクセスパターン。
    #[must_use]
    pub fn kind(&self) -> BufferKind {
        self.shared.kind
    }

    /// 作成時フラグ。
    #[must_use]
    pub fn flags(&self) -> BufferFlags {
        self.shared.flags
    }

    /// `access` に対応するバインドレス ID。無効な組合せは `None`。
    ///
    /// `Read` は SRV（`Broadcast` は CBV）、`Write` / `ReadWrite` は UAV。
    #[must_use]
    pub fn bindless_id(&self, access: ResourceAccess) -> Option<BindlessId> {
        let (category, index) = match (self.shared.kind, access) {
            (BufferKind::Broadcast, ResourceAccess::Read) => {
                (ResourceCategory::Broadcast, self.shared.cbv)
            }
            (BufferKind::Broadcast, ResourceAccess::Write | ResourceAccess::ReadWrite) => {
                return None;
            }
            (BufferKind::Scattered, ResourceAccess::Read) => {
                (ResourceCategory::Scattered, self.shared.srv)
            }
            (BufferKind::Scattered, ResourceAccess::Write | ResourceAccess::ReadWrite) => {
                (ResourceCategory::Scattered, self.shared.uav)
            }
        };
        index.and_then(|index| BindlessId::issue(&self.shared.owned.runtime, category, index, None))
    }
}

/// [`Device::create_texture`](super::Device::create_texture) の記述子。
#[derive(Debug, Clone)]
pub struct TextureDesc<'a> {
    /// デバッグ名。
    pub label: Option<&'a str>,
    /// 幅（ピクセル、0 不可）。
    pub width: u32,
    /// 高さ（ピクセル、0 不可）。
    pub height: u32,
    /// ピクセル形式。
    pub format: TextureFormat,
    /// アクセスパターン。
    pub kind: TextureKind,
    /// 追加フラグ。
    pub flags: TextureFlags,
    /// ミップ段数。0 は 1×1 までの全段を意味する自動指定。全段数を超える値は不可。
    pub mip_levels: u32,
}

/// テクスチャ矩形（密詰め行、行間パディングなし）。座標は `mip_level` 段の寸法が基準。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDataLayout {
    /// 対象ミップ段（0 が最大）。
    pub mip_level: u32,
    /// 左端。
    pub x: u32,
    /// 上端。
    pub y: u32,
    /// 幅。
    pub width: u32,
    /// 高さ。
    pub height: u32,
}

/// バックエンドから取得したバインドレススロット一式。
struct TextureSlots {
    /// storage（UAV）スロット。添字がミップ段。sampled 専用テクスチャでは空。
    storage: Vec<u32>,
    /// sampled（SRV）スロット。全ミップ段を覆う。
    sampled: Option<u32>,
}

impl TextureSlots {
    fn query(backend: &dyn GpuBackend, handle: u64, kind: TextureKind, mip_levels: u32) -> Self {
        let has_storage = matches!(kind, TextureKind::Direct | TextureKind::DirectInterpolated);
        let storage = if has_storage {
            (0..mip_levels)
                .map_while(|mip_level| backend.texture_bindless_index(handle, mip_level))
                .collect()
        } else {
            Vec::new()
        };
        let sampled = match kind {
            TextureKind::Interpolated => backend.texture_bindless_index(handle, 0),
            TextureKind::DirectInterpolated => backend.texture_bindless_sampled_index(handle),
            TextureKind::Direct => None,
        };
        Self { storage, sampled }
    }
}

impl From<&TextureDataLayout> for TextureRegion {
    fn from(layout: &TextureDataLayout) -> Self {
        Self {
            mip_level: layout.mip_level,
            x: layout.x,
            y: layout.y,
            width: layout.width,
            height: layout.height,
        }
    }
}

struct TextureShared {
    owned: Owned,
    width: u32,
    height: u32,
    mip_levels: u32,
    format: TextureFormat,
    kind: TextureKind,
    flags: TextureFlags,
    slots: TextureSlots,
    /// 借用テクスチャの所有者（レンダーターゲット／サーフェス）。Drop まで寿命を保つ。
    _parent: Option<super::encoder::Keepalive>,
    /// サーフェス画像だけが持つ失効可能な有効期間。
    lease: Option<Arc<TextureLease>>,
    /// プール管理のテクスチャだけが持つ再利用判定用の使用記録。
    stamp: Option<Arc<UseStamp>>,
}

/// GPU テクスチャ。複製は同一資源への参照。
#[derive(Clone)]
pub struct Texture {
    shared: Arc<TextureShared>,
}

impl Texture {
    pub(super) fn create(runtime: &Runtime, desc: &TextureDesc<'_>) -> Result<Self> {
        Self::create_with(runtime, desc, None)
    }

    /// プール用。`stamp` が提出と記録の使用を追跡する。
    pub(super) fn create_stamped(
        runtime: &Runtime,
        desc: &TextureDesc<'_>,
        stamp: Arc<UseStamp>,
    ) -> Result<Self> {
        Self::create_with(runtime, desc, Some(stamp))
    }

    fn create_with(
        runtime: &Runtime,
        desc: &TextureDesc<'_>,
        stamp: Option<Arc<UseStamp>>,
    ) -> Result<Self> {
        if desc.width == 0 || desc.height == 0 {
            return Err(NgpuError::Validation(
                "texture extent must be non-zero".to_owned(),
            ));
        }
        let full_chain = crate::texture::full_mip_chain_len(desc.width, desc.height);
        let mip_levels = if desc.mip_levels == 0 {
            full_chain
        } else {
            desc.mip_levels
        };
        if mip_levels > full_chain {
            return Err(NgpuError::Validation(format!(
                "mip_levels {mip_levels} exceeds the full chain of {full_chain} for {}x{}",
                desc.width, desc.height
            )));
        }
        tracing::trace!(label = ?desc.label, mip_levels, "creating texture");
        let backend = backend_of(runtime);
        let extent = TextureExtent {
            width: desc.width,
            height: desc.height,
            mip_levels,
        };
        let created = if stamp.is_some() {
            backend.create_texture_pooled(
                runtime.inner.handle,
                extent,
                desc.format,
                desc.kind,
                desc.flags,
            )
        } else {
            backend.create_texture(
                runtime.inner.handle,
                extent,
                desc.format,
                desc.kind,
                desc.flags,
            )
        };
        let handle = created.map_err(crate::error::NgpuError::from_backend)?;
        if let Some(label) = desc.label {
            backend.set_texture_debug_name(handle, label);
        }
        let slots = TextureSlots::query(&**backend, handle, desc.kind, mip_levels);
        Ok(Self {
            shared: Arc::new(TextureShared {
                owned: Owned::new(
                    runtime,
                    handle,
                    |backend, handle| backend.destroy_texture(handle),
                    Some(BarrierResource::Texture(handle)),
                ),
                width: desc.width,
                height: desc.height,
                mip_levels,
                format: desc.format,
                kind: desc.kind,
                flags: desc.flags,
                slots,
                _parent: None,
                lease: None,
                stamp,
            }),
        })
    }

    /// 外部画像を取り込み、プレーンごとの sampled テクスチャを返す。
    ///
    /// 各テクスチャは取り込み側の参照だけを解放する。取り込み元の寿命は呼び出し側に残る。
    pub(super) fn import_planes(
        runtime: &Runtime,
        desc: &ExternalTextureDesc<'_>,
    ) -> Result<Vec<Self>> {
        if !runtime
            .capabilities()
            .features
            .contains(RuntimeFeatures::EXTERNAL_TEXTURE)
        {
            return Err(NgpuError::Validation(
                "external texture import requires RuntimeFeatures::EXTERNAL_TEXTURE".to_owned(),
            ));
        }
        if desc.planes.is_empty()
            || desc.planes.len() > crate::video::MAX_PLANES
            || desc.planes.iter().any(|p| p.width == 0 || p.height == 0)
        {
            return Err(NgpuError::Validation(format!(
                "external texture needs 1..={} non-empty planes",
                crate::video::MAX_PLANES
            )));
        }
        let handles = backend_of(runtime)
            .import_external_texture(runtime.inner.handle, desc)
            .map_err(NgpuError::from_backend)?;
        let owned = |handle: u64| {
            Owned::new(
                runtime,
                handle,
                |backend, handle| backend.destroy_texture(handle),
                Some(BarrierResource::Texture(handle)),
            )
        };
        if handles.len() != desc.planes.len() {
            for handle in handles {
                drop(owned(handle));
            }
            return Err(NgpuError::Validation(
                "backend returned a plane count different from the descriptor".to_owned(),
            ));
        }
        let backend = backend_of(runtime);
        Ok(handles
            .into_iter()
            .zip(desc.planes)
            .map(|(handle, plane)| Self {
                shared: Arc::new(TextureShared {
                    owned: owned(handle),
                    width: plane.width,
                    height: plane.height,
                    mip_levels: 1,
                    format: plane.format,
                    kind: TextureKind::Interpolated,
                    flags: TextureFlags::empty(),
                    slots: TextureSlots::query(&**backend, handle, TextureKind::Interpolated, 1),
                    _parent: None,
                    lease: None,
                    stamp: None,
                }),
            })
            .collect())
    }

    /// 所有しないテクスチャ（スワップチェーン・レンダーターゲットの色）。Drop で破棄しない。
    /// `parent` は実体の所有者で、このテクスチャが生きている間は破棄されない。
    #[cfg(feature = "graphics")]
    pub(super) fn borrowed(
        runtime: &Runtime,
        handle: u64,
        (width, height, format): (u32, u32, TextureFormat),
        (kind, flags): (TextureKind, TextureFlags),
        parent: Option<super::encoder::Keepalive>,
        lease: Option<Arc<TextureLease>>,
    ) -> Self {
        let backend = backend_of(runtime);
        let slots = TextureSlots::query(&**backend, handle, kind, 1);
        Self {
            shared: Arc::new(TextureShared {
                owned: Owned::new(runtime, handle, |_backend, _handle| {}, None),
                width,
                height,
                mip_levels: 1,
                format,
                kind,
                flags,
                slots,
                _parent: parent,
                lease,
                stamp: None,
            }),
        }
    }

    pub(super) fn raw(&self) -> u64 {
        self.shared.owned.handle
    }

    pub(super) fn check_runtime(&self, runtime: &Runtime) -> Result<()> {
        self.shared.owned.check_runtime(runtime, "texture")?;
        self.shared
            .lease
            .as_ref()
            .map_or_else(|| Ok(()), |lease| lease.check())
    }

    pub(super) fn lease(&self) -> Option<Arc<TextureLease>> {
        self.shared.lease.clone()
    }

    /// プール管理のテクスチャなら、この記録が使用中であることを示す保持票を返す。
    pub(super) fn stamp_guard(&self) -> Option<StampGuard> {
        self.shared.stamp.as_ref().map(UseStamp::acquire)
    }

    pub(super) fn lock_lease(&self) -> Result<Option<RwLockReadGuard<'_, bool>>> {
        self.shared
            .lease
            .as_ref()
            .map_or_else(|| Ok(None), |lease| lease.lock_valid().map(Some))
    }

    pub(super) fn keepalive(&self) -> super::encoder::Keepalive {
        Arc::clone(&self.shared) as super::encoder::Keepalive
    }

    pub(super) fn check_region(&self, region: &TextureDataLayout) -> Result<()> {
        let (level_width, level_height) = self.mip_extent(region.mip_level).ok_or_else(|| {
            NgpuError::Validation(format!(
                "mip_level {} is out of range for {} mip levels",
                region.mip_level, self.shared.mip_levels
            ))
        })?;
        let fits = |origin: u32, extent: u32, limit: u32| {
            origin.checked_add(extent).is_some_and(|end| end <= limit)
        };
        if region.width == 0
            || region.height == 0
            || !fits(region.x, region.width, level_width)
            || !fits(region.y, region.height, level_height)
        {
            return Err(NgpuError::Validation(format!(
                "texture region {region:?} is empty or exceeds {level_width}x{level_height} at mip {}",
                region.mip_level
            )));
        }
        Ok(())
    }

    pub(super) fn region_bytes(&self, region: &TextureDataLayout) -> u64 {
        u64::from(region.width)
            * u64::from(region.height)
            * u64::from(self.shared.format.bytes_per_pixel())
    }

    /// 幅。
    #[must_use]
    pub fn width(&self) -> u32 {
        self.shared.width
    }

    /// 高さ。
    #[must_use]
    pub fn height(&self) -> u32 {
        self.shared.height
    }

    /// ミップ段数。
    #[must_use]
    pub fn mip_levels(&self) -> u32 {
        self.shared.mip_levels
    }

    /// `mip_level` 段の寸法。段が存在しなければ `None`。
    #[must_use]
    pub fn mip_extent(&self, mip_level: u32) -> Option<(u32, u32)> {
        (mip_level < self.shared.mip_levels).then(|| {
            (
                (self.shared.width >> mip_level).max(1),
                (self.shared.height >> mip_level).max(1),
            )
        })
    }

    /// ピクセル形式。
    #[must_use]
    pub fn format(&self) -> TextureFormat {
        self.shared.format
    }

    /// アクセスパターン。
    #[must_use]
    pub fn kind(&self) -> TextureKind {
        self.shared.kind
    }

    /// 作成時フラグ。
    #[must_use]
    pub fn flags(&self) -> TextureFlags {
        self.shared.flags
    }

    /// `access` に対応するバインドレス ID。無効な組合せは `None`。
    ///
    /// `Interpolated` は読み取りのみ、`Direct` は書き込みのみ、
    /// `DirectInterpolated` は `Read` がサンプラ用 SRV、`Write` / `ReadWrite` が UAV。
    ///
    /// SRV（`Read`）は全ミップ段を覆うため `mip_level` を参照しない。
    /// UAV（`Write` / `ReadWrite`）は段ごとのスロットで、`mip_level` 段が無ければ `None`。
    #[must_use]
    pub fn bindless_id(&self, access: ResourceAccess, mip_level: u32) -> Option<BindlessId> {
        if self
            .shared
            .lease
            .as_ref()
            .is_some_and(|lease| !lease.is_valid())
        {
            return None;
        }
        let storage = || {
            usize::try_from(mip_level)
                .ok()
                .and_then(|level| self.shared.slots.storage.get(level).copied())
        };
        // 種別はテクスチャの種類ではなく、返す記述子で決まる:
        // サンプリング用 SRV は Texture、ストレージ UAV は StorageImage。
        let (category, index) = match (self.shared.kind, access) {
            (TextureKind::Interpolated, ResourceAccess::Write | ResourceAccess::ReadWrite)
            | (TextureKind::Direct, ResourceAccess::Read) => return None,
            (TextureKind::Interpolated | TextureKind::DirectInterpolated, ResourceAccess::Read) => {
                (ResourceCategory::Texture, self.shared.slots.sampled)
            }
            (
                TextureKind::Direct | TextureKind::DirectInterpolated,
                ResourceAccess::Write | ResourceAccess::ReadWrite,
            ) => (ResourceCategory::StorageImage, storage()),
        };
        index.and_then(|index| {
            BindlessId::issue(
                &self.shared.owned.runtime,
                category,
                index,
                self.shared.lease.as_ref(),
            )
        })
    }
}

/// [`Device::create_shader`](super::Device::create_shader) の記述子。
#[derive(Debug, Clone, Copy)]
pub struct ShaderDesc<'a> {
    /// デバッグ名。
    pub label: Option<&'a str>,
    /// Slang ソース。
    pub source: &'a str,
    /// ソースへ注入する Rust 定義の GPU 型。
    pub gpu_types: &'a [crate::slang::GpuType<'a>],
}

struct SamplerShared {
    _owned: Owned,
    id: Option<u32>,
}

/// GPU サンプラ。複製は同一資源への参照。
#[derive(Clone)]
pub struct Sampler {
    shared: Arc<SamplerShared>,
}

impl Sampler {
    pub(super) fn create(runtime: &Runtime, desc: &crate::types::SamplerDesc) -> Result<Self> {
        let backend = backend_of(runtime);
        let handle = backend
            .create_sampler(runtime.inner.handle, desc)
            .map_err(crate::error::NgpuError::from_backend)?;
        let id = backend.sampler_bindless_index(handle);
        Ok(Self {
            shared: Arc::new(SamplerShared {
                _owned: Owned::new(
                    runtime,
                    handle,
                    |backend, handle| backend.destroy_sampler(handle),
                    None,
                ),
                id,
            }),
        })
    }

    /// バインドレス ID。
    #[must_use]
    pub fn bindless_id(&self) -> Option<BindlessId> {
        self.shared.id.and_then(|index| {
            BindlessId::issue(
                &self.shared._owned.runtime,
                ResourceCategory::Sampler,
                index,
                None,
            )
        })
    }
}

impl crate::accel::AccelerationStructure {
    /// 加速構造のバインドレス ID。
    #[must_use]
    pub fn bindless_id(&self) -> Option<BindlessId> {
        self.handle(ResourceAccess::Read).and_then(|handle| {
            BindlessId::issue(
                self.runtime(),
                ResourceCategory::Accel,
                handle.index(),
                None,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::Device;

    const THREADS: usize = 8;
    const BUFFERS_PER_THREAD: usize = 100;

    fn desc() -> BufferDesc<'static> {
        BufferDesc {
            label: None,
            size: 256,
            kind: BufferKind::Scattered,
            element_stride: Some(4),
            flags: BufferFlags::empty(),
        }
    }

    /// Dropping the last Buffer/Texture inside `with_mock_backend` (which holds the
    /// backend lock) must not deadlock: destroys are deferred until the closure
    /// returns, then run before `with_mock_backend` itself returns.
    #[test]
    fn drop_inside_with_mock_backend_defers_destroy_until_closure_returns() -> Result<()> {
        let runtime = (*crate::test_support::mock_runtime()).clone();
        let (device, _queue) = Device::new(runtime.clone())?;
        let buffer = device.create_buffer(&desc())?;
        let texture = device.create_texture(&TextureDesc {
            label: None,
            width: 4,
            height: 4,
            format: TextureFormat::Rgba8Unorm,
            kind: TextureKind::Direct,
            flags: TextureFlags::empty(),
            mip_levels: 1,
        })?;
        runtime.with_mock_backend(|mock| {
            assert_eq!(mock.buffer_count(), 1);
            assert_eq!(mock.texture_count(), 1);
            drop(buffer);
            drop(texture);
            assert_eq!(mock.buffer_count(), 1);
            assert_eq!(mock.texture_count(), 1);
        })?;
        runtime.with_mock_backend(|mock| {
            assert_eq!(mock.buffer_count(), 0);
            assert_eq!(mock.texture_count(), 0);
        })?;
        Ok(())
    }

    /// A drop on another thread while the backend lock is held must return
    /// immediately (queued), and the destroy must run once the lock is released.
    #[test]
    fn drop_while_backend_lock_held_on_another_thread_does_not_block() -> Result<()> {
        let runtime = (*crate::test_support::mock_runtime()).clone();
        let (device, _queue) = Device::new(runtime.clone())?;
        let buffer = device.create_buffer(&desc())?;
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let holder = {
            let runtime = runtime.clone();
            std::thread::spawn(move || {
                runtime.with_mock_backend(|_mock| {
                    entered_tx.send(()).expect("entered signal");
                    release_rx.recv().expect("release signal");
                })
            })
        };
        entered_rx.recv().expect("lock holder entered");
        drop(buffer);
        release_tx.send(()).expect("release lock holder");
        holder.join().expect("lock holder panicked")?;
        runtime.with_mock_backend(|mock| assert_eq!(mock.buffer_count(), 0))?;
        Ok(())
    }

    /// Every thread creates buffers on one device, drops half at once and returns the
    /// rest. The caller drops those on another thread, so `Owned::drop` runs concurrently
    /// with creation and on a thread other than the creator.
    #[test]
    fn concurrent_buffer_create_and_cross_thread_drop() -> Result<()> {
        let (device, _queue) = Device::new((*crate::test_support::mock_runtime()).clone())?;
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let device = device.clone();
                std::thread::spawn(move || -> Result<Vec<Buffer>> {
                    let mut kept = Vec::new();
                    for index in 0..BUFFERS_PER_THREAD {
                        let buffer = device.create_buffer(&desc())?;
                        if index % 2 == 0 {
                            kept.push(buffer);
                        }
                    }
                    Ok(kept)
                })
            })
            .collect();
        let mut kept = Vec::new();
        for handle in handles {
            kept.extend(handle.join().expect("worker thread panicked")?);
        }
        assert_eq!(kept.len(), THREADS * BUFFERS_PER_THREAD / 2);
        let ids: Vec<_> = kept
            .iter()
            .filter_map(|buffer| buffer.bindless_id(ResourceAccess::ReadWrite))
            .collect();
        let unique: std::collections::HashSet<_> = ids.iter().collect();
        assert_eq!(unique.len(), ids.len(), "live buffers share a bindless id");
        drop(kept);
        device.create_buffer(&desc())?;
        Ok(())
    }
}
