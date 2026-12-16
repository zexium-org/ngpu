//! 参照カウント式 GPU 資源。最後の参照が落ちた時点でバックエンド資源を破棄する。

use super::Result;
use crate::backend::GpuBackend;
use crate::error::NgpuError;
use crate::runtime::Runtime;
use crate::types::{BufferFlags, BufferKind, ResourceAccess, TextureFlags, TextureFormat, TextureKind};
use std::sync::{Arc, MutexGuard};

/// バックエンドをロックする。ポイズン時は [`NgpuError`] を返す。
pub fn lock_backend(runtime: &Runtime) -> Result<MutexGuard<'_, Box<dyn GpuBackend>>> {
    runtime
        .inner
        .backend
        .lock()
        .map_err(|_| NgpuError::Validation("backend mutex poisoned".to_owned()))
}

/// 資源参照用バインドレス ID。push constants へ生の `u32` として渡す。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindlessId(u32);

impl BindlessId {
    /// push constants に書き込む生の値。
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Drop 時に `destroy` を呼ぶバックエンド資源。
struct Owned {
    runtime: Runtime,
    handle: u64,
    destroy: fn(&mut dyn GpuBackend, u64),
}

impl Owned {
    fn new(runtime: &Runtime, handle: u64, destroy: fn(&mut dyn GpuBackend, u64)) -> Self {
        Self {
            runtime: runtime.clone(),
            handle,
            destroy,
        }
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        if let Ok(mut backend) = self.runtime.inner.backend.lock() {
            (self.destroy)(&mut **backend, self.handle);
        }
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
            return Err(NgpuError::Validation("buffer size must be non-zero".to_owned()));
        }
        tracing::trace!(label = ?desc.label, size = desc.size, "creating buffer");
        let mut backend = lock_backend(runtime)?;
        let handle = backend.create_buffer(
            runtime.inner.handle,
            desc.size,
            desc.kind,
            desc.element_stride,
            desc.flags,
        )?;
        let (uav, srv, cbv) = match desc.kind {
            BufferKind::Broadcast => (None, None, backend.buffer_bindless_index(handle)),
            BufferKind::Scattered => (
                backend.buffer_bindless_index(handle),
                backend.buffer_bindless_srv_index(handle),
                None,
            ),
        };
        drop(backend);
        Ok(Self {
            shared: Arc::new(BufferShared {
                owned: Owned::new(runtime, handle, |backend, handle| backend.destroy_buffer(handle)),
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
        let index = match (self.shared.kind, access) {
            (BufferKind::Broadcast, ResourceAccess::Read) => self.shared.cbv,
            (BufferKind::Broadcast, ResourceAccess::Write | ResourceAccess::ReadWrite) => None,
            (BufferKind::Scattered, ResourceAccess::Read) => self.shared.srv,
            (BufferKind::Scattered, ResourceAccess::Write | ResourceAccess::ReadWrite) => self.shared.uav,
        };
        index.map(BindlessId)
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
}

/// テクスチャ矩形（密詰め行、行間パディングなし）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDataLayout {
    /// 左端。
    pub x: u32,
    /// 上端。
    pub y: u32,
    /// 幅。
    pub width: u32,
    /// 高さ。
    pub height: u32,
}

struct TextureShared {
    owned: Owned,
    width: u32,
    height: u32,
    format: TextureFormat,
    kind: TextureKind,
    flags: TextureFlags,
    storage: Option<u32>,
    sampled: Option<u32>,
    /// 借用テクスチャの所有者（レンダーターゲット）。Drop まで寿命を保つ。
    _parent: Option<super::encoder::Keepalive>,
}

/// GPU テクスチャ。複製は同一資源への参照。
#[derive(Clone)]
pub struct Texture {
    shared: Arc<TextureShared>,
}

impl Texture {
    pub(super) fn create(runtime: &Runtime, desc: &TextureDesc<'_>) -> Result<Self> {
        if desc.width == 0 || desc.height == 0 {
            return Err(NgpuError::Validation("texture extent must be non-zero".to_owned()));
        }
        tracing::trace!(label = ?desc.label, "creating texture");
        let mut backend = lock_backend(runtime)?;
        let handle = backend.create_texture(
            runtime.inner.handle,
            desc.width,
            desc.height,
            desc.format,
            desc.kind,
            desc.flags,
        )?;
        if let Some(label) = desc.label {
            backend.set_texture_debug_name(handle, label);
        }
        let storage = backend.texture_bindless_index(handle, 0);
        let sampled = backend.texture_bindless_sampled_index(handle);
        drop(backend);
        Ok(Self {
            shared: Arc::new(TextureShared {
                owned: Owned::new(runtime, handle, |backend, handle| backend.destroy_texture(handle)),
                width: desc.width,
                height: desc.height,
                format: desc.format,
                kind: desc.kind,
                flags: desc.flags,
                storage,
                sampled,
                _parent: None,
            }),
        })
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
    ) -> Result<Self> {
        let backend = lock_backend(runtime)?;
        let storage = backend.texture_bindless_index(handle, 0);
        let sampled = backend.texture_bindless_sampled_index(handle);
        drop(backend);
        Ok(Self {
            shared: Arc::new(TextureShared {
                owned: Owned::new(runtime, handle, |_backend, _handle| {}),
                width,
                height,
                format,
                kind,
                flags,
                storage,
                sampled,
                _parent: parent,
            }),
        })
    }

    pub(super) fn raw(&self) -> u64 {
        self.shared.owned.handle
    }

    pub(super) fn keepalive(&self) -> super::encoder::Keepalive {
        Arc::clone(&self.shared) as super::encoder::Keepalive
    }

    pub(super) fn check_region(&self, region: &TextureDataLayout) -> Result<()> {
        let fits = |origin: u32, extent: u32, limit: u32| origin.checked_add(extent).is_some_and(|end| end <= limit);
        if region.width == 0
            || region.height == 0
            || !fits(region.x, region.width, self.shared.width)
            || !fits(region.y, region.height, self.shared.height)
        {
            return Err(NgpuError::Validation(format!(
                "texture region {region:?} is empty or exceeds {}x{}",
                self.shared.width, self.shared.height
            )));
        }
        Ok(())
    }

    pub(super) fn region_bytes(&self, region: &TextureDataLayout) -> u64 {
        u64::from(region.width) * u64::from(region.height) * u64::from(self.shared.format.bytes_per_pixel())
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
    #[must_use]
    pub fn bindless_id(&self, access: ResourceAccess) -> Option<BindlessId> {
        let index = match (self.shared.kind, access) {
            (TextureKind::Interpolated, ResourceAccess::Write | ResourceAccess::ReadWrite)
            | (TextureKind::Direct, ResourceAccess::Read) => None,
            (TextureKind::DirectInterpolated, ResourceAccess::Read) => self.shared.sampled,
            (TextureKind::Interpolated, ResourceAccess::Read)
            | (
                TextureKind::Direct | TextureKind::DirectInterpolated,
                ResourceAccess::Write | ResourceAccess::ReadWrite,
            ) => self.shared.storage,
        };
        index.map(BindlessId)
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
        let mut backend = lock_backend(runtime)?;
        let handle = backend.create_sampler(runtime.inner.handle, desc)?;
        let id = backend.sampler_bindless_index(handle);
        drop(backend);
        Ok(Self {
            shared: Arc::new(SamplerShared {
                _owned: Owned::new(runtime, handle, |backend, handle| backend.destroy_sampler(handle)),
                id,
            }),
        })
    }

    /// バインドレス ID。
    #[must_use]
    pub fn bindless_id(&self) -> Option<BindlessId> {
        self.shared.id.map(BindlessId)
    }
}

impl crate::accel::AccelerationStructure {
    /// 加速構造のバインドレス ID。
    #[must_use]
    pub fn bindless_id(&self) -> Option<BindlessId> {
        self.handle(ResourceAccess::Read)
            .map(|handle| BindlessId(handle.index()))
    }
}
