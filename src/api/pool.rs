//! 厳密キー別のテクスチャプール。
//!
//! レンダーターゲット・中間バッファ・動画フレームのように、同一記述子で繰り返し作って捨てる
//! テクスチャを再利用する。再利用は、そのテクスチャを参照する記録がすべて提出または破棄され、
//! かつ GPU がその提出を完了した後にだけ起きる。総使用量は 1 つのバイト予算で制限する。

use super::{Device, Queue, Result, Texture, TextureDesc};
use crate::error::NgpuError;
use crate::signal::{OversubscribedReason, Signal, push_sync_signal};
use crate::sync::MutexExt;
use crate::texture_pool::{PoolError, PoolKey, TexturePoolCore};
use crate::use_stamp::UseStamp;
use std::sync::{Arc, Mutex};

impl TryFrom<&TextureDesc<'_>> for PoolKey {
    type Error = NgpuError;

    /// 記述子の全フィールドをキーにする（`label` を除く）。フィールド追加は分解パターンの
    /// コンパイルエラーで検出される。
    ///
    /// バイト推定や予算確保より前に、テクスチャ作成と同じ検証を行う。特に全段数を超える
    /// `mip_levels`（`u32::MAX` など）をここで弾かないと、推定のループが段数分回ってしまう。
    fn try_from(desc: &TextureDesc<'_>) -> Result<Self> {
        let TextureDesc {
            label: _,
            width,
            height,
            format,
            kind,
            flags,
            mip_levels,
        } = *desc;
        if width == 0 || height == 0 {
            return Err(NgpuError::Validation(
                "texture extent must be non-zero".to_owned(),
            ));
        }
        let full_chain = crate::texture::full_mip_chain_len(width, height);
        let resolved_mips = if mip_levels == 0 {
            full_chain
        } else {
            mip_levels
        };
        if resolved_mips > full_chain {
            return Err(NgpuError::Validation(format!(
                "mip_levels {resolved_mips} exceeds the full chain of {full_chain} for {width}x{height}"
            )));
        }
        Ok(Self::new(
            (width, height, resolved_mips),
            format,
            kind,
            flags,
        ))
    }
}

type SharedCore = Arc<Mutex<TexturePoolCore<Texture>>>;

/// [`TexturePool::stats`] の結果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TexturePoolStats {
    /// 貸し出し中のバイト数（推定値）。
    pub live_bytes: u64,
    /// プールに戻され、再利用待ちまたは再利用可能なバイト数（推定値）。
    pub pooled_bytes: u64,
}

/// テクスチャプール。1 つの [`Queue`] とだけ組で使う（完了判定がその提出順序に依存する）。
pub struct TexturePool {
    device: Device,
    queue: Queue,
    core: SharedCore,
}

impl TexturePool {
    /// `budget_bytes` を貸し出し中と保持中の合計上限とするプールを作る。
    #[must_use]
    pub fn new(device: &Device, queue: &Queue, budget_bytes: u64) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            core: Arc::new(Mutex::new(TexturePoolCore::new(budget_bytes))),
        }
    }

    /// `desc` と全フィールドが一致する再利用可能なテクスチャを貸し出す。無ければ作る。
    ///
    /// 再利用したテクスチャの内容は未定義。`label` は作成時の値のまま。
    /// 物理テクスチャ自体は同一なので、使用トラッカーの同期済み使用は
    /// 貸し出し・返却で忘れさせない。前回の書き込みから今回の読み取りへの
    /// バリア導出にその状態が必要になる。忘却はプールから追い出されて
    /// テクスチャが実際に破棄される時点で起きる。
    ///
    /// # Errors
    /// 記述子が不正（寸法 0、全段数を超える `mip_levels` など）、貸し出し中だけで
    /// 予算を超える、またはテクスチャ作成に失敗した場合。
    pub fn acquire(&self, desc: &TextureDesc<'_>) -> Result<PooledTexture> {
        let key = PoolKey::try_from(desc)?;
        let completed = self.queue.context().gpu_progress();
        let hit = self.core.lock_unpoisoned().take(&key, completed);
        if let Some(entry) = hit {
            return Ok(self.checkout(key, entry.item, entry.bytes, entry.stamp));
        }
        let bytes = key.estimated_bytes();
        let evicted = self
            .core
            .lock_unpoisoned()
            .reserve(bytes, completed)
            .map_err(exhausted)?;
        drop(evicted);
        let stamp = UseStamp::new();
        match Texture::create_stamped(self.device.runtime(), desc, Arc::clone(&stamp)) {
            Ok(texture) => Ok(self.checkout(key, texture, bytes, stamp)),
            Err(error) => {
                self.core.lock_unpoisoned().cancel(bytes);
                Err(error)
            }
        }
    }

    /// 現在の使用量。
    #[must_use]
    pub fn stats(&self) -> TexturePoolStats {
        let core = self.core.lock_unpoisoned();
        TexturePoolStats {
            live_bytes: core.live_bytes(),
            pooled_bytes: core.pooled_bytes(),
        }
    }

    fn checkout(
        &self,
        key: PoolKey,
        texture: Texture,
        bytes: u64,
        stamp: Arc<UseStamp>,
    ) -> PooledTexture {
        PooledTexture {
            texture,
            key,
            bytes,
            stamp,
            core: Arc::clone(&self.core),
        }
    }
}

fn exhausted(error: PoolError) -> NgpuError {
    let PoolError::Exhausted { requested, budget } = error;
    push_sync_signal(Signal::Oversubscribed {
        reason: OversubscribedReason::TextureHeap,
        size_hint: requested,
    });
    NgpuError::Validation(format!(
        "texture pool exhausted: {requested} bytes requested, budget {budget} bytes"
    ))
}

/// プールから貸し出したテクスチャ。破棄でプールへ戻る。
///
/// 戻った後の再利用は、このテクスチャを使う記録の提出完了後に限られる。
/// [`Self::texture`] の参照を複製して保持してはならない（再利用後は別用途の内容になる）。
pub struct PooledTexture {
    texture: Texture,
    key: PoolKey,
    bytes: u64,
    stamp: Arc<UseStamp>,
    core: SharedCore,
}

impl PooledTexture {
    /// 貸し出し中のテクスチャ。
    #[must_use]
    pub const fn texture(&self) -> &Texture {
        &self.texture
    }
}

impl Drop for PooledTexture {
    fn drop(&mut self) {
        self.core.lock_unpoisoned().release(
            self.key,
            self.texture.clone(),
            self.bytes,
            Arc::clone(&self.stamp),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{TextureFlags, TextureFormat, TextureKind};

    fn fixture() -> (Device, Queue) {
        Device::new((*crate::test_support::mock_runtime()).clone()).expect("mock device")
    }

    fn desc(width: u32) -> TextureDesc<'static> {
        TextureDesc {
            label: Some("pooled"),
            width,
            height: 8,
            format: TextureFormat::Rgba8Unorm,
            kind: TextureKind::default(),
            flags: TextureFlags::empty(),
            mip_levels: 1,
        }
    }

    #[test]
    fn dropped_texture_is_reused_for_equal_descriptor() {
        let (device, queue) = fixture();
        let pool = TexturePool::new(&device, &queue, 1 << 20);
        let first = pool.acquire(&desc(8)).unwrap();
        let first_raw = first.texture().raw();
        drop(first);
        let second = pool.acquire(&desc(8)).unwrap();
        assert_eq!(second.texture().raw(), first_raw);
    }

    /// Pooled reuse is the same physical texture, so tracker state must
    /// survive checkout: write in one checkout, read in the next, and the
    /// queue must still derive the write->read barrier (mock validation
    /// rejects the submit if checkout forgot the synced write).
    #[test]
    fn pooled_reuse_keeps_tracker_state_for_barrier_derivation() {
        use crate::api::{Access, ComputePipelineDesc, ResourceUse, ShaderDesc};
        let (device, queue) = fixture();
        let pool = TexturePool::new(&device, &queue, 1 << 20);
        let shader = device
            .create_shader(&ShaderDesc {
                label: None,
                source: crate::shaders::GENERATE_MIPMAP,
                gpu_types: &[],
            })
            .unwrap();
        let pipeline = device
            .create_compute_pipeline(&ComputePipelineDesc {
                label: None,
                shader: &shader,
            })
            .unwrap();
        let submit = |texture: &Texture, access: Access| {
            let mut encoder = device.create_command_encoder(None);
            {
                let mut pass = encoder.begin_compute_pass(None);
                pass.set_pipeline(&pipeline);
                pass.declare_uses(&[ResourceUse::texture(texture, access)]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            queue.submit([encoder.finish().unwrap()]).unwrap();
        };
        let first = pool.acquire(&desc(8)).unwrap();
        let raw = first.texture().raw();
        submit(first.texture(), Access::Write);
        drop(first);
        let second = pool.acquire(&desc(8)).unwrap();
        assert_eq!(second.texture().raw(), raw);
        submit(second.texture(), Access::Read);
    }

    #[test]
    fn different_descriptor_gets_new_texture() {
        let (device, queue) = fixture();
        let pool = TexturePool::new(&device, &queue, 1 << 20);
        let first = pool.acquire(&desc(8)).unwrap();
        let first_raw = first.texture().raw();
        drop(first);
        let other = pool.acquire(&desc(16)).unwrap();
        assert_ne!(other.texture().raw(), first_raw);
    }

    #[test]
    fn recording_in_progress_blocks_reuse() {
        let (device, queue) = fixture();
        let pool = TexturePool::new(&device, &queue, 1 << 20);
        let pooled = pool.acquire(&desc(8)).unwrap();
        let raw = pooled.texture().raw();
        let mut encoder = device.create_command_encoder(Some("pooled_use"));
        encoder.generate_mipmaps(pooled.texture());
        drop(pooled);
        let other = pool.acquire(&desc(8)).unwrap();
        assert_ne!(other.texture().raw(), raw, "unsubmitted recording holds it");
    }

    #[test]
    fn oversized_mip_levels_are_rejected_before_budget_check() {
        let (device, queue) = fixture();
        // A budget no estimate could fit: an oversized mip count must still
        // surface as a validation error, not pool exhaustion (and the
        // `u32::MAX` case must return instead of looping over the estimate).
        let pool = TexturePool::new(&device, &queue, 1);
        for mip_levels in [5, u32::MAX] {
            let mut invalid = desc(8);
            invalid.mip_levels = mip_levels;
            let Err(error) = pool.acquire(&invalid) else {
                panic!("mip_levels {mip_levels} must be rejected");
            };
            assert!(
                matches!(&error, NgpuError::Validation(message)
                    if message.contains("exceeds the full chain of 4 for 8x8")),
                "mip_levels {mip_levels}: {error:?}"
            );
        }
        assert_eq!(
            pool.stats(),
            TexturePoolStats {
                live_bytes: 0,
                pooled_bytes: 0
            }
        );
    }

    #[test]
    fn zero_mip_levels_resolve_to_full_chain() {
        let (device, queue) = fixture();
        let pool = TexturePool::new(&device, &queue, 1 << 20);
        let mut automatic = desc(8);
        automatic.mip_levels = 0;
        let pooled = pool.acquire(&automatic).unwrap();
        assert_eq!(pooled.texture().mip_levels(), 4);
        let raw = pooled.texture().raw();
        drop(pooled);
        // The explicit full-chain count keys identically to the automatic 0.
        let mut explicit = desc(8);
        explicit.mip_levels = 4;
        let reused = pool.acquire(&explicit).unwrap();
        assert_eq!(reused.texture().raw(), raw);
    }

    #[test]
    fn budget_counts_checked_out_textures() {
        let (device, queue) = fixture();
        let pool = TexturePool::new(&device, &queue, 8 * 8 * 4);
        let held = pool.acquire(&desc(8)).unwrap();
        assert!(pool.acquire(&desc(8)).is_err());
        assert_eq!(pool.stats().live_bytes, 8 * 8 * 4);
        drop(held);
        assert_eq!(pool.stats().pooled_bytes, 8 * 8 * 4);
    }
}
