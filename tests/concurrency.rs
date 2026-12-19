//! 複数スレッドからの資源作成・破棄の統合テスト（`ngpu::api`）。
//!
//! 選択されたバックエンド（Vulkan / DX12 / Metal）上で、バッファの作成と
//! 別スレッドでの Drop が競合しないことを確認する。

mod common;

use common::Gpu;
use ngpu::api::BufferFlags;
use ngpu::api::BufferKind;
use ngpu::api::{Buffer, BufferDesc, BufferInitDesc};

const THREADS: usize = 8;
const BUFFERS_PER_THREAD: usize = 64;
const BUFFER_BYTES: usize = 256;
const PROBE: [u8; BUFFER_BYTES] = [0xA5; BUFFER_BYTES];

#[test]
fn concurrent_buffer_create_and_cross_thread_drop() {
    let Some(gpu) = Gpu::acquire() else {
        return;
    };
    let mut handles = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
        let device = gpu.device.clone();
        handles.push(std::thread::spawn(move || {
            let mut kept: Vec<Buffer> = Vec::new();
            for index in 0..BUFFERS_PER_THREAD {
                let buffer = device
                    .create_buffer(&BufferDesc {
                        label: None,
                        size: BUFFER_BYTES as u64,
                        kind: BufferKind::Scattered,
                        element_stride: Some(4),
                        flags: BufferFlags::empty(),
                    })
                    .expect("create_buffer");
                if index % 2 == 0 {
                    kept.push(buffer);
                }
            }
            kept
        }));
    }
    let mut kept: Vec<Buffer> = Vec::new();
    for handle in handles {
        kept.extend(handle.join().expect("worker thread panicked"));
    }
    assert_eq!(kept.len(), THREADS * BUFFERS_PER_THREAD / 2);
    drop(kept);
    let probe = gpu
        .device
        .create_buffer_init(&BufferInitDesc {
            label: None,
            contents: &PROBE,
            kind: BufferKind::Scattered,
            element_stride: Some(4),
            flags: BufferFlags::COPY_SRC,
        })
        .expect("device usable after concurrent teardown");
    let mut readback = [0_u8; BUFFER_BYTES];
    gpu.queue
        .read_buffer(&probe, 0, &mut readback)
        .expect("read_buffer");
    assert_eq!(readback, PROBE);
}
