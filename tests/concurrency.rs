//! Buffer creation and cross-thread `Drop` must not race on the selected backend.

mod common;

use common::with_gpu;
use ngpu::api::device::SlotPolicy;
use ngpu::api::resource::{
    Buffer, BufferDesc, BufferInitDesc, BufferUsage, MemoryPlacement, ScatteredKind,
};

const THREADS: usize = 8;
const BUFFERS_PER_THREAD: usize = 64;
const BUFFER_BYTES: usize = 256;
const PROBE: [u8; BUFFER_BYTES] = [0xA5; BUFFER_BYTES];

#[test]
fn concurrent_buffer_create_and_cross_thread_drop() {
    with_gpu(|gpu, _adapter_name| {
        // Scoped threads: branded buffers return to this thread
        // for cross-thread drop without escaping the brand.
        let mut kept: Vec<Buffer<'_, ScatteredKind>> = Vec::new();
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(THREADS);
            for _ in 0..THREADS {
                let device = gpu.device.clone();
                handles.push(scope.spawn(move || {
                    let mut kept: Vec<Buffer<'_, ScatteredKind>> = Vec::new();
                    for index in 0..BUFFERS_PER_THREAD {
                        let buffer: ngpu::api::resource::Buffer<'_, ScatteredKind> =
                            device
                                .create_buffer(
                                    SlotPolicy::Wait,
                                    &BufferDesc {
                                        label: None,
                                        size: ngpu::api::resource::nonzero_u64::<
                                            { BUFFER_BYTES as u64 },
                                        >(),
                                        kind: ScatteredKind {
                                            element_stride: Some(
                                                ngpu::api::resource::nonzero_u32::<4>(),
                                            ),
                                            placement: MemoryPlacement::DeviceLocal,
                                        },
                                        usage: BufferUsage::empty(),
                                    },
                                )
                                .expect("create_buffer");
                        if index % 2 == 0 {
                            kept.push(buffer);
                        }
                    }
                    kept
                }));
            }
            for handle in handles {
                kept.extend(handle.join().expect("worker thread panicked"));
            }
        });
        assert_eq!(kept.len(), THREADS * BUFFERS_PER_THREAD / 2);
        drop(kept);
        let probe = gpu
            .device
            .create_buffer_init_sync(
                SlotPolicy::Wait,
                &BufferInitDesc {
                    label: None,
                    contents: &PROBE,
                    kind: ScatteredKind {
                        element_stride: Some(ngpu::api::resource::nonzero_u32::<4>()),
                        placement: MemoryPlacement::DeviceLocal,
                    },
                    usage: BufferUsage::COPY_SRC,
                },
            )
            .expect("device usable after concurrent teardown");
        let mut readback = [0_u8; BUFFER_BYTES];
        gpu.queue
            .read_buffer(&probe, 0, &mut readback)
            .expect("read_buffer");
        assert_eq!(readback, PROBE);
    });
}
