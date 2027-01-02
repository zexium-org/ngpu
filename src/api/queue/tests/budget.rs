use super::super::super::device::{InFlightBudget, RetainedBudget, TrySubmitError};
use super::*;
use std::num::NonZeroU32;

/// Pauses the first submit touching `target` after derivation (its
/// in-flight reservation is already held), until released.
struct PauseFirstSubmit {
    target: BarrierResource,
    entered: std::sync::mpsc::Sender<()>,
    release: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    paused: std::sync::atomic::AtomicBool,
}

impl PauseFirstSubmit {
    fn install(
        queue: &Queue<'_>,
        target: BarrierResource,
    ) -> (std::sync::mpsc::Receiver<()>, std::sync::mpsc::Sender<()>) {
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let pause = Arc::new(Self {
            target,
            entered: entered_tx,
            release: std::sync::Mutex::new(Some(release_rx)),
            paused: std::sync::atomic::AtomicBool::new(false),
        });
        queue
            .context
            .set_submit_hook(Some(Arc::new(move |resources| {
                if resources.contains(&pause.target)
                    && !pause.paused.swap(true, std::sync::atomic::Ordering::SeqCst)
                {
                    let release = pause
                        .release
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    let _ = pause.entered.send(());
                    if let Some(release) = release {
                        let _ = release.recv();
                    }
                }
            })));
        (entered_rx, release_tx)
    }
}

fn budget(max_submissions: u32, max_bytes: Option<u64>) -> InFlightBudget {
    InFlightBudget {
        max_submissions: NonZeroU32::new(max_submissions).expect("nonzero"),
        max_bytes,
    }
}

fn write_payload<'d>(
    device: &Device<'d>,
    target: &Buffer<'d, ScatteredKind>,
) -> Result<CommandBuffer<'d>> {
    let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
    encoder.write_buffer(&BufferSlice::whole(target), &[7u8; 64][..]);
    encoder.finish()
}

/// Over-budget `try_submit` returns the buffers untouched; after the
/// paused submission retires, retrying with them succeeds.
#[test]
fn try_submit_would_block_returns_buffers_for_retry() -> Result<()> {
    crate::test_support::with_mock_device(|device, queue| {
        queue.set_in_flight_budget(Some(budget(1, None)));
        let first_texture = test_texture(&device)?;
        let second_texture = test_texture(&device)?;
        let first =
            record_declared_texture(&device, &first_texture, TextureUse::COMPUTE_STORAGE_WRITE)?;
        let second =
            record_declared_texture(&device, &second_texture, TextureUse::COMPUTE_STORAGE_WRITE)?;
        let (entered, release) =
            PauseFirstSubmit::install(&queue, BarrierResource::Texture(first_texture.raw()));

        std::thread::scope(|scope| {
            let first_queue = queue.clone();
            let first_thread = scope.spawn(move || first_queue.submit([first]));
            entered
                .recv_timeout(Duration::from_secs(10))
                .expect("first submit must reach the post-derivation pause");

            let returned = match queue.try_submit(vec![second]) {
                Err(TrySubmitError::WouldBlock { buffers, .. }) => buffers,
                other => panic!("expected WouldBlock, got {other:?}"),
            };
            assert_eq!(returned.len(), 1);

            let _ = release.send(());
            let first_index = first_thread
                .join()
                .expect("first thread")
                .expect("first submit ok");
            queue.poll(Maintain::WaitForSubmission(first_index))?;
            queue.context.set_submit_hook(None);

            let second_index = queue
                .try_submit(returned)
                .expect("retry after retirement must succeed");
            assert!(queue.is_complete(second_index) || second_index > first_index);
            Ok(())
        })
    })
}

/// Blocking `submit` waits out the budget instead of failing.
#[test]
fn submit_waits_for_in_flight_budget() -> Result<()> {
    crate::test_support::with_mock_device(|device, queue| {
        queue.set_in_flight_budget(Some(budget(1, None)));
        let first_texture = test_texture(&device)?;
        let second_texture = test_texture(&device)?;
        let first =
            record_declared_texture(&device, &first_texture, TextureUse::COMPUTE_STORAGE_WRITE)?;
        let second =
            record_declared_texture(&device, &second_texture, TextureUse::COMPUTE_STORAGE_WRITE)?;
        let (entered, release) =
            PauseFirstSubmit::install(&queue, BarrierResource::Texture(first_texture.raw()));

        std::thread::scope(|scope| {
            let first_queue = queue.clone();
            let first_thread = scope.spawn(move || first_queue.submit([first]));
            entered
                .recv_timeout(Duration::from_secs(10))
                .expect("first submit must reach the post-derivation pause");

            let second_queue = queue.clone();
            let (second_tx, second_rx) = std::sync::mpsc::channel();
            let second_thread = scope.spawn(move || {
                let _ = second_tx.send(second_queue.submit([second]).map(|_| ()));
            });
            assert!(
                second_rx.recv_timeout(Duration::from_millis(300)).is_err(),
                "second submit must wait while the budget is exhausted"
            );

            let _ = release.send(());
            let _ = first_thread
                .join()
                .expect("first thread")
                .expect("first submit ok");
            second_rx
                .recv_timeout(Duration::from_secs(10))
                .expect("second submit must complete after the first retires")
                .expect("second submit ok");
            second_thread.join().expect("second thread");
            queue.context.set_submit_hook(None);
            Ok(())
        })
    })
}

/// Payload bytes count against `max_bytes`: an oversize single
/// submission is admitted alone, but a second payload blocks.
#[test]
fn try_submit_payload_bytes_count_against_budget() -> Result<()> {
    crate::test_support::with_mock_device(|device, queue| {
        queue.set_in_flight_budget(Some(budget(16, Some(8))));
        let target = buffer(&device)?;
        let first = write_payload(&device, &target)?;
        let second = write_payload(&device, &target)?;
        let (entered, release) =
            PauseFirstSubmit::install(&queue, BarrierResource::Buffer(target.raw()));

        std::thread::scope(|scope| {
            let first_queue = queue.clone();
            let first_thread = scope.spawn(move || first_queue.submit([first]));
            entered
                .recv_timeout(Duration::from_secs(10))
                .expect("first submit must reach the post-derivation pause");

            match queue.try_submit(vec![second]) {
                Err(TrySubmitError::WouldBlock { .. }) => {}
                other => panic!("expected WouldBlock on payload bytes, got {other:?}"),
            }

            let _ = release.send(());
            let _ = first_thread
                .join()
                .expect("first thread")
                .expect("oversize single submit ok");
            queue.context.set_submit_hook(None);
            Ok(())
        })
    })
}

/// Retained pressure is queryable; the mock destroys immediately, so
/// it reports zero, and a zero retained budget does not stall submit.
#[test]
fn retained_pressure_query_and_zero_budget() -> Result<()> {
    crate::test_support::with_mock_device(|device, queue| {
        let pressure = queue.retained_pressure();
        assert_eq!(pressure.pending_count, 0);
        assert_eq!(pressure.pending_bytes, 0);
        assert_eq!(pressure.oldest, None);

        queue.set_retained_budget(Some(RetainedBudget {
            max_bytes: Some(0),
            max_count: Some(0),
        }));
        let target = buffer(&device)?;
        submit_declared_buffer(&device, &queue, &target, BufferUse::COMPUTE_STORAGE_WRITE)?;
        drop(target);
        queue.poll(Maintain::Wait)?;
        let pressure = queue.retained_pressure();
        assert_eq!(pressure.pending_count, 0);
        assert_eq!(pressure.pending_bytes, 0);
        assert_eq!(pressure.oldest, None);
        Ok(())
    })
}
