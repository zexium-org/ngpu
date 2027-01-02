use super::super::derive::derive_barriers;
use super::*;

/// Pauses the first submit touching `target` after derivation, forcing
/// the derive-before-backend interleaving; later submits pass.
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

/// Derivation order must match backend order for same-resource submits;
/// the read submit must not overtake the paused write submit.
#[test]
fn concurrent_same_texture_submits_keep_derivation_order() -> Result<()> {
    crate::test_support::with_mock_device(|device, queue| {
        let texture = test_texture(&device)?;
        let write = record_declared_texture(&device, &texture, TextureUse::COMPUTE_STORAGE_WRITE)?;
        let read = record_declared_texture(&device, &texture, TextureUse::COMPUTE_SHADER_READ)?;
        let (entered, release) =
            PauseFirstSubmit::install(&queue, BarrierResource::Texture(texture.raw()));

        std::thread::scope(|scope| {
            let write_queue = queue.clone();
            let (write_tx, write_rx) = std::sync::mpsc::channel();
            let write_thread = scope.spawn(move || {
                let _ = write_tx.send(
                    write_queue
                        .submit([write])
                        .map(|_| ())
                        .map_err(|error| error.to_string()),
                );
            });
            entered
                .recv_timeout(Duration::from_secs(10))
                .expect("write submit must reach the post-derivation pause");

            let read_queue = queue.clone();
            let (read_tx, read_rx) = std::sync::mpsc::channel();
            let read_thread = scope.spawn(move || {
                let _ = read_tx.send(
                    read_queue
                        .submit([read])
                        .map(|_| ())
                        .map_err(|error| error.to_string()),
                );
            });
            // Completion here means the read overtook (pre-fix behavior).
            let overtook = read_rx.recv_timeout(Duration::from_millis(300)).ok();
            let _ = release.send(());
            let write_result = write_rx
                .recv_timeout(Duration::from_secs(10))
                .expect("write submit must complete after release");
            let did_overtake = overtook.is_some();
            let read_result = overtook.unwrap_or_else(|| {
                read_rx
                    .recv_timeout(Duration::from_secs(10))
                    .expect("read submit must complete after the write submit")
            });
            write_thread.join().expect("write thread");
            read_thread.join().expect("read thread");
            queue.context.set_submit_hook(None);
            assert!(
                !did_overtake,
                "read submit overtook the earlier-derived write submit"
            );
            write_result.expect("write submit ok");
            read_result.expect("read submit ok");
            Ok(())
        })
    })
}

/// Per-resource serialization must not block disjoint submits.
#[test]
fn concurrent_disjoint_texture_submits_still_overlap() -> Result<()> {
    crate::test_support::with_mock_device(|device, queue| {
        let paused_texture = test_texture(&device)?;
        let other_texture = test_texture(&device)?;
        let write =
            record_declared_texture(&device, &paused_texture, TextureUse::COMPUTE_STORAGE_WRITE)?;
        let other =
            record_declared_texture(&device, &other_texture, TextureUse::COMPUTE_STORAGE_WRITE)?;
        let (entered, release) =
            PauseFirstSubmit::install(&queue, BarrierResource::Texture(paused_texture.raw()));

        std::thread::scope(|scope| {
            let write_queue = queue.clone();
            let (write_tx, write_rx) = std::sync::mpsc::channel();
            let write_thread = scope.spawn(move || {
                let _ = write_tx.send(
                    write_queue
                        .submit([write])
                        .map(|_| ())
                        .map_err(|error| error.to_string()),
                );
            });
            entered
                .recv_timeout(Duration::from_secs(10))
                .expect("write submit must reach the post-derivation pause");

            let other_queue = queue.clone();
            let (other_tx, other_rx) = std::sync::mpsc::channel();
            let other_thread = scope.spawn(move || {
                let _ = other_tx.send(
                    other_queue
                        .submit([other])
                        .map(|_| ())
                        .map_err(|error| error.to_string()),
                );
            });
            let other_result = other_rx.recv_timeout(Duration::from_secs(10));
            let _ = release.send(());
            let write_result = write_rx
                .recv_timeout(Duration::from_secs(10))
                .expect("paused submit must complete after release");
            write_thread.join().expect("write thread");
            other_thread.join().expect("other thread");
            queue.context.set_submit_hook(None);
            other_result
                .expect("disjoint submit must complete while the first is paused")
                .expect("disjoint submit ok");
            write_result.expect("paused submit ok");
            Ok(())
        })
    })
}

/// After destroy-time forget, a reused handle derives no stale barrier
/// but still derives its own write->read barrier.
#[test]
fn derive_after_forget_treats_reused_handle_as_fresh() -> Result<()> {
    let resource = BarrierResource::Buffer(crate::handles::BufferHandle::from_raw(7));
    let declared = |usage| {
        vec![GraphCommand::Compute(GpuCommand::DeclaredUses(vec![
            DeclaredUse { resource, usage },
        ]))]
    };
    let barriers = |commands: &[GraphCommand]| match commands {
        [GraphCommand::Compute(GpuCommand::ResourceBarrier(list)), ..] => list.clone(),
        _ => Vec::new(),
    };
    let mut tracker = UsageTracker::new();
    tracker.record_implicit_use(&resource, Usage::COMPUTE_STORAGE_WRITE);
    tracker.submit_boundary();
    // Destroy request forgets; handle is then reused.
    tracker.forget(&resource);
    let derived = derive_barriers(declared(Usage::COMPUTE_STORAGE_READ), &mut tracker)?;
    assert!(
        barriers(&derived).is_empty(),
        "fresh incarnation must not get a stale-before barrier: {derived:?}"
    );
    tracker.submit_boundary();
    let derived = derive_barriers(declared(Usage::COMPUTE_STORAGE_WRITE), &mut tracker)?;
    let list = barriers(&derived);
    assert_eq!(list.len(), 1, "own read->write barrier must be derived");
    assert_eq!(list[0].before, Usage::COMPUTE_STORAGE_READ);
    assert_eq!(list[0].after, Usage::COMPUTE_STORAGE_WRITE);
    Ok(())
}

/// Last-reference drop forgets the handle in every context tracker.
#[test]
fn destroy_forgets_tracker_in_all_contexts() -> Result<()> {
    let runtime = (*crate::test_support::mock_runtime()).clone();
    crate::test_support::with_device(runtime.clone(), |device, queue| {
        crate::test_support::with_device(runtime, |_device2, queue2| {
            let target = buffer(&device)?;
            let raw = BarrierResource::Buffer(target.raw());
            submit_declared_buffer(&device, &queue, &target, BufferUse::COMPUTE_STORAGE_WRITE)?;
            // The second brand cannot submit the first device's buffer;
            // seed its context tracker with the same raw handle directly
            // to observe the destroy-time forget broadcast.
            {
                let mut tracker = queue2.context.lock_usage_tracker();
                tracker.record_implicit_use(&raw, Usage::COMPUTE_STORAGE_WRITE);
                tracker.submit_boundary();
            }
            assert_eq!(
                queue.context.lock_usage_tracker().synced_usage(&raw),
                Some(Usage::COMPUTE_STORAGE_WRITE)
            );
            assert_eq!(
                queue2.context.lock_usage_tracker().synced_usage(&raw),
                Some(Usage::COMPUTE_STORAGE_WRITE)
            );
            drop(target);
            assert_eq!(queue.context.lock_usage_tracker().synced_usage(&raw), None);
            assert_eq!(queue2.context.lock_usage_tracker().synced_usage(&raw), None);

            let texture = device.create_texture(
                SlotPolicy::Wait,
                &TextureDesc {
                    label: None,
                    extent: Extent2D::new(
                        crate::types::nonzero_u32::<4>(),
                        crate::types::nonzero_u32::<4>(),
                    ),
                    kind: DirectKind {
                        format: StorageFormat::Rgba8Unorm,
                    },
                    flags: TextureFlags::empty(),
                    mip_levels: MipLevels::ONE,
                },
            )?;
            let raw = BarrierResource::Texture(texture.raw());
            submit_declared_texture(&device, &queue, &texture, TextureUse::COMPUTE_STORAGE_WRITE)?;
            assert!(
                queue
                    .context
                    .lock_usage_tracker()
                    .synced_usage(&raw)
                    .is_some()
            );
            drop(texture);
            assert_eq!(queue.context.lock_usage_tracker().synced_usage(&raw), None);
            Ok(())
        })
    })
}

/// Submit retains keepalives through derivation despite user drop.
#[test]
fn submit_after_user_drop_still_derives_needed_barrier() -> Result<()> {
    crate::test_support::with_mock_device(|device, queue| {
        let target = buffer(&device)?;
        submit_declared_buffer(&device, &queue, &target, BufferUse::COMPUTE_STORAGE_WRITE)?;
        let mut encoder = device.create_command_encoder(&CommandEncoderDesc { label: None });
        {
            let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
            let mut pass = pass.set_pipeline(&pipeline(&device)?);
            pass.declare_uses(&[ResourceUse::buffer(&target, BufferUse::COMPUTE_SHADER_READ)]);
            pass.dispatch_workgroups(
                crate::types::WorkgroupCount::ONE,
                crate::types::WorkgroupCount::ONE,
                crate::types::WorkgroupCount::ONE,
            );
        }
        let recorded = encoder.finish()?;
        drop(target);
        // Mock validation rejects the read if the barrier was skipped.
        let _ = queue.submit([recorded])?;
        Ok(())
    })
}

/// `read_buffer` staging is forgotten when freed.
#[test]
fn read_buffer_forgets_freed_staging() -> Result<()> {
    crate::test_support::with_mock_device(|device, queue| {
        let source = buffer(&device)?;
        let mut out = [0u8; 16];
        queue.read_buffer(&source, 0, &mut out)?;
        let tracker = queue.context.lock_usage_tracker();
        assert_eq!(
            tracker.synced_usage(&BarrierResource::Buffer(source.raw())),
            Some(Usage::COPY_READ)
        );
        assert_eq!(tracker.len(), 1, "freed staging handle still tracked");
        Ok(())
    })
}

/// Borrowed color clone drop must not forget; target drop must.
#[cfg(feature = "graphics")]
#[test]
fn render_target_destroy_forgets_color_texture() -> Result<()> {
    use crate::api::pipeline::RenderTargetDesc;
    crate::test_support::with_mock_device(|device, queue| {
        let target = device.create_render_target(
            SlotPolicy::Wait,
            &RenderTargetDesc {
                label: None,
                extent: Extent2D::new(
                    crate::types::nonzero_u32::<4>(),
                    crate::types::nonzero_u32::<4>(),
                ),
                color_formats: [RenderFormat::Rgba8Unorm],
                depth: None,
                sample_count: crate::types::SampleCount::X1,
            },
        )?;
        let texture = target.texture(0)?;
        let raw = BarrierResource::Texture(texture.raw());
        submit_declared_texture(&device, &queue, &texture, TextureUse::COMPUTE_SHADER_READ)?;
        assert!(
            queue
                .context
                .lock_usage_tracker()
                .synced_usage(&raw)
                .is_some()
        );
        drop(texture);
        assert!(
            queue
                .context
                .lock_usage_tracker()
                .synced_usage(&raw)
                .is_some(),
            "borrowed clone drop must not forget a live handle"
        );
        drop(target);
        assert_eq!(queue.context.lock_usage_tracker().synced_usage(&raw), None);
        Ok(())
    })
}
