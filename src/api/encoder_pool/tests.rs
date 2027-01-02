use super::*;
use crate::api::device::{Queue, SlotPolicy};
use crate::api::encoder::{CommandEncoderDesc, ComputePassDesc};
use crate::api::pipeline::AnySignature;
use crate::api::pipeline::{ComputePipeline, ComputePipelineDesc};
use crate::api::resource::{
    Buffer, BufferDesc, BufferSlice, BufferUsage, MemoryPlacement, ResourceAccess, ScatteredKind,
};
use crate::api::shader::{ComputeStage, ShaderDesc};

fn fixture<R>(f: impl for<'d> FnOnce(Device<'d>, Queue<'d>) -> R) -> R {
    crate::test_support::with_mock_device(f)
}

fn budget(max_retained_encoders: usize, max_reserved_entries: usize) -> EncoderPoolBudget {
    EncoderPoolBudget {
        max_retained_encoders,
        max_reserved_entries,
    }
}

fn buffer<'d>(device: &Device<'d>) -> Buffer<'d, ScatteredKind> {
    device
        .create_buffer(
            SlotPolicy::Wait,
            &BufferDesc {
                label: None,
                size: crate::types::nonzero_u64::<64>(),
                kind: ScatteredKind {
                    element_stride: Some(crate::types::nonzero_u32::<4>()),
                    placement: MemoryPlacement::DeviceLocal,
                },
                usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            },
        )
        .expect("buffer")
}

fn record_clears<'d>(
    encoder: &mut PooledEncoder<'d>,
    buffer: &Buffer<'d, ScatteredKind>,
    count: usize,
) {
    for _ in 0..count {
        encoder.clear_buffer(&BufferSlice::whole(buffer).try_aligned::<4>().unwrap());
    }
}

#[test]
fn finish_records_peak_and_next_acquire_reserves_it() {
    fixture(|device, _queue| {
        let pool = EncoderPool::new(&device, budget(1, usize::MAX));
        let buffer = buffer(&device);

        let mut first = pool.acquire(&CommandEncoderDesc { label: None });
        assert_eq!(first.reserved_commands(), 0, "no peak yet");
        record_clears(&mut first, &buffer, 40);
        let _ = first.finish().expect("finish");
        assert_eq!(pool.stats().peak_commands, 40);

        // A smaller recording does not shrink the reservation.
        let mut second = pool.acquire(&CommandEncoderDesc { label: None });
        assert!(
            second.reserved_commands() >= 40,
            "reserved {} for peak 40",
            second.reserved_commands()
        );
        record_clears(&mut second, &buffer, 3);
        let _ = second.finish().expect("finish");
        assert_eq!(pool.stats().peak_commands, 40);

        let third = pool.acquire(&CommandEncoderDesc { label: None });
        assert!(third.reserved_commands() >= 40);
    });
}

#[test]
fn reservation_is_capped_by_budget() {
    fixture(|device, _queue| {
        let pool = EncoderPool::new(&device, budget(1, 8));
        let buffer = buffer(&device);

        let mut first = pool.acquire(&CommandEncoderDesc { label: None });
        record_clears(&mut first, &buffer, 40);
        let _ = first.finish().expect("finish");
        assert_eq!(pool.stats().peak_commands, 40, "peak is uncapped");

        let second = pool.acquire(&CommandEncoderDesc { label: None });
        assert_eq!(second.reserved_commands(), 8, "reservation is capped");
    });
}

#[test]
fn dropped_encoder_is_retained_and_reused_within_budget() {
    fixture(|device, _queue| {
        let pool = EncoderPool::new(&device, budget(1, usize::MAX));
        let buffer = buffer(&device);

        let mut first = pool.acquire(&CommandEncoderDesc { label: None });
        record_clears(&mut first, &buffer, 40);
        drop(first);
        assert_eq!(pool.stats().retained_encoders, 1);
        assert_eq!(pool.stats().peak_commands, 0, "unfinished records no peak");

        // Reused encoder keeps the capacity it grew to.
        let second = pool.acquire(&CommandEncoderDesc { label: None });
        assert_eq!(pool.stats().retained_encoders, 0);
        assert!(second.reserved_commands() >= 40);
        drop(second);
        assert_eq!(pool.stats().retained_encoders, 1);
    });
}

#[test]
fn retained_budget_bounds_idle_encoders() {
    fixture(|device, _queue| {
        let pool = EncoderPool::new(&device, budget(0, usize::MAX));
        drop(pool.acquire(&CommandEncoderDesc { label: None }));
        assert_eq!(pool.stats().retained_encoders, 0);

        let pool = EncoderPool::new(&device, budget(1, usize::MAX));
        let first = pool.acquire(&CommandEncoderDesc { label: None });
        let second = pool.acquire(&CommandEncoderDesc { label: None });
        drop(first);
        drop(second);
        assert_eq!(pool.stats().retained_encoders, 1);
    });
}

fn pipeline<'d>(device: &Device<'d>) -> ComputePipeline<'d, AnySignature> {
    let shader = device
        .create_shader_as::<ComputeStage>(&ShaderDesc {
            label: None,
            source: "import ngpu_std;\n[ngpu_compute]\n[numthreads(1, 1, 1)]\n\
                     void cs_main(Scattered<uint> data, ThreadId id) {}",
            gpu_types: &[],
        })
        .expect("shader");
    device
        .create_compute_pipeline(
            (),
            None,
            &ComputePipelineDesc {
                label: None,
                shader: &shader,
            },
        )
        .expect("pipeline")
}

/// Record one dispatch applying `set`; returns the finished
/// command count via the pool peak of a fresh pool.
fn applied_commands<'d>(
    device: &Device<'d>,
    pipeline: &ComputePipeline<'d, AnySignature>,
    set: &BindingSet<'d, 2>,
) -> usize {
    let pool = EncoderPool::new(device, budget(0, usize::MAX));
    let mut encoder = pool.acquire(&CommandEncoderDesc { label: None });
    {
        let pass = encoder.begin_compute_pass(&ComputePassDesc { label: None });
        let mut pass = pass.set_pipeline(pipeline);
        pass.set_binding_set(set);
        pass.dispatch_workgroups(
            crate::types::WorkgroupCount::ONE,
            crate::types::WorkgroupCount::ONE,
            crate::types::WorkgroupCount::ONE,
        );
    }
    let _ = encoder.finish().expect("finish");
    pool.stats().peak_commands
}

#[test]
fn binding_set_updates_and_applies() {
    fixture(|device, _queue| {
        let pipeline = pipeline(&device);
        let first = buffer(&device);
        let second = buffer(&device);
        let first_id = first.bindless_id(ResourceAccess::ReadWrite).expect("id");
        let second_id = second.bindless_id(ResourceAccess::ReadWrite).expect("id");

        let mut set = BindingSet::<2>::new();
        assert!(set.is_empty());
        assert_eq!(set.capacity(), 2);
        // Empty set records nothing: pipeline + dispatch only.
        assert_eq!(applied_commands(&device, &pipeline, &set), 2);

        set.set::<0>(first_id);
        set.set_words(PushWords::new([7u32, 9]));
        assert_eq!(set.resources(), &[first_id]);
        assert_eq!(set.words(), &[7, 9]);
        assert_eq!(set.get::<0>(), Some(first_id));
        assert_eq!(set.get::<1>(), None);
        // Binding recorded: pipeline + bind + dispatch.
        assert_eq!(applied_commands(&device, &pipeline, &set), 3);

        // Slot update and clear compact in slot order.
        assert!(set.set_at(1, second_id));
        assert!(!set.set_at(2, second_id), "out of range rejected");
        assert_eq!(set.resources(), &[first_id, second_id]);
        set.clear::<0>();
        assert_eq!(set.resources(), &[second_id]);
        assert_eq!(set.len(), 1);
        assert_eq!(applied_commands(&device, &pipeline, &set), 3);

        set.clear_all();
        assert!(set.is_empty());
        assert_eq!(applied_commands(&device, &pipeline, &set), 2);
    });
}

#[test]
fn binding_set_from_ids_applies_without_words() {
    fixture(|device, _queue| {
        let pipeline = pipeline(&device);
        let buffer = buffer(&device);
        let id = buffer.bindless_id(ResourceAccess::ReadWrite).expect("id");
        let set = BindingSet::from_ids([id, id]);
        assert_eq!(set.len(), 2);
        assert_eq!(set.words(), &[] as &[u32]);
        assert_eq!(applied_commands(&device, &pipeline, &set), 3);
    });
}
