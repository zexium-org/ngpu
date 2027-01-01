mod lifecycle;
mod query;
mod timeline;

#[expect(unused_imports)]
pub(super) use lifecycle::{VulkanContextDestroyWork, teardown_submission_context};
pub(super) use lifecycle::{create, destroy_device_owner, detach_for_destroy};
pub(super) use query::{
    context_device, destroy_attribution_context, reclamation_requirements,
    slot_fallback_requirements,
};
#[expect(unused_imports)]
pub(super) use query::{
    reclamation_barrier, reclamation_barrier_for_context, reclamation_requirements_all_contexts,
    sole_context_on_device,
};
#[expect(unused_imports)]
pub(super) use timeline::advance_timeline_retired;
pub(super) use timeline::{
    device_retired, owner_timeline_semaphore, register_timeline_wait_target,
    reserve_device_owner_timeline_locked, wait_until_device_seq_at_least,
    wait_until_owner_seq_at_least,
};
