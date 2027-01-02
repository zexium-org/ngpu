# Refactor baseline

Stage 0 of the refactor plan (compile-time guarantees maximized; runtime
quantities only where blatant; no ungrounded hardcoding). Baseline commit
`b2e3c0b`. Each stage updates the numbers it moves; a stage is not done
while its target count is unchanged.

## Counts

| Metric | Baseline | After deletion stage | Counted by |
| --- | ---: | ---: | --- |
| `src/` files / lines | 520 / 114,262 | 529 / 124,994 | `find src -name '*.rs'`, line sum |
| `fail_validation` sites | 48 | 52 | `grep -rn fail_validation src` |
| `NgpuError::Validation` constructions | 115 | 119 | `grep -rn 'NgpuError::Validation' src` |
| named constants in `src/` | 264 | 315 | `grep -rn 'const [A-Z_]*:' src` |
| compile-fail doctests | 4 | 27 | `cargo test --doc` (paired `no_run` counterparts) |

Already guaranteed by types (keep, covered by compile-fail doctests):
`Surface<'w>`/`SurfaceFrame<'w>` window borrow, `present(self)`,
`finish(self)`, exclusive pass borrow of the encoder, device brand
`'d` (stage 10: two brands cannot mix or unify, the brand cannot
escape `Device::with`), and the surface frame's mutable borrow (no
second frame, resize, or present-mode change while a frame is alive).

## Stage 8 outcome

Stage 8 (kind typing and signature types): `Buffer<K>` / `Texture<K>`
kind markers with legal-only `read_id` / `write_id` forms,
`BindlessId<C, A>` category/access markers with explicit `erase()`,
`ComputePipeline<Sig>` signature proof checked once at creation
(typed `set_bindings_typed` runs no category/access branches; the
erased path keeps record-time validation, so the branch is removed
from the typed path, not from the code), `BufferUse` / `TextureUse`
barrier vocabulary with legacy `Access`/`Stage` aliases and
`Usage::validate`/`resolved` deleted, `Blas<S>` / `Tlas<S>` typestate
with `InstanceCustomIndex` (24-bit), range proof types
(`BufferSlice`, `TextureRegion`, `AlignedOffset`, `MipLevel`), and
attachment-count proof (`AttachmentSpec<N>`, `RenderTargetN<N>`,
`RenderPipelineN<N>`, `PassProof<N>`). Compile-fail doctests 14 -> 17.

Counts rose because the typed paths are additive: erased forms remain
for heterogeneous/downstream use, and the new entry points guard
pairwise runtime facts (equal lengths, overlap, proof identity) with
new `fail_validation` sites (40 -> 51) and signature/typed-creation
mismatches with new `Validation` constructions (121 -> 130). Named
constants 273 -> 315 are mostly `BufferUse`/`TextureUse` vocabulary.
Deleting the erased paths after downstream follow-up is what removes
the remaining branches; that is not claimed here.

## Stages 6-7 outcome

Stage 6 (compile-time guarantees, small breaking changes): `#[must_use]`
on resource/pass types, sealed traits, vertex slot argument removed
with `DrawRange`, fixed-length `PushWords`, `WorkgroupCount` and
scissor types, descriptor `NonZero` fields, `#[non_exhaustive]` errors,
and `stride_of::<T>() -> NonZeroU32`. Compile-fail doctests 4 -> 10.

Stage 7 (typestate and descriptor splitting): `ShaderModule<S>` stage
markers (`Unstaged` narrowed by `view::<S>()`, sealed `ShaderStage`),
`RenderPass<'a, S>` pipeline-bound state (`NoPipeline` / `Bound<K>`,
`Raster` / `Mesh`), descriptor enums replacing flag/Option pairs
(`BufferKindDesc`, `TextureKindDesc`, `MipLevels`, `MemoryPlacement`,
`BroadcastPlacement`, `Blend`, `DepthWrite`, `AdapterSelection`),
validated `Anisotropy` / `LodRange`, `Extent2D`, const-generic plane
counts (`ExternalTextureDesc<'a, PLANES>`, `PlanarVideoFrame<PLANES>`
with `Nv12Frame` / `P010Frame` / `Yuv420pFrame`), and typed readback
(`ReadbackTicket<S>`, `ReadbackOutcome`, `ReadbackError<S>`).
Compile-fail doctests 10 -> 14; `fail_validation` sites 48 -> 40 as
invalid states became unrepresentable. Named constants rose
233 -> 273 across stages 6-7 (stage markers, validated-type bounds);
the stage 4-5 hardcoding removals above are not reverted by this.

## Hardcoded values: stage 4-5 outcome

Stages 4-5 removed or grounded: Metal heap 1 GiB / overflow 16, frame
table stride 32768 / 8 rows, dispatch resources 24, ray payload 128
(reflection-derived uniform extent), timeline/fence timeout caps,
`DEFAULT_WORKGROUP`, swapchain 800x600, `MIN_STORAGE_BINDING_RANGE`,
`SLOT_CAPACITY`, the five bindless-capacity copies, `MAX_FRAMES_IN_FLIGHT`
(3 copies), readback slots 3, submission queue 128, compute queue cap 8,
RTV/DSV heap 256 (now the D3D12 specification maximum), retained
64/256 MiB pool constants, and the staging/upload/Metal-heap chunk floors
(growth from actual length instead).

Capacities are caller-supplied through `RuntimeDescriptor`
(`bindless_capacity`, `retained_memory_budget`), `SurfaceConfig`
(`frames_in_flight`, present-mode-derived when unspecified), and
`ReadbackRing` (slot count argument). The one remaining default is
the single definition in `runtime/instance.rs`
(`DEFAULT_BINDLESS_CAPACITY`), lowered to queried device limits
where those exist (Vulkan bindless) and overridable per device.
`retained_memory_budget: None` retains nothing beyond each pool's
single-entry floor (budget 0); there is no default budget. Spec-derived values carry provenance comments:
DX12 sampler heap 2048, CBV/SRV/UAV heap 1,000,000, RTV/DSV heap 65,536,
tile 64 KiB, color targets 8, dispatch 65535/dim, trace total 2^30,
Metal texture extent 16384, vertex stride 2048, anisotropy 16, depth
row alignment 256.

Residual, explicitly not closed by stage 5:

- Retained budget is enforced per pool, not as shared device-total
  accounting; device retained total can exceed the budget by the pool
  count.
- DX12/Metal staging copy alignment stays 256 with a reason comment;
  only Vulkan derives it from
  `optimalBufferCopyOffsetAlignment`. Lowering the other two needs
  specification confirmation, not a guess.
- `bindless_resources.slang` has no capacity fallback: standalone
  Metal compilation gets `DEFAULT_BINDLESS_CAPACITY` injected by the
  compiler frontend, device compilation the effective capacity.
- Vulkan compute contexts share queues round-robin past the queried
  queue count; context/queue separation is not done.
- `buffer_page_size` is `Option<NonZeroU64>`: `None` until known
  (Vulkan sparse alignment after device creation, Metal host page,
  DX12 specification tile size); no placeholder value is reported.

## Churn scenario

`benches/churn.rs` (mock backend): 500 items, each frame creates 500
buffers + 2000 samplers (4 badges/item), declares all buffers in one pass,
submits, and drops the frame from 3 frames ago. Stages 1-3 re-measure
against the stage 0 measurement: 2,984 us/frame, 1,194 ns/resource
(release, mock, this machine, 2027-01-01); mock numbers
exclude driver work, so they bound CPU-side cost only. Real-device Madoka
reproduction on Windows is tracked separately and is not closed by mock
numbers.

## Stage 9 outcome (capacity types)

`CapacityBuffer` (capacity/len, `GrowthPolicy::{Exact, Geometric}`,
content-preserving resize via queue copy), size-class `BufferPool`
(smallest sufficient retained buffer, kind/usage exact, bucketed by
class so acquisition does not scan retained entries) and
`TexturePool::acquire_at_least` (creation rounded to the power-of-two
size class, smallest sufficient reuse), sampler interning (same
descriptor, same slot, weak retention), `PipelineCache`
(descriptor-keyed compute/render, caller-set capacity, LRU),
`EncoderPool` (peak-usage capacity reservation) and `BindingSet`
(persistent slot array + push words). Retained memory is explicit
through `RetainedBudget` (bytes and/or count) on both pools and
caller-set capacities on the caches; no library-side budget constants
were added. Eviction is least-recently-released, idle before
in-flight, settling by submission epoch.

Churn re-measurement (mock, release, this machine, 2027-01-02):
creation path 2,313 us/frame (925 ns/resource; sampler interning
already applies), pooled path 2,096 us/frame (838 ns/resource) with
148,000 pool hits / 2,000 misses over the run. The first pooled
measurement was 5,046 us/frame: pool acquisition scanned all
retained buffers and stamp dedup was linear per recording, both
superlinear at 500 items/frame; bucketing and hash-set dedup fixed
that before landing. Mock numbers exclude driver work.

## Stage 10 outcome (handles, `&mut`, branding, capability tokens)

Backend handles are distinct `NonZeroU64` newtypes (`src/handles.rs`):
kinds cannot be interchanged, zero is unrepresentable, allocation is
`alloc(&mut next)`; `SwapchainImageHandle` is the index form (image
index plus one, no allocator). Recording is exclusive: encoder and
pass methods take `&mut self`, and `Surface::begin_frame` takes
`&mut self` with the frame holding that borrow. Device identity is a
generativity brand: `Device::with` issues a fresh invariant `'d`
once per device and every resource, encoder, queue, pipeline, and
`SubmissionIndex` carries it, so cross-device mixing does not
compile and brands cannot be unified by shrinking. The erased form
is `'static` (`Device::new`, explicit `erase()`); re-entry is one
runtime identity check (`try_brand`), so identity checks remain on
erased paths only. Capability tokens (`RayQueryCap`,
`RayTracingPipelinesCap`, `MeshShadersCap`, `ExternalTextureCap`,
`AccelCap`, the last composable from either accel token) prove
feature support at creation; the token's device check runs once so
an erased token cannot authorize a different erased device, and
tokens only composed into another token have no `check` of their
own. `SurfaceTexture<'f, 'd>` exposes the acquired image with no
`Clone` and no `Texture` escape: it cannot outlive its frame, and
the remaining escapes (`bindless_id`, a recorded command buffer) are
lease-checked at record/submit time.

Counts against stage 8 (stage 9 landed in between, see below):
compile-fail doctests 17 -> 23 (brand mixing, brand unification,
brand escape, second frame, resize during frame, double present),
`NgpuError::Validation` constructions 130 -> 128 and
`fail_validation` sites unchanged at 51: branded paths removed
identity/feature branches, while erased-path `try_brand` and
capability checks added theirs back. Named constants 315 -> 325 and
`src/` 523 / 121,785 -> 528 / 125,410 include stage 9's capacity
types and the new `src/api/brand.rs`; the typed paths stay additive
until downstream follow-up deletes the erased forms, which is not
claimed here.

## Deletion stage outcome

The final audit found stages 0-10 additive: typed/branded paths
existed while erased paths stayed the default, so the runtime
branches they were meant to remove remained. This stage deletes
instead of adding:

- Erased path deleted: `Device::new`, every brand `erase()` and
  `try_brand()`. `Device::with` is the only entry point; examples,
  tests, benches, and README run inside its closure. Unit-test
  fixtures are closure-shaped too (`test_support::with_mock_device`);
  no test-only erased constructor remains.
- Identity checks deleted: `check_same_runtime` sites 12 -> 0.
  Capability tokens carry only the brand (no device field, no
  `check`). Brand-forgery constructors (`ShaderModule::from_slang*`,
  accel constructors taking `&Runtime`) are `pub(crate)`.
- Lease machinery deleted (132 lines): surface ids are
  `FrameBindlessId<'d, 'f, ..>` and surface work records only into
  `frame.create_encoder(..)`'s `FrameCommandEncoder<'d, 'f>`; the
  command buffer carries `'f`, so presenting before submitting, or
  recording surface work into an ordinary encoder, does not
  compile (compile-fail doctests). Ordinary types keep their names
  as `'static`-frame aliases (`CommandEncoder`, `BindlessId`, ...).
  No raw-slot escape remains: `BindlessId::get()` is deleted, ids
  enter push constants as typed `PushWord`s (heterogeneous tuples
  included), and `PushWords::as_slice` is crate-internal.
- Stage 2 defaults are encoder-recorded: `PlanarVideoFrame::upload`
  and `FrameSlice::write` take an encoder; the synchronous forms
  are the explicitly named `upload_sync` / `write_sync`.
- Stage 5 single definitions: bindless capacity (above), registry
  shard constants shared by the three backends, retained default
  removed (above).
- Bypasses sealed: `StructuredBufferElement` is an `unsafe trait`
  (manual impl is an explicit unsafe opt-out; `gpu_struct!` is
  unchanged for users), `PushWords::default` carries the same const
  assert as `new`, `AttachmentSpec` fields are private with
  getters, `begin_render_pass_proven` checks attachment order and
  target identity, and scissor recording requires a
  `ProvenScissor` minted by the target.
- Hollow compile-fail doctests fixed (surface lifetime arity,
  readback brand argument); compile-fail doctests 23 -> 27 with the
  surface-escape cases. A branded-path execution test runs
  create/record/submit/wait inside `Device::with` on the mock.
- `RayQueryCap` is required by `create_ray_query_compute_pipeline`
  (and its typed form); the ordinary compute path rejects
  accel-slot shaders. `AmplificationCap` gates amplification
  shader and mesh-pipeline creation.
- Ungrounded constants: `MAX_SPIN` deleted (time-budget spin),
  `ATTEMPTS` / `CHAN_CAP` x2 / `SMALL_WRITE_THRESHOLD` documented
  as heuristics correctness does not depend on.

Counts: `NgpuError::Validation` constructions 128 -> 119 and named
constants 325 -> 315 as identity/feature branches and duplicated
definitions were deleted; `fail_validation` sites 51 -> 52 (the
accel-slot rejection and PassProof order check are new, identity
failures are gone). Downstream (contixion/ephekta/Zexium/Madoka)
follow-up is not done and will break until migrated; hosted CI and
real-device verdicts are not claimed here.
