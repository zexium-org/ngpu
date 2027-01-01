# Refactor baseline

Stage 0 of the refactor plan (compile-time guarantees maximized; runtime
quantities only where blatant; no ungrounded hardcoding). Baseline commit
`b2e3c0b`. Each stage updates the numbers it moves; a stage is not done
while its target count is unchanged.

## Counts

| Metric | Baseline | After stage 7 | Counted by |
| --- | ---: | ---: | --- |
| `src/` files / lines | 520 / 114,262 | 520 / 120,217 | `find src -name '*.rs'`, line sum |
| `fail_validation` sites | 48 | 40 | `grep -rn fail_validation src` |
| `NgpuError::Validation` constructions | 115 | 121 | `grep -rn 'NgpuError::Validation' src` |
| named constants in `src/` | 264 | 273 | `grep -rn 'const [A-Z_]*:' src` |
| compile-fail doctests | 4 | 14 | `cargo test --doc` (paired `no_run` counterparts) |

Already guaranteed by types (keep, covered by compile-fail doctests):
`Surface<'w>`/`SurfaceFrame<'w>` window borrow, `present(self)`,
`finish(self)`, exclusive pass borrow of the encoder.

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
`ReadbackRing` (slot count argument). The two remaining defaults are
single definitions in `runtime/instance.rs`
(`DEFAULT_BINDLESS_CAPACITY`, `DEFAULT_RETAINED_MEMORY_BUDGET`), lowered
to queried device limits where those exist (Vulkan bindless) and
overridable per device. Spec-derived values carry provenance comments:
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
- `bindless_resources.slang` keeps a standalone-compilation fallback
  equal to `DEFAULT_BINDLESS_CAPACITY`; device compilation always
  injects the effective capacity.
- Vulkan compute contexts share queues round-robin past the queried
  queue count; context/queue separation is not done.
- Adapter-stage `buffer_page_size` is a placeholder until device
  creation measures it (Vulkan sparse alignment, Metal host page,
  DX12 tile size); `Runtime::capabilities` reports the measured value.

## Churn scenario

`benches/churn.rs` (mock backend): 500 items, each frame creates 500
buffers + 2000 samplers (4 badges/item), declares all buffers in one pass,
submits, and drops the frame from 3 frames ago. Stages 1-3 re-measure
against the stage 0 measurement: 2,984 us/frame, 1,194 ns/resource
(release, mock, this machine, 2027-01-01); mock numbers
exclude driver work, so they bound CPU-side cost only. Real-device Madoka
reproduction on Windows is tracked separately and is not closed by mock
numbers.
