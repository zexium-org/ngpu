# Refactor baseline

Stage 0 of the refactor plan (compile-time guarantees maximized; runtime
quantities only where blatant; no ungrounded hardcoding). Baseline commit
`b2e3c0b`. Each stage updates the numbers it moves; a stage is not done
while its target count is unchanged.

## Counts

Measured at baseline; counting commands are part of the definition.

| Metric | Baseline | Counted by |
| --- | ---: | --- |
| `src/` files / lines | 520 / 114,262 | `find src -name '*.rs'`, line sum |
| `fail_validation` sites | 48 | `grep -rn fail_validation src` |
| `NgpuError::Validation` constructions | 115 | `grep -rn 'NgpuError::Validation' src` |
| named constants in `src/` | 264 | `grep -rn 'const [A-Z_]*:' src` |
| compile-fail doctests | 4 | `cargo test --doc` (paired `no_run` counterparts) |

Already guaranteed by types (keep, covered by compile-fail doctests):
`Surface<'w>`/`SurfaceFrame<'w>` window borrow, `present(self)`,
`finish(self)`, exclusive pass borrow of the encoder.

## Hardcoded values to remove or ground

Deletion targets by stage; provenance rule in `CONTRIBUTING.md`. A constant
that cannot cite a spec, a queried device value, or a caller-supplied
descriptor belongs here until its stage removes it.

| Value | Where | Stage |
| --- | --- | --- |
| bindless capacity 16384 (5 copies: Vulkan/DX12/Metal/Slang/`SLOT_CAPACITY`) | `backend/vulkan/types/registry.rs`, `backend/dx12/types.rs`, `backend/metal/types.rs`, `backend/shared/slot.rs`, shader defines | 5 |
| DX12 sampler heap 2048 | `backend/dx12/types.rs` | 5 (spec) |
| `MAX_FRAMES_IN_FLIGHT` 3 (3 copies) | `backend/dx12/types/states.rs` et al. | 5 |
| Metal `MAX_HEAP_SIZE` 1 GiB, overflow heaps 16 | `backend/metal/types.rs` | 4 |
| frame table stride 32768, 8 rows | `frame_table.rs` | 4 |
| dispatch resources 24 | graphics link | 4 |
| ray payload 128 | RT pipeline | 4 |
| timeline/fence timeouts 5 s, Metal 60/120/300 s | submit/wait paths | 4 |
| `DEFAULT_WORKGROUP` [64,1,1] | `backend/metal/compute.rs` | 4 |
| swapchain initial extent 800x600 | `backend/vulkan/surface/swapchain.rs` | 4 |
| `MIN_STORAGE_BINDING_RANGE` 4096 | binding validation | 4 |
| retained staging 64 MiB, slot heaps 64/256 MiB | staging/heap pools | 5 (budget) |
| staging chunk 256 KiB, DX12 upload chunk 16 MiB, Metal heap 64/16 MiB | `backend/dx12/buffer/write.rs` et al. | 5 (growth) |
| readback slots 3, submission queue 128 | readback/worker | 5 |
| compute queue cap 8, RTV/DSV heap 256 | device setup | 5 |

Spec-derived values kept with provenance comments (stage 5): color targets
8, dispatch 65535/dim, trace total 2^30, Metal texture extent 16384 and
vertex stride 2048, depth row alignment 256, DX12 tile 64 KiB.

## Churn scenario

`benches/churn.rs` (mock backend): 500 items, each frame creates 500
buffers + 2000 samplers (4 badges/item), declares all buffers in one pass,
submits, and drops the frame from 3 frames ago. Stages 1-3 re-measure
against the stage 0 measurement: 2,984 us/frame, 1,194 ns/resource
(release, mock, this machine, 2027-01-01); mock numbers
exclude driver work, so they bound CPU-side cost only. Real-device Madoka
reproduction on Windows is tracked separately and is not closed by mock
numbers.
