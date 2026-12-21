# Benchmarks

Headless CPU-side benchmarks against the mock backend. No GPU is used and
no benchmark framework is required (std timing only, no extra dependencies).

## Running

```sh
cargo bench --no-default-features --features mock --bench mock_encoding
```

The `mock` feature exposes the mock backend through the doc-hidden
`ngpu::__private::mock_device` entry point; it is not part of the supported
public API and is not enabled by default. Building still needs the usual
Slang toolchain availability, because the benchmark creates one compute
pipeline during setup (outside the timed regions).

A full run takes a few seconds. `NGPU_BENCH_QUICK=1` shrinks the workload
for a smoke run:

```sh
NGPU_BENCH_QUICK=1 cargo bench --no-default-features --features mock --bench mock_encoding
```

## What is measured

1. **Parallel encoding throughput** — a fixed total number of compute
   passes (pipeline bind, one declared use, push constants, dispatch) is
   recorded across 1/2/4/8 threads, each with its own encoder and buffer.
   Command buffers are finished and dropped, not submitted, so this is pure
   recording cost and how it scales. Workers are spawned once per thread
   count and released through a barrier, so spawn cost is excluded.
2. **Barrier derivation cost** — submissions declaring N buffers
   (0/16/64/256/1024) are pre-recorded outside the timed region and then
   submitted back to back, alternating write/read access so every declared
   resource transitions on every submission. This measures the whole
   `Queue::submit` path (binding lowering, usage-tracker clone and barrier
   derivation, mock-backend submission), not derivation in isolation; the
   `incremental_ns/resource` column subtracts the 0-resource submit
   overhead to approximate the per-resource derivation cost.

Numbers are medians of repeated rounds. They describe this machine and the
mock backend only: real backends add driver recording/submission work that
these benchmarks deliberately exclude.
