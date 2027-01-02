# Benchmarks

Headless CPU-side benchmarks against the mock backend: no GPU, no framework (std timing only).

```sh
cargo bench --no-default-features --features mock --bench mock_encoding
cargo bench --no-default-features --features mock --bench churn
NGPU_BENCH_QUICK=1 cargo bench --no-default-features --features mock --bench mock_encoding  # smoke run
```

The `mock` feature exposes the doc-hidden `ngpu::__private::mock_device_with`; it is not public API and off by default. Building still needs the Slang toolchain (setup creates one compute pipeline, outside the timed regions). A full run takes a few seconds.

## Measured

1. **Parallel encoding throughput** — a fixed total of compute passes (bind, one declared use, push constants, dispatch) recorded across 1/2/4/8 threads, each with its own encoder and buffer. Buffers are finished and dropped, not submitted: pure recording cost and scaling. Workers spawn once per thread count and release through a barrier, excluding spawn cost.
2. **Barrier derivation cost** — pre-recorded submissions declaring N buffers (0/16/64/256/1024), submitted back to back with alternating write/read access so every resource transitions each time. This is the whole `Queue::submit` path (binding lowering, tracker clone, derivation, mock submission); `incremental_ns/resource` subtracts the 0-resource overhead to approximate per-resource derivation.

Numbers are medians of repeated rounds, for this machine and the mock only: real backends add driver work these benchmarks exclude.

3. **Resource churn** (`churn`) — 500 items/frame, one buffer per item plus
   four samplers (badges) per item created, declared, submitted, and dropped
   three frames later. Models the plugin-list frame cost; stages 1-3 of the
   refactor re-measure against this.
