# SplatReel on NVIDIA GPUs

Use the ordered profile to transform byte planes in parallel on CUDA.
It accepts either record size and writes standard SRL1. The default CPU
profile usually makes smaller files. Compare the [measured sizes, transfer
costs and speeds](../bench/desktop.md) before choosing a profile.

## CLI

Build the optional CUDA feature on a system with Rust and a C compiler.
The executable loads the NVIDIA driver and CUDA Toolkit's NVRTC library
at runtime. NVRTC compiles the [kernels](../crates/splatreel-cuda/src/ordered.cu)
for the selected device's compute capability. The CLI uses device zero.
See the [CPU instructions](../README.md#pack-existing-splats) for timeline
and input formats. Choose new output paths for each command.

```sh
cargo build --release --locked -p sub-windsplat-cli --features cuda --bin splatreel
sr=target/release/splatreel
"$sr" --threads 12 --cuda encode source.wsp movie.sreel
"$sr" --threads 12 --cuda pack other.sreel 32 1280 720 24/1 12 timeline.tsv
"$sr" --cuda verify movie.sreel source.wsp
"$sr" --threads 12 --cuda unpack movie.sreel decoded
"$sr" --threads 12 --cuda bench source.wsp 9
```

The regular CPU build reads these files. Use `--ordered` to author them
on a CPU. A CUDA reader can also open adaptive, human and best files.
Literal, repeated and specialized packets use the CPU decoder. The CLI
prints actual counts. A small seek can be much faster on the CPU because
it avoids allocating and copying a batch.

## Two clips at once

Encode one WSP input while unpacking a different SplatReel file. The
first example uses adaptive CPU compression, so it can produce a smaller
file while a renderer reads an ordered clip. The second writes an
ordered file on CUDA and gives the CPU a separate clip to decode.

```sh
"$sr" --threads 12 duplex cpu-encode input.wsp small.sreel movie.sreel frames-a
"$sr" --threads 12 duplex cuda-encode input.wsp fast.sreel small.sreel frames-b
"$sr" --threads 12 duplex-bench cpu-encode input.wsp movie.sreel 15
"$sr" --threads 12 duplex-bench --cpu-workers 10 cuda-encode input.wsp small.sreel 15
```

`--threads` sets the combined Rayon budget. The default split estimates
the work from the two raw sizes and allows more time for adaptive encoding.
`--cpu-workers K` assigns K workers to the CPU operation and leaves the
remainder for Zstandard, checking and other CUDA host work. Each operation
needs at least one worker. Benchmarking excludes disk I/O and WSP
conversion. It compares concurrent execution against sequential runs using
both the split and the full pool. See [browser duplex](webgpu.md#render-directly-on-the-device)
for the corresponding WebGPU operations.

## Keeping records on the device

Reuse one [CudaCodec](../crates/splatreel-cuda/src/lib.rs) for a series of
operations. The host selects predictors, decompresses or compresses with
Zstandard, and validates the file structure. CUDA transposes byte lanes,
applies or undoes spatial and temporal prediction, and combines partial
scans across 256-record tiles. For a range beginning at a delta the
reader fetches its key first. Only requested drawings reach the callback.

- `visit` returns checked bytes to the host in drawing order.
- `visit_device` checks the reconstruction on the GPU, transfers one
  checksum per tile and verifies every drawing in the batch before
  exposing a device view. Enqueue the consumer on the supplied stream
  inside the callback. Copy the view if it must outlive the callback.
  Other packet types are decoded on the CPU and uploaded for the same
  consumer.
- `set_overlap(false)` restricts staging to one pinned input and output
  pair. By default the next input can be prepared during the current GPU
  pass. The slabs grow on demand to 64 MiB each. A second pair costs
  at most another 128 MiB of pinned host memory. Live inputs, compressed
  output, scratch buffers and device memory are separate.
- `take_stats` returns cumulative transfer and kernel event times and
  resets them. Measure wall time around the application call as well.
  Stream intervals can overlap host work. Benchmark setup includes
  opening the driver and compiling the kernels. First-use allocation and
  warm timings are reported separately.

The [device test](../crates/splatreel-cuda/tests/resident.rs) compares the
actual record spans with independently prepared CPU inputs and checks
corruption handling. Run it on a CUDA machine with
`cargo test --locked -p splatreel-cuda --test resident -- --ignored`.
