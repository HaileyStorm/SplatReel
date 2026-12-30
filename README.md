# SubWindSplat

SubWindSplat is a bit-exact, `#![no_std]` + `alloc` Rust port of the **WindSplat** (`WSP2`–`WSP6`, v0.6.0) lossless seekable animated splat format and codec.

- **Canonical repository:** <https://git.exil.es/algo/SubWindSplat>
- **GitHub mirror:** <https://github.com/sub-net/SubWindSplat>
- **Upstream reference:** [waltwildwest/wind-splat](https://github.com/waltwildwest/wind-splat) (`@afterthewinddev`, MIT)

## Crates

- **`sub-windsplat-core`** (`sub_windsplat_core`): `#![no_std]` + `alloc` library for the full WindSplat codec stack. It supports `WSP2` ordered and spatial streams, `WSP3` two-layer lattice coding (9-model rANS and DP planner), and `WSP4` persistent trajectory tracking (41-model context rANS). It also supports `WSP5` footprint quadtrees (100-model detail rANS) and `WSP6` 8-state batched binary rANS with `ComputeSite` / `ComputePatch` GPU feeders.
- **`sub-windsplat-cli`** (`sub-windsplat` / `wsp`): command-line tool (`pack`, `track`, `tree`, `accelerate`, `info`, `verify`, `bench`, `extract`, `unpack`, `compare`).
- **`sub-windsplat-ffi`** (`libsub_windsplat`): panic-safe C99 FFI shared and static libraries (`cdylib` + `staticlib` + `rlib`) with `include/sub_windsplat.h`, ELF `SONAME` (`libsub_windsplat.so.0`), and `pkg-config` metadata.
- **`sub-windsplat-wgpu`** (`sub_windsplat_wgpu`): portable baseline WGSL GPU compute reconstructor (`wgpu`) with multi-slot CPU↔GPU ring pipelining (`WgpuRingReconstructor`), 3-level hierarchical segmented scans, 19-bit stable LSD radix sort, last-wins `ComputePatch` replay, and zero-copy GPU output packing.
- **`sub-windsplat-wasm`** (`sub_windsplat_wasm`): pure-Rust `#![no_std]`-backed WebAssembly (`wasm-bindgen`) decoder with zero C dependencies.

## Bit-Exact Determinism and Interop

We tested SubWindSplat against upstream C++17 WindSplat `v0.6.0` on all three upstream sample streams (`showa.wsp`, `koi.wsp`, `registered.wsp`).

- **Decode bit-exactness:** decoded raw bytes match by SHA-256 across C++17 `libzstd`, SubWindSplat `zstd`, and SubWindSplat pure-Rust `ruzstd` (`#![no_std]` + `alloc`) on all three streams.
- **Encode bit-exactness:** the full 4-stage `showa` pipeline (`pack` -> `track` -> `tree` -> `accelerate`, `--level 9`) reproduces upstream `showa.wsp` byte-for-byte in both `1T` and `rayon --parallel` modes.
  - Output size: **`7,809,602` bytes**
  - SHA-256: `e5ffecdfd92faf9488c13b82e5ce0b8b9b552263ca26cb2599dbbbc8d2b41f8d`
  - Checked by both Rust `wsp verify` and upstream C++17 `wsp verify`.

## Benchmarks (SubWindSplat `v0.6.1` vs C++17 `v0.6.0`)

Measurements ran on an AMD Ryzen 9 7950X3D (Linux `x86_64`, median of 3 runs; single-thread decode pinned to one core to avoid dual-CCD migration jitter). SubWindSplat `v0.6.1` used Rust Release (`lto = "thin"`, `codegen-units = 1`, bundled `zstd-sys` 1.6.0). Upstream C++17 `v0.6.0` used GCC 14.2.0 (`-DCMAKE_BUILD_TYPE=Release`) with system `libzstd` 1.5.7. The CLI `--decoder ruzstd` path exercises the pure-Rust `#![no_std]` core decoder.

### Decode Performance

| Stream | Implementation | `verify` (time / RSS) | Seq med / p95 / max | Seq pass (RT / vs C++) | Shuffled med |
|---|---|---:|---:|---:|---:|
| **`showa.wsp`**<br>WSP6, 48 drw<br>39.04 MB -> 7.81 MB (5.00×) | C++17 (`libzstd`) | `0.31s / 16.8 MB` | `6.30 / 7.16 / 8.21 ms` | `298.2 ms` (`20.12× RT`) | `11.40 ms` |
| | **SubWindSplat (`zstd`)** | **`0.15s / 13.6 MB`** | **`2.81 / 3.16 / 4.05 ms`** | **`132.8 ms` (`45.17× RT`, `2.25×` faster)** | **`5.19 ms`** |
| | **SubWindSplat (`ruzstd`, `#![no_std]`)** | **`0.18s / 14.0 MB`** | **`3.22 / 3.62 / 4.51 ms`** | **`153.3 ms` (`39.14× RT`, `1.95×` faster)** | **`6.01 ms`** |
| **`koi.wsp`**<br>WSP2, 96 drw<br>77.56 MB -> 9.70 MB (7.99×) | C++17 (`libzstd`) | `0.21s / 5.5 MB` | `2.20 / 2.26 / 2.88 ms` | `210.8 ms` (`18.98× RT`) | `4.26 ms` |
| | **SubWindSplat (`zstd`)** | **`0.03s / 5.1 MB`** | **`0.20 / 0.26 / 0.49 ms`** | **`20.4 ms` (`195.72× RT`, `10.31×` faster)** | **`0.46 ms`** |
| | **SubWindSplat (`ruzstd`, `#![no_std]`)** | **`0.12s / 6.2 MB`** | **`0.91 / 1.06 / 1.97 ms`** | **`88.5 ms` (`45.17× RT`, `2.38×` faster)** | **`1.93 ms`** |
| **`registered.wsp`**<br>WSP6, 48 drw<br>30.22 MB -> 6.12 MB (4.94×) | C++17 (`libzstd`) | `0.22s / 11.8 MB` | `4.59 / 4.97 / 5.85 ms` | `221.7 ms` (`18.04× RT`) | `8.93 ms` |
| | **SubWindSplat (`zstd`)** | **`0.12s / 9.7 MB`** | **`2.23 / 2.35 / 2.81 ms`** | **`107.0 ms` (`37.38× RT`, `2.07×` faster)** | **`4.35 ms`** |
| | **SubWindSplat (`ruzstd`, `#![no_std]`)** | **`0.14s / 10.2 MB`** | **`2.51 / 2.65 / 3.11 ms`** | **`120.9 ms` (`33.10× RT`, `1.83×` faster)** | **`4.90 ms`** |

### 4-Stage `showa` Encode (`--level 9`)

Every run below emits the exact same `7,809,602`-byte `showa.wsp` stream (`e5ffecdf...b41f8d`). Parallel encoding (`parallel::*`, enabled via the `rayon` feature) streams in bounded GOP windows (up to 16 GOPs / 64 drawings) to keep memory bounded on long clips while parallelizing per-GOP decode, trajectory matching, multi-GOP speculative deltas, and flattened context recoding.

| Implementation | `pack` | `track` | `tree` | `accelerate` | Total | Peak RSS | Speedup vs C++17 `1T` |
|---|---:|---:|---:|---:|---:|---:|---:|
| C++17 `1T` | `1.12 s` | `2.51 s` | `0.64 s` | `0.76 s` | `5.05 s` | `33.9 MB` | `1.00×` |
| **SubWindSplat `1T`** | **`0.89 s`** | **`1.94 s`** | **`0.40 s`** | **`0.40 s`** | **`3.62 s`** | **`33.3 MB`** | **`1.40×`** |
| **SubWindSplat `rayon --parallel`** | **`0.17 s`** | **`0.27 s`** | **`0.07 s`** | **`0.07 s`** | **`0.58 s`** | **`705.8 MB`** | **`8.66×`** |

### GPU Reconstruction (`sub-windsplat-wgpu`, RTX 4080 SUPER Vulkan)

Measured headless on `showa.wsp` (48 drawings, 50,839 sites/frame, 48/48 SHA-256 bit-exact against CPU `Decoder`):

| Mode (`WgpuRingReconstructor`, 2-slot) | `validate_frame_input` | CPU submit | Overlapped readback wall | End-to-end streaming |
|---|---:|---:|---:|---:|
| `device_depth = true` (validated / trusted) | `18.4 µs` / `0 µs` | `99.2–105.5 µs` / `82.2–96.1 µs` | `284.6 µs/f` (`2.0–2.8×` vs sync) | `3.44 ms/f` / `3.13 ms/f` |
| `device_depth = false` (validated / trusted) | `13.3 µs` / `0 µs` | `102.1–119.0 µs` / `74.4–89.5 µs` | `317.9 µs/f` (`2.5×` vs sync) | `3.21 ms/f` |

## `#![no_std]` + `alloc` and Feature Matrix

`sub-windsplat-core` compiles without the Rust standard library. You can pair it with the pure-Rust `ruzstd` decoder for bare-metal or WebAssembly builds, or enable `zstd` and `rayon` for native multi-core encoding.

### Cargo Features (`sub-windsplat-core`)

| Feature | Default | Description |
|---|---|---|
| `std` | yes | Adds `std::fs::File` / `Write + Seek` adapters and `crc32fast/std` |
| `zstd` | yes | Native `libzstd` backend (`ZstdCodec`) via `zstd-safe` for encode and decode |
| `ruzstd` | no | Pure-Rust `#![no_std]` Zstandard decoder (`RuzstdDecoder`, zero C code) |
| `rayon` | no | Deterministic GOP-windowed data-parallel encoding (`parallel::*`, requires `zstd` + `rayon`), bit-exact with `1T` |

### Target and Build Matrix

| Profile | Cargo flags | Targets / Notes |
|---|---|---|
| Minimal `#![no_std]` + `alloc` | `--no-default-features` | Bring your own Zstandard backend with zero C code |
| Pure-Rust `#![no_std]` decode | `--no-default-features --features ruzstd` | Verified on `x86_64-unknown-none`, `wasm32-unknown-unknown`, and host targets |
| Default native (`std` + `libzstd`) | *(default)* | Fast native encode and decode via `zstd-safe` |
| Parallel native encoder | `--features zstd,rayon` | Multi-core deterministic encode (`pack`, `track`, `tree`, `accelerate`) |

```bash
# Check bare-metal and WebAssembly no_std targets
cargo check --no-default-features -p sub-windsplat-core
cargo check --no-default-features --features ruzstd -p sub-windsplat-core --target x86_64-unknown-none
cargo check --no-default-features --features ruzstd -p sub-windsplat-core --target wasm32-unknown-unknown

# Check native encode + parallel feature set
cargo check --features zstd,rayon -p sub-windsplat-core
```

## CLI Quick Start

Build the `wsp` CLI in release mode:

```bash
cargo build --release -p sub-windsplat-cli
```

Inspect, check, and benchmark a stream with either `zstd` (default) or pure-Rust `ruzstd`:

```bash
wsp info showa.wsp
wsp verify showa.wsp
wsp verify --decoder ruzstd showa.wsp
wsp bench showa.wsp
wsp bench --decoder ruzstd showa.wsp
```

Run the full `WSP3` -> `WSP6` pipeline (add `--parallel` on each stage for bit-exact multi-core encoding):

```bash
wsp pack out3.wsp --stride 16 --grid 1280 800 --lattice --group 4 --motion --level 9 --parallel --timeline timeline.tsv
wsp track out3.wsp out4.wsp --level 9 --parallel
wsp tree out4.wsp out5.wsp --level 9 --parallel
wsp accelerate out5.wsp out6.wsp --level 9 --parallel
```

## Debian Packages & C99 FFI

Release tags publish three Debian packages:

- **`sub-windsplat`**: `/usr/bin/sub-windsplat` CLI binary and documentation.
- **`libsubwindsplat0`**: shared C99 FFI runtime library (`libsub_windsplat.so.0`, `Multi-Arch: same`).
- **`libsubwindsplat-dev`**: `/usr/include/sub_windsplat.h`, static archive `libsub_windsplat.a`, development symlink, and `sub-windsplat.pc`.

Compile and link a C99 program against the installed library with `pkg-config`:

```bash
cc -std=c99 -Wall -Wextra -Werror -pedantic my_app.c $(pkg-config --cflags --libs sub-windsplat) -o my_app
```

## Acknowledgements

SubWindSplat is a bit-exact Rust port of the **WindSplat** format and codec designed by [`@afterthewinddev`](https://github.com/afterthewinddev) and the [WindSplat contributors](https://github.com/waltwildwest/wind-splat). Thank you to the upstream WindSplat team for publishing the `WSP2`–`WSP6` format, reference codec, and sample streams under the MIT license.

## License

MIT — see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
