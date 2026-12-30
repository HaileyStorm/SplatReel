# SubWindSplat

SubWindSplat is a bit-exact, `#![no_std]` + `alloc` Rust port of the **WindSplat** (`WSP2`–`WSP6`, v0.6.0) lossless seekable animated splat format and codec.

- **Canonical repository:** <https://git.exil.es/algo/SubWindSplat>
- **GitHub mirror:** <https://github.com/sub-net/SubWindSplat>
- **Upstream reference:** [waltwildwest/wind-splat](https://github.com/waltwildwest/wind-splat) (`@afterthewinddev`, MIT)

## Crates

- **`sub-windsplat-core`** (`sub_windsplat_core`): `#![no_std]` + `alloc` library for the full WindSplat codec stack. It supports `WSP2` ordered and spatial streams, `WSP3` two-layer lattice coding (9-model rANS and DP planner), and `WSP4` persistent trajectory tracking (41-model context rANS). It also supports `WSP5` footprint quadtrees (100-model detail rANS) and `WSP6` 8-state batched binary rANS with `ComputeSite` / `ComputePatch` GPU feeders.
- **`sub-windsplat-cli`** (`wsp`): command-line tool (`pack`, `track`, `tree`, `accelerate`, `info`, `verify`, `bench`, `extract`, `unpack`, `compare`).

## Bit-Exact Determinism and Interop

We tested SubWindSplat against upstream C++17 WindSplat `v0.6.0` on all three upstream sample streams (`showa.wsp`, `koi.wsp`, `registered.wsp`).

- **Decode bit-exactness:** decoded raw bytes match by SHA-256 across C++17 `libzstd`, SubWindSplat `zstd`, and SubWindSplat pure-Rust `ruzstd` (`#![no_std]` + `alloc`) on all three streams.
- **Encode bit-exactness:** the full 4-stage `showa` pipeline (`pack` -> `track` -> `tree` -> `accelerate`, `--level 9`) reproduces upstream `showa.wsp` byte-for-byte in both `1T` and `rayon --parallel` modes.
  - Output size: **`7,809,602` bytes**
  - SHA-256: `e5ffecdfd92faf9488c13b82e5ce0b8b9b552263ca26cb2599dbbbc8d2b41f8d`
  - Checked by both Rust `wsp verify` and upstream C++17 `wsp verify`.

## Benchmarks (Rust vs C++17)

Measurements ran on an AMD Ryzen 9 7950X3D (Linux `x86_64`). SubWindSplat used Rust Release (`lto = "thin"`, `codegen-units = 1`). Upstream C++17 `v0.6.0` used GCC 14.2.0 (`-DCMAKE_BUILD_TYPE=Release`) with `libzstd` 1.5.7.

### Decode Performance

| Stream | Implementation | `verify` (time / RSS) | Seq med / p95 / max | Seq pass (RT / vs C++) | Shuffled med |
|---|---|---:|---:|---:|---:|
| **`showa.wsp`**<br>WSP6, 48 drw<br>39.04 MB -> 7.81 MB (5.00×) | C++17 (`libzstd`) | `0.33s / 17.6 MB` | `6.87 / 8.88 / 11.01 ms` | `334.4 ms` (`17.94× RT`) | `12.41 ms` |
| | **SubWindSplat (`zstd`)** | **`0.23s / 16.0 MB`** | **`4.82 / 6.66 / 8.06 ms`** | **`240.7 ms` (`24.93× RT`, `1.39×` faster)** | **`8.65 ms`** |
| | **SubWindSplat (`ruzstd`, `#![no_std]`)** | **`0.24s / 16.5 MB`** | **`5.04 / 6.58 / 7.22 ms`** | **`243.4 ms` (`24.65× RT`, `1.37×` faster)** | **`9.13 ms`** |
| **`koi.wsp`**<br>WSP2, 96 drw<br>77.56 MB -> 9.70 MB (7.99×) | C++17 (`libzstd`) | `0.21s / 5.7 MB` | `2.23 / 2.68 / 3.08 ms` | `219.4 ms` (`18.23× RT`) | `4.35 ms` |
| | **SubWindSplat (`zstd`)** | **`0.07s / 4.6 MB`** | **`0.61 / 0.84 / 0.99 ms`** | **`61.2 ms` (`65.40× RT`, `3.58×` faster)** | **`1.30 ms`** |
| | **SubWindSplat (`ruzstd`, `#![no_std]`)** | **`0.15s / 6.2 MB`** | **`1.49 / 2.44 / 2.62 ms`** | **`156.0 ms` (`25.64× RT`, `1.41×` faster)** | **`3.34 ms`** |
| **`registered.wsp`**<br>WSP6, 48 drw<br>30.22 MB -> 6.12 MB (4.94×) | C++17 (`libzstd`) | `0.27s / 11.6 MB` | `5.37 / 6.72 / 7.27 ms` | `264.1 ms` (`15.15× RT`) | `9.60 ms` |
| | **SubWindSplat (`zstd`)** | **`0.17s / 11.0 MB`** | **`3.41 / 4.73 / 5.76 ms`** | **`169.3 ms` (`23.62× RT`, `1.56×` faster)** | **`6.25 ms`** |
| | **SubWindSplat (`ruzstd`, `#![no_std]`)** | **`0.19s / 11.8 MB`** | **`3.67 / 4.37 / 5.33 ms`** | **`178.0 ms` (`22.48× RT`, `1.48×` faster)** | **`7.02 ms`** |

### 4-Stage `showa` Encode (`--level 9`)

Every run below emits the exact same `7,809,602`-byte `showa.wsp` stream (`e5ffecdf...b41f8d`).

| Implementation | `pack` | `track` | `tree` | `accelerate` | Total | Speedup vs C++17 `1T` |
|---|---:|---:|---:|---:|---:|---:|
| C++17 `1T` | `1.11 s` | `2.52 s` | `0.63 s` | `0.75 s` | `5.01 s` | `1.00×` |
| **SubWindSplat `1T`** | **`1.04 s`** | **`2.50 s`** | **`0.57 s`** | **`0.71 s`** | **`4.82 s`** | **`1.04×`** |
| **SubWindSplat `rayon --parallel`** | **`0.33 s`** | **`0.91 s`** | **`0.22 s`** | **`0.31 s`** | **`1.77 s`** | **`2.83×`** |

## `#![no_std]` + `alloc` and Feature Matrix

`sub-windsplat-core` compiles without the Rust standard library. You can pair it with the pure-Rust `ruzstd` decoder for bare-metal or WebAssembly builds, or enable `zstd` and `rayon` for native multi-core encoding.

### Cargo Features (`sub-windsplat-core`)

| Feature | Default | Description |
|---|---|---|
| `std` | yes | Adds `std::fs::File` / `Write + Seek` adapters and `crc32fast/std` |
| `zstd` | yes | Native `libzstd` backend (`ZstdCodec`) via `zstd-safe` for encode and decode |
| `ruzstd` | no | Pure-Rust `#![no_std]` Zstandard decoder (`RuzstdDecoder`, zero C code) |
| `rayon` | no | Deterministic data-parallel encoding (`parallel::*`), bit-exact with `1T` |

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

## Acknowledgements

SubWindSplat is a bit-exact Rust port of the **WindSplat** format and codec designed by [`@afterthewinddev`](https://github.com/afterthewinddev) and the [WindSplat contributors](https://github.com/waltwildwest/wind-splat). Thank you to the upstream WindSplat team for publishing the `WSP2`–`WSP6` format, reference codec, and sample streams under the MIT license.

## License

MIT — see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
