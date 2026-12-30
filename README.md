# SubWindSplat

**SubWindSplat** is a pure-Rust, `#![no_std]` + `alloc`, bit-exact re-implementation of [WindSplat](https://github.com/waltwildwest/wind-splat) (`WSP2`–`WSP6`, MIT) — the lossless, seekable animated splat container format and codec created by [`@afterthewinddev`](https://github.com/afterthewinddev).

- **100% SHA-256 bit-exact parity** with upstream C++17 WindSplat `v0.6.0` on every decoded drawing and on the full 4-stage `showa.wsp` encode (`7,809,602` bytes, `e5ffecdf...b41f8d`).
- **`10.31×` faster WSP2 decode:** `koi.wsp` drops from `2.20 ms` to **`0.20 ms/drawing`** (**`195.7×` realtime**).
- **`2.07×–2.25×` faster WSP6 decode:** `showa.wsp` runs at **`2.81 ms`** (**`45.2×` realtime**); `registered.wsp` runs at **`2.23 ms`** (**`37.4×` realtime**).
- **Pure-Rust `#![no_std]` `ruzstd` beats C++17 `libzstd` by `1.83×–2.38×`** across all three upstream streams with zero C code.
- **`8.66×` faster 4-stage parallel encode:** `5.05 s → 0.58 s` CLI (**`0.43 s` in-memory**; `1.40×` faster even single-threaded) with bounded `O(GOP)` streaming RAM.
- **`157–229 µs/frame` portable WGSL GPU compute** (`4,300+ FPS` GPU-side on RTX 4080 SUPER, 48/48 byte-exact on `showa.wsp` and `registered.wsp`, double/triple-buffered CPU↔GPU ring).
- **Bare-metal & browser ready:** compiles cleanly to `x86_64-unknown-none` (Ring-0) and `wasm32-unknown-unknown` (WebAssembly).

- **Canonical repository:** <https://git.exil.es/algo/SubWindSplat>
- **GitHub mirror:** <https://github.com/sub-net/SubWindSplat>
- **Upstream reference:** [waltwildwest/wind-splat](https://github.com/waltwildwest/wind-splat) (`@afterthewinddev`, MIT)

---

## Bit-Exact Determinism & Upstream Interop

Verified against upstream C++17 WindSplat `v0.6.0` on all three reference streams (`showa.wsp`, `koi.wsp`, `registered.wsp`):

- **Decode parity:** decoded raw record bytes match by SHA-256 across C++17 `libzstd`, SubWindSplat `zstd`, and SubWindSplat pure-Rust `ruzstd` (`#![no_std]` + `alloc`) on all three streams (`showa.wsp`, `koi.wsp`, `registered.wsp`), and across `sub-windsplat-wgpu` (both `device_depth = true` and `false`) on both `WSP6` streams (`showa.wsp`, `registered.wsp`).
- **Encode parity:** the full 4-stage `showa` pipeline (`pack` → `track` → `tree` → `accelerate`, `--level 9`) reproduces upstream `showa.wsp` byte-for-byte in both `1T` and `rayon --parallel` modes:
  - Size: **`7,809,602` bytes**
  - SHA-256: `e5ffecdfd92faf9488c13b82e5ce0b8b9b552263ca26cb2599dbbbc8d2b41f8d`
  - Verified by both Rust `wsp verify` and upstream C++17 `wsp verify`.

---

## Benchmarks

**Test system:** AMD Ryzen 9 7950X3D (Linux `x86_64`) + NVIDIA GeForce RTX 4080 SUPER (headless Vulkan). CPU numbers are medians of 3 runs; single-thread decode is pinned to one core to avoid dual-CCD migration jitter. SubWindSplat uses Rust Release (`lto = "thin"`, `codegen-units = 1`, `zstd-sys` `2.2.1+zstd.1.6.0` with bundled Zstd 1.6.0). Upstream C++17 `v0.6.0` uses GCC 14.2.0 (`-DCMAKE_BUILD_TYPE=Release`) with system `libzstd` 1.5.7. `--decoder ruzstd` exercises the pure-Rust `#![no_std]` core decoder.

### Decode Performance

| Stream | Implementation | `verify` (wall / RSS) | Seq med / p95 / max | Seq pass (RT / vs C++17) | Shuffled med |
|---|---|---:|---:|---:|---:|
| **`showa.wsp`**<br>WSP6, 48 drw<br>39.04 MB → 7.81 MB (5.00×) | C++17 (`libzstd`) | `0.31s / 16.8 MB` | `6.30 / 7.16 / 8.21 ms` | `298.2 ms` (`20.12× RT`) | `11.40 ms` |
| | **SubWindSplat (`zstd`)** | **`0.15s / 13.6 MB`** | **`2.81 / 3.16 / 4.05 ms`** | **`132.8 ms` (`45.17× RT`, `2.25×` faster)** | **`5.19 ms`** |
| | **SubWindSplat (`ruzstd`, `#![no_std]`)** | **`0.18s / 14.0 MB`** | **`3.22 / 3.62 / 4.51 ms`** | **`153.3 ms` (`39.14× RT`, `1.95×` faster)** | **`6.01 ms`** |
| **`koi.wsp`**<br>WSP2, 96 drw<br>77.56 MB → 9.70 MB (7.99×) | C++17 (`libzstd`) | `0.21s / 5.5 MB` | `2.20 / 2.26 / 2.88 ms` | `210.8 ms` (`18.98× RT`) | `4.26 ms` |
| | **SubWindSplat (`zstd`)** | **`0.03s / 5.1 MB`** | **`0.20 / 0.26 / 0.49 ms`** | **`20.4 ms` (`195.72× RT`, `10.31×` faster)** | **`0.46 ms`** |
| | **SubWindSplat (`ruzstd`, `#![no_std]`)** | **`0.12s / 6.2 MB`** | **`0.91 / 1.06 / 1.97 ms`** | **`88.5 ms` (`45.17× RT`, `2.38×` faster)** | **`1.93 ms`** |
| **`registered.wsp`**<br>WSP6, 48 drw<br>30.22 MB → 6.12 MB (4.94×) | C++17 (`libzstd`) | `0.22s / 11.8 MB` | `4.59 / 4.97 / 5.85 ms` | `221.7 ms` (`18.04× RT`) | `8.93 ms` |
| | **SubWindSplat (`zstd`)** | **`0.12s / 9.7 MB`** | **`2.23 / 2.35 / 2.81 ms`** | **`107.0 ms` (`37.38× RT`, `2.07×` faster)** | **`4.35 ms`** |
| | **SubWindSplat (`ruzstd`, `#![no_std]`)** | **`0.14s / 10.2 MB`** | **`2.51 / 2.65 / 3.11 ms`** | **`120.9 ms` (`33.10× RT`, `1.83×` faster)** | **`4.90 ms`** |

### 4-Stage `showa` Encode (`--level 9`, Exact `7,809,602` B)

Every configuration below emits the exact same `7,809,602`-byte `showa.wsp` stream (`e5ffecdf...b41f8d`). Parallel encoding (`parallel::*`, behind the `rayon` feature) streams in bounded GOP windows (up to 16 GOPs / 64 drawings), keeping working buffers `O(GOP)` (alongside the `O(N)` stream directory up to `MAX_DRAWINGS = 1,000,000`).

| Implementation | `pack` | `track` | `tree` | `accelerate` | Total | Peak RSS | vs C++17 `1T` |
|---|---:|---:|---:|---:|---:|---:|---:|
| C++17 `1T` (CLI) | `1.12 s` | `2.51 s` | `0.64 s` | `0.76 s` | `5.05 s` | `33.9 MB` | `1.00×` |
| **SubWindSplat `1T` (CLI)** | **`0.89 s`** | **`1.94 s`** | **`0.40 s`** | **`0.40 s`** | **`3.62 s`** | **`33.3 MB`** | **`1.40×`** |
| **SubWindSplat `rayon --parallel` (CLI)** | **`0.17 s`** | **`0.27 s`** | **`0.07 s`** | **`0.07 s`** | **`0.58 s`** | **`705.8 MB`** | **`8.66×`** |
| **SubWindSplat `rayon` (in-memory API)** | **`0.12 s`** | **`0.22 s`** | **`0.04 s`** | **`0.04 s`** | **`0.43 s`** | — | **`11.7×`** |

### Optimization Progression

How each engineering wave compounded while maintaining 100% SHA-256 parity:

| Milestone | `showa.wsp` decode (`zstd` med / pass) | `koi.wsp` decode (`zstd` med / pass) | `registered.wsp` decode (`zstd` med / pass) | 4-stage `showa` encode (`1T` / `--parallel` CLI) |
|---|---:|---:|---:|---:|
| **C++17 `v0.6.0`** (reference) | `6.30 ms` / `298.2 ms` (`1.00×`) | `2.20 ms` / `210.8 ms` (`1.00×`) | `4.59 ms` / `221.7 ms` (`1.00×`) | `5.05 s` / — |
| **Initial Rust port** *(unpinned)* | `4.82 ms` / `240.7 ms` | `0.61 ms` / `61.2 ms` | `3.41 ms` / `169.3 ms` | `4.82 s` / `1.77 s` (`2.83×`) |
| **SubWindSplat `v0.6.0`** *(lane-local rANS, `RANGE_RECIP`, AVX2 transpose, LSD radix)* | `3.41 ms` / `162.6 ms` (`1.83×`) | `0.33 ms` / `33.9 ms` (`6.22×`) | `2.65 ms` / `127.3 ms` (`1.74×`) | `3.86 s` / `1.37 s` (`3.68×`) |
| **SubWindSplat `v0.6.1+`** *(fused SIMD word-pred, 3-phase L1 rANS, `DecodeLookup`, Amdahl-free encode)* | **`2.81 ms` / `132.8 ms` (`2.25×`)** | **`0.20 ms` / `20.4 ms` (`10.31×`)** | **`2.23 ms` / `107.0 ms` (`2.07×`)** | **`3.62 s` / `0.58 s` (`8.66×`)** |

### Portable WGSL GPU Compute (`sub-windsplat-wgpu`, RTX 4080 SUPER Vulkan)

Measured headless on real `WSP6` streams — **48/48 frames SHA-256 bit-exact** against CPU `Decoder` on both `showa.wsp` (`50,839` sites/f, `249,207` temporal ref sites) and `registered.wsp` (`39,347` sites/f, `196,791` ref sites, `348,271` ink link sites):

| Stream & Mode | GPU compute (back-to-back) | GPU throughput | Single-slot sync readback | 2-slot ring overlapped readback | `validate_frame_input` (validated / trusted) |
|---|---:|---:|---:|---:|---:|
| **`showa.wsp` (`device_depth = true`)** | **`229.3 µs/f`** | **`4,361 FPS`** | `579–799 µs/f` | **`284.6 µs/f`** (`2.0–2.8×`) | `18.4 µs` / `0 µs` |
| **`showa.wsp` (`device_depth = false`)** | `306.7 µs/f` | `3,261 FPS` | `781 µs/f` | **`317.9 µs/f`** (`2.5×`) | `13.3 µs` / `0 µs` |
| **`registered.wsp` (`device_depth = true`)** | **`157.0 µs/f`** | **`6,369 FPS`** | `410 µs/f` | — | — |
| **`registered.wsp` (`device_depth = false`)** | `233.0 µs/f` | `4,292 FPS` | `452 µs/f` | — | — |

On `showa.wsp`, moving from single-slot sync `WgpuReconstructor` to the 2-slot pipelined `WgpuRingReconstructor` drops CPU submit overhead from `164.2 µs/f` to **`99.2–105.5 µs/f`** validated (**`82.2–96.1 µs/f`** trusted) and cuts end-to-end overlapped streaming (`ComputeInput::prepare` + GPU + readback) from `4.46 ms/f` to **`3.13 ms/f`** (`1.43×`).

---

## Why SubWindSplat Is Faster

Every speedup in SubWindSplat is **strictly bit-exact** (zero format changes, zero quality tradeoffs) and driven by microsecond profiling:

### 1. Fused SIMD 32-Bit Word-Predictor & Vector-Resident Carry (`ordered.rs`)
- **Profile finding:** In `v0.6.0`, hand-written AVX2 byte-plane prefix-sum + transpose took only `31.8 µs/f` (`21%`) of `undo_ordered` on `koi.wsp`, while the scalar 32-bit word-predictor loop (`modes != 0`, active on 96/96 frames) burned **`120.2 µs/f` (`79%`)** gathering 4 byte-planes and overwriting bytes AVX2 had just transposed.
- **Fix:** Fused 32-bit word-predictor orders `0..=3` directly into the 16/32-record SIMD transpose pipeline across **AVX2** (runtime `is_x86_feature_detected!("avx2")` + compile-time), **SSE2**, **AArch64 NEON**, and **WASM32 `simd128`**. Word-predicted lanes skip byte-plane work entirely; disjoint `vpaddb` + `vpaddd` temporal adds execute in one pass over the output; byte-plane carries stay vector-resident post-transpose.
- **Measured win:** `ordered::undo_ordered` dropped from **`157.8 µs → ~55 µs/f`** (`~2.9×`), pushing `koi.wsp` to **`0.20 ms`** (**`195.7× RT`**, **`10.31×`** vs C++17).

### 2. L1/L2-Resident 3-Phase Compact Context rANS & `znver4` SLP Fix (`rans.rs`)
- **Profile finding:** `rans::context::decode` was `38–40%` of `WSP6` decode (`1,344 µs/f` on `showa.wsp`), and compiling with `-C target-cpu=native` (`znver4`) *regressed* rANS by **+16–18%** (`1,595 µs/f`) because LLVM SLP packed the 4 states `[s0..s3]` into `%xmm` registers and emitted `140` `vpgatherqd` + `vpextrd` GPR↔XMM spills.
- **Fix:**
  - Shrank context LUTs from **`1.64 MB` → `320 KiB`** lane-local → **`32–80 KiB`** packed `DETAIL` symbol-alternative tables (`[u16; G*4096]` / `[u32; G*4096]`) plus compact `[u32; M*256]` `(width << 16) | cdf` params (halving scratch `320 → 160 KiB`).
  - Decoupled the 4-state `prior`-dependent loop into **3 pure-register phases**: parallel symbol loads → register `prior` select chain → parallel param loads + scalar GPR updates.
  - Pinned states `s0..s3` in scalar GPRs on `x86_64` + `sse4.1`, eliminating all `140 → 0` `vpgatherqd` spills (**`-602 µs/f`** on native Zen 4).
  - Pre-sliced zero-bounds-check `PlanePtrs`, `IN_BASE` split (`0..split` vs `split..stop`), single unaligned `u64` 4-lane `refill4`, exact 45-bit reciprocal `context::refine()`, and division-free `RECIP_U64` encode (`ceil(2^44 / w)`).
- **Measured win:** `rans::context::decode` dropped **`1,343.8 µs → 999.6 µs`** on baseline `x86_64` (**`1,595.3 µs → 993.1 µs`**, **`1.61×`**, on `znver4`); `registered.wsp` dropped **`1,212.3 µs → 750.8 µs`** on `znver4`.

### 3. Division-Free Range Coding, Deferred 8-State `BatchDecoder` & `Walker<HAS_PAST>` (`forest.rs`)
- Replaced hardware 64-bit divisions across `RangeEncoder` and `RangeDecoder` with a `32 KiB` `const RANGE_RECIP` table (`ceil(2^64 / d)` `u128` mul-hi, provably exact for all `num < 2^44`).
- Replaced the full-frame contour grid with a **2-row rolling contour buffer** (`1.04 MB → 7.7 KiB` at 4K — **`135×` less scratch**).
- Batched `BatchDecoder` 8-state refills to `(cursor & 7) == 0` using an inlined SSE2 `srli<16> + cmpeq + movemask` fast-zero check + `#[cold]` refill, monomorphized `Walker<HAS_PAST>`, hoisted the 8-column `contour_layer` model base, and added an empty-ink fast skip (`split == n && ink_roots_all_zero()`).
- **Measured win:** `forest::Walker::decode_batch` dropped **`787.4 µs → 660.4 µs`** on `showa.wsp` (`1.19×`) and **`617.9 µs → 550 µs`** on `registered.wsp`.

### 4. Split `DecodeLookup`, Branchless Spatial Predictors & Adaptive L1 LSD Radix Scatter (`lattice.rs`, `grid.rs`, `compute.rs`)
- Replaced the monolithic lookup grid with a **256 B/tile split-plane `DecodeLookup`** (`Vec<[u32; 64]>` with a 64-entry zero sentinel tile; zero ink table allocation on delta frames and inkless keyframes), fused into `site_init` with cached 8×8 `TilePrediction` (clean `tile_mask == 0` fast path), skipped unneeded Morton `id` recomputation on playback, and retained keyframe `forest::Map` across deltas.
- Replaced branching spatial predictors with branchless `halfway`, `nudge`, and `div3_trunc` (`(171 * |d|) >> 9`), exhaustively verified across all `65,536` `(a, b)` byte pairs.
- Replaced the `2 MiB` 524,288-bucket `scatter` histogram with adaptive **`grid::scatter_with_minmax`**: an L1-resident narrow counting fast path when `(max_b - min_b) < 4096`, otherwise a stable 2-pass 10+9-bit LSD radix sort using **`4 KiB + 2 KiB` L1 histograms**.

### 5. Breaking All 3 Parallel Encode Amdahl Walls (`encoder.rs`, `tracking.rs`, `lattice.rs`)
- **Profile finding:** At `1,149 ms` in-memory (`v0.6.0`), **`78%` (`~900 ms`)** of `--parallel` encode wall time sat in 3 serial/low-width bottlenecks:
  1. `382 ms` serial inter-stage re-decode (`track` `86 ms`, `tree` `119 ms`, `accelerate` `177 ms`; `403 ms` including job setup),
  2. `299 ms` serial `Tracking::advance` mutual-best-match,
  3. `196 ms` per-GOP delta barriers in `pack` (only `2.8×` parallel width across `≤ 3` deltas/GOP).
- **Fixes (all 100% deterministic & bit-exact with `1T`):**
  1. **Parallel per-GOP decode in bounded GOP windows** (`≤ 16` GOPs / `≤ 64` drawings) via thread-local `GopDecoder` (`O(GOP)` working buffers).
  2. **Lock-free `AtomicU64` CAS mutual-best-match** (`(error << 32) | candidate`) in `Tracking::advance_parallel` + flattened `track` Stage D (`~222` parallel recode tasks eliminating wave-2 idle cores).
  3. **Multi-GOP speculative delta batching** (soft per-GOP batch target of `threads.clamp(8, 32)` deltas across GOPs with exact rollback-free early-keyframe promotion), exact monotone upper-bound pruning in `Search::gains_bounded`, L1-cached `MotionSample[32]` in `Search::motion`, and skipped duplicate Zstd compressions when `guided_tree == self_tree`.
- **Measured win:** 4-stage `showa` parallel encode dropped **`1,149.0 ms → 432.5 ms`** in-memory (**`2.66×`** faster than `v0.6.0`) and **`5.05 s → 0.58 s`** CLI (**`8.66×`** vs C++17 `1T`).

### 6. Portable Zero-Deadlock WGSL GPU Compute & Pipelined Ring (`sub-windsplat-wgpu`)
- Targets **baseline WGSL** (`naga::Capabilities::empty()`, zero subgroup dependency, `≤ 6` storage buffers, `≤ 4 KiB` workgroup memory) so it runs identically on Vulkan, Metal, DX12, and browser WebGPU.
- Uses **3-level reduce-scan-add hierarchical scans** instead of spin-wait decoupled lookback (eliminating forward-progress deadlocks on Apple, Intel, and WebGPU).
- Sorts via a 3-pass **`7 + 7 + 5`-bit shared-memory stable LSD radix sort** over 8-byte `(key, idx)` pairs (leaving 24-byte `ComputeSite` stationary), applies deterministic `atomicMax` last-wins `ComputePatch` replay, and packs directly into zero-copy GPU-resident `array<vec4<u32>>` — all fused into a **single `ComputePass`**.
- `WgpuRingReconstructor` pipelines CPU `ComputeInput::prepare` and GPU execution across double/triple-buffered slots with a round-robin keyframe anchor ring, explicit `AnchorToken` out-of-order safety, generation-validated `SlotOutput`, owning-device checks, 4×-unrolled branchless `validate_frame_input`, and a WGSL-bounds-guarded trusted submit path.

---

## Workspace Crates

| Crate | Purpose |
|---|---|
| **`sub-windsplat-core`** (`sub_windsplat_core`) | `#![no_std]` + `alloc` codec library for `WSP2`–`WSP6` (ordered/spatial, lattice, trajectory tracking, quadtree forests, 8-state batched rANS, `ComputeInput` GPU feeder, `ZstdCodec`, pure-Rust `RuzstdDecoder`, deterministic `parallel::*`). |
| **`sub-windsplat-cli`** (`sub-windsplat` / `wsp`) | CLI tool (`pack`, `track`, `tree`, `accelerate`, `info`, `verify`, `bench`, `extract`, `unpack`, `compare`). |
| **`sub-windsplat-ffi`** (`libsub_windsplat`) | Panic-safe C99 FFI (`cdylib` + `staticlib` + `rlib`), `include/sub_windsplat.h`, ELF `SONAME` (`libsub_windsplat.so.0`), and `sub-windsplat.pc` (`pkg-config`). |
| **`sub-windsplat-wgpu`** (`sub_windsplat_wgpu`) | Portable baseline WGSL GPU compute reconstructor (`WgpuRingReconstructor`, `WgpuReconstructor`, `AnchorToken`, `SlotOutput`). |
| **`sub-windsplat-wasm`** (`sub_windsplat_wasm`) | Pure-Rust `#![no_std]`-backed WebAssembly (`wasm-bindgen`) decoder with `#![forbid(unsafe_code)]` and zero C dependencies. |

---

## `#![no_std]` + `alloc` & Target Matrix

### Cargo Features (`sub-windsplat-core`)

| Feature | Default | Description |
|---|---|---|
| `std` | yes | `std::fs::File` / `Write + Seek` adapters and `crc32fast/std` |
| `zstd` | yes | Native `libzstd` backend (`ZstdCodec`) via `zstd-safe` for encode and decode |
| `ruzstd` | no | Pure-Rust `#![no_std]` Zstandard decoder (`RuzstdDecoder`, zero C code) |
| `rayon` | no | Deterministic GOP-windowed parallel encoding (`parallel::*`, requires `zstd` + `rayon`), bit-exact with `1T` |

### Verified Build Matrix

| Profile | Cargo flags | Targets / Notes |
|---|---|---|
| Minimal `#![no_std]` + `alloc` | `--no-default-features` | Plug in any custom `FrameDecoder` / `FrameEncoder`; zero C code |
| Pure-Rust `#![no_std]` decode | `--no-default-features --features ruzstd` | Verified on `x86_64-unknown-none`, `wasm32-unknown-unknown`, and native hosts |
| Default native (`std` + `libzstd`) | *(default)* | Native encode & decode via `zstd-safe` |
| Parallel native encoder | `--features zstd,rayon` | Multi-core deterministic `pack` / `track` / `tree` / `accelerate` |

```bash
cargo check --locked --no-default-features -p sub-windsplat-core
cargo check --locked --no-default-features --features ruzstd -p sub-windsplat-core --target x86_64-unknown-none
cargo check --locked --no-default-features --features ruzstd -p sub-windsplat-core --target wasm32-unknown-unknown
cargo check --locked -p sub-windsplat-wgpu --target wasm32-unknown-unknown
cargo check --locked -p sub-windsplat-wasm --target wasm32-unknown-unknown
```

---

## Quick Start

### Rust (`std` or `#![no_std]` + `alloc`)

```rust
// Pure-Rust #![no_std] + alloc decode (enable `ruzstd`, disable default features)
use sub_windsplat_core::Decoder;

let bytes: &[u8] = include_bytes!("showa.wsp");
let mut dec = Decoder::from_slice_ruzstd(bytes)?; // or Decoder::from_slice_zstd(bytes)? with `zstd`
let frame0_bytes: &[u8] = dec.decode(0)?;
```

### CLI (`wsp` / `sub-windsplat`)

```bash
cargo build --release -p sub-windsplat-cli

# Inspect, verify, and benchmark with libzstd or pure-Rust #![no_std] ruzstd
./target/release/wsp info showa.wsp
./target/release/wsp verify showa.wsp
./target/release/wsp verify --decoder ruzstd showa.wsp
./target/release/wsp bench showa.wsp
./target/release/wsp bench --decoder ruzstd showa.wsp

# Full bit-exact 4-stage WSP3 -> WSP6 pipeline (add --parallel for multi-core encode)
./target/release/wsp pack out3.wsp --stride 16 --grid 1280 800 --lattice --group 4 --motion --level 9 --parallel --timeline timeline.tsv
./target/release/wsp track out3.wsp out4.wsp --level 9 --parallel
./target/release/wsp tree out4.wsp out5.wsp --level 9 --parallel
./target/release/wsp accelerate out5.wsp out6.wsp --level 9 --parallel
```

### Portable GPU Compute (`sub-windsplat-wgpu`)

```rust
use sub_windsplat_core::{ComputeInput, ComputePatch, ComputeSite, RuzstdDecoder};
use sub_windsplat_wgpu::{ComputeFrameRef, WgpuRingReconstructor};

let mut ring = WgpuRingReconstructor::new(&device); // 2-slot double-buffered ring
let mut ci = ComputeInput::new(wsp6_bytes, RuzstdDecoder::new())?;
let max_n = ci.index().iter().map(|e| e.count as usize).max().unwrap_or(0);
let (mut anchor, mut work) = (vec![ComputeSite::default(); max_n], vec![ComputeSite::default(); max_n]);
let mut edits = vec![ComputePatch::default(); max_n / 2 + 16];

let cf = ci.prepare(0, &mut anchor, None, &mut edits, true, || {})?;
let out = ring.submit_slot_trusted(&device, &queue, &ComputeFrameRef {
    sites: &anchor[..cf.count as usize],
    patches: &edits[..cf.patches as usize],
    frame: cf,
    device_depth: true,
})?;
let gpu_points_buf: &wgpu::Buffer = ring.output_buffer_for(&out)?; // zero-copy array<vec4<u32>>
```

### C99 FFI (`pkg-config`)

```c
#include <sub_windsplat.h>

SubWspDecoder *dec = sub_wsp_open_bytes(wsp_buf, wsp_len);
SubWspStreamInfo info;
if (dec && sub_wsp_info(dec, &info) == SUB_WSP_OK) {
    /* decode frames with sub_wsp_decode(dec, index, out_buf, out_cap, &out_len) */
}
sub_wsp_close(dec);
```

```bash
cc -std=c99 -Wall -Wextra -Werror -pedantic my_app.c $(pkg-config --cflags --libs sub-windsplat) -o my_app
```

### WebAssembly (`sub-windsplat-wasm`)

```js
import init, { WspDecoder } from "./pkg/sub_windsplat_wasm.js";

await init();
const dec = new WspDecoder(new Uint8Array(await (await fetch("showa.wsp")).arrayBuffer()));
const frame0 = dec.decode(0); // Uint8Array of packed 16-byte splats
```

---

## Debian Packages

Release tags publish three Debian (`amd64`) packages:

- **`sub-windsplat`**: `/usr/bin/sub-windsplat` CLI binary and documentation.
- **`libsubwindsplat0`**: shared C99 FFI runtime library (`libsub_windsplat.so.0`, `Multi-Arch: same`).
- **`libsubwindsplat-dev`**: `/usr/include/sub_windsplat.h`, static archive `libsub_windsplat.a`, development symlink, and `sub-windsplat.pc`.

---

## Reproducing Benchmarks & Verification

```bash
# Run full workspace tests (including WGSL naga validation & headless GPU parity)
cargo test --locked --workspace --all-features

# Benchmark decode (pin to one core on multi-CCD CPUs for stable single-thread timings)
taskset -c 0 ./target/release/wsp bench showa.wsp
taskset -c 0 ./target/release/wsp bench --decoder ruzstd showa.wsp

# Verify 100% SHA-256 bit-exact 4-stage encode parity against upstream showa.wsp
./target/release/wsp unpack showa.wsp showa_frames
./target/release/wsp pack out3.wsp --stride 16 --grid 1280 800 --lattice --group 4 --motion --level 9 --parallel --timeline showa_frames/timeline.tsv
./target/release/wsp track out3.wsp out4.wsp --level 9 --parallel
./target/release/wsp tree out4.wsp out5.wsp --level 9 --parallel
./target/release/wsp accelerate out5.wsp out6.wsp --level 9 --parallel
sha256sum showa.wsp out6.wsp
./target/release/wsp verify out6.wsp
```

---

## Acknowledgements

SubWindSplat is a bit-exact Rust port of the **WindSplat** format and codec designed by [`@afterthewinddev`](https://github.com/afterthewinddev) and the [WindSplat contributors](https://github.com/waltwildwest/wind-splat). Huge thanks to the upstream WindSplat team for creating and publishing the `WSP2`–`WSP6` format, reference codec, and sample streams under the MIT license.

## License

MIT — see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
