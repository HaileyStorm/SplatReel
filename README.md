# FluxSplat

**A lossless, seekable codec for animated Gaussian splats in games and films.**
Flux stores fitted 16- or 32-byte records. You get the same bytes back in the
same drawing order, including timing, holds and camera values.

## Results

**5.25% smaller files and 16.7× faster encoding** than
[SubWindSplat v0.9.1 (Rust)](https://github.com/sub-net/SubWindSplat/tree/117bc252fb487ea84fb2f31fd652204d93f771b4)
on six new held-out animations. Jumping between drawings took **24.2% less
time**. Playing straight through took **20.9% more time**.

| Held-out set | Rust SubWindSplat | Flux | Bytes saved | Encode speedup |
|:--|--:|--:|--:|--:|
| [Current Flux · 203 drawings](docs/round2/README.md) | 2,765,848 B | 2,620,711 B | **5.25%** | **16.7×** |
| [First Flux · 120 different drawings](docs/benchmarks.md) | 2,331,734 B | 1,791,546 B | **23.2%** | **30.8×** |

The new set covers two story films, three sprite sets and a skinned game
character. Both films shrank (4.0% and 9.6%), as did all three sprite sets
(3.6–19.1%). The deer rig grew 3.9%. The original set included a heavily
sampled Fox rig that saved 43.2% and drove most of that round’s advantage.

**What changed between versions?** On the same six new clips, current Flux
used 8.1% less encode time, 7.7% less sequential decode time and 13.9% less
shuffled decode time than first Flux, with 0.32% fewer bytes. Both versions
read each other’s files across all **946 drawings from 23 inputs**.

**Which baseline?** We built Flux on the optimized Rust port,
[SubWindSplat](https://github.com/sub-net/SubWindSplat/tree/117bc252fb487ea84fb2f31fd652204d93f771b4).
Its upstream is [WindSplat v0.6.0 (C++17)](https://github.com/waltwildwest/wind-splat/tree/210b182779325397716ea521abb6f076a5ea2064).
WSP2 and WSP6 are file formats shared by both. SubWindSplat
[reported faster decoding than C++](docs/subwindsplat.md#decode-performance)
on its own Linux tests. We timed **Rust SubWindSplat** here, not C++.

These are single-thread CPU tests on one Windows laptop. We compare
complete files and summed per-clip medians over five alternating passes.
SubWindSplat ran its WSP6 four-stage level-9 pipeline or WSP2 level 16.
Flux uses its own predictors and lower compression levels. The presets
do different amounts of work. Timings exclude fitting and rendering.

[Per-clip results and reproduction](docs/round2/README.md) ·
[Raw comparison](docs/round2/subwindsplat.csv) ·
[First round](docs/benchmarks.md) · [How it works](docs/format.md)

## Try it with a real clip

You need Rust 1.87 or newer, Cargo and a C compiler for Zstandard. From
a terminal, build the native CLI and download the original Showa example:

```sh
git clone https://github.com/HaileyStorm/FluxSplat.git
cd FluxSplat
cargo build --release --locked -p sub-windsplat-cli --bin flux
curl -fL https://raw.githubusercontent.com/waltwildwest/wind-splat/210b182779325397716ea521abb6f076a5ea2064/docs/showa/showa.wsp -o showa.wsp
```

On Windows, use `curl.exe` and `.\target\release\flux.exe` in PowerShell.

```sh
target/release/flux --parallel encode showa.wsp showa.flux
target/release/flux verify showa.flux showa.wsp
target/release/flux extract showa.flux 12 tick12.raw
target/release/flux --parallel unpack showa.flux restored
```

Verification should report **48 drawings** with exact records and metadata.
`12` is a timeline tick, so it can land in the middle of a held pose.
Use fresh output names. To compare with Rust SubWindSplat on your own CPU, run
`target/release/flux compare showa.wsp 5`. Add `--parallel` before the
command to compare threaded encoding and prefetch.

## Pack your own animation

Write one binary file per drawing and one timeline row per file:
`start_tick hold_ticks cut lens0 lens1 lens2 lens3 relative_path`.
Use a cut of 1 to force an independent drawing, or 0 to allow prediction.
Use zero for unused lens values.

```text
0 2 1 0 0 0 0 poses/idle.raw
2 1 0 0 0 0 0 poses/blink.raw
```

```sh
target/release/flux pack idle.flux 16 1280 720 24/1 4 timeline.tsv
target/release/flux verify idle.flux
```

Here `16` is the record size in bytes, `1280 720` the registration grid,
`24/1` the tick rate and `4` the maximum group length. For a 32-byte
sequence use `32`. After loading the directory, a seek needs at most
one key packet and one target. The CLI holds the input in memory.

## What is lossless?

Flux recovers the **fitted records**, not an RGB movie or the byte layout of
an existing compressed WSP file. It learns geometric relationships from
the input, stores the prediction errors and falls back to ordered or raw
bytes when needed. No training, external model or source mesh is required
at playback. FLX1 is experimental. Use the native Rust reader; legacy WSP
players, WebGPU, Wasm and C bindings do not decode FLX1.

- [Rust API and wire format](docs/format.md) · [Codec implementation](crates/sub-windsplat-core/src/flux)
- [Research notes and design experiments](docs/research.md) · [Baseline architecture](docs/architecture.md)
- [Original SubWindSplat documentation](docs/subwindsplat.md) · [Reproduce the benchmarks](docs/round2/README.md#reproduce)

FluxSplat builds on [SubWindSplat](https://github.com/sub-net/SubWindSplat/tree/117bc252fb487ea84fb2f31fd652204d93f771b4)
and [WindSplat](https://github.com/waltwildwest/wind-splat).
Distributed under [MITNC-1.1](LICENSE), a source-available license with
exclusions. See [credits and notices](NOTICE.md).
