# FluxSplat

**A lossless, seekable codec for animated Gaussian splats in games and films.**
Flux stores fitted 16- or 32-byte records. You get the same bytes back in the
same drawing order, including timing, holds and camera values.

## Results

**23.2% smaller files and 30.8× faster encoding** than
[SubWindSplat v0.9.1 (Rust)](https://github.com/sub-net/SubWindSplat/tree/117bc252fb487ea84fb2f31fd652204d93f771b4)
across three reserved sequences in round one. Shuffled playback took **18.9%
less time**; sequential playback took **12.0% more**. These are CPU
measurements on one Windows laptop, not GPU or rendering speeds.

**Which baseline?** We built Flux on the already optimized Rust port,
SubWindSplat. Its upstream is [WindSplat v0.6.0 (C++17)](https://github.com/waltwildwest/wind-splat).
WSP2 and WSP6 name file formats shared by both implementations. Every timing
below compares Flux to **Rust SubWindSplat**. The Rust project's
[separate comparison with C++](docs/subwindsplat.md#decode-performance)
reported faster decoding on its own machine. We did not time C++ here.

| Reserved animation | Rust SubWindSplat | Flux | Size saved | Encode speedup |
|:--|--:|--:|--:|--:|
| Film · Elephants Dream teaser | 397,143 B | 374,933 B | 5.6% | 14.1× |
| Sprite · isometric run | 839,855 B | 794,360 B | 5.4% | 29.4× |
| Rig · Fox Run surface samples | 1,094,736 B | 622,253 B | 43.2% | 65.6× |
| **Total · 120 drawings** | **2,331,734 B** | **1,791,546 B** | **23.2%** | **30.8×** |

The sampled rig drives most of the size saving. The film and sprite offer a
better guide for 2D assets. The tests compare full files and summed
per-clip medians over five alternating single-thread passes. Rust SubWindSplat's WSP6 encoder used the
four-stage level-9 pipeline, WSP2 used level 16 and Flux used its own
predictors with Zstd levels 1–3. Those are the reference presets, not
equal-effort settings. All **559 drawings from 11 inputs** round-tripped
byte for byte, including the development data and a static scan.

[Benchmark report](docs/benchmarks.md) · [Raw timings](docs/measurements.csv) ·
[Sizes and checksums](docs/streams.csv) · [How the format works](docs/format.md)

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
- [Original SubWindSplat documentation](docs/subwindsplat.md) · [Reproduce the benchmarks](docs/benchmarks.md#reproduce)

FluxSplat builds on [SubWindSplat](https://github.com/sub-net/SubWindSplat/tree/117bc252fb487ea84fb2f31fd652204d93f771b4)
and [WindSplat](https://github.com/waltwildwest/wind-splat).
Distributed under [MITNC-1.1](LICENSE), a source-available license with
exclusions. See [credits and notices](NOTICE.md).
