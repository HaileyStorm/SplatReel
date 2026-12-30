# FluxSplat

**7.15:1 lossless compression · 83.5 MB/s encode · 222.2 MB/s sequential decode**

Single CPU thread, 21 game and film animations, 887 drawings. Flux stored
114.5 MB of fitted Gaussian splats in 16.0 MB. It preserves every record
byte, painter order, timing, holds and camera values.

| Codec | Stored bytes | Ratio | Encode MB/s | Sequential MB/s | Shuffled MB/s |
|:--|--:|--:|--:|--:|--:|
| **FluxSplat · Rust** | **16,009,924** | **7.15:1** | **83.5** | **222.2** | **193.2** |
| [SubWindSplat · Rust](https://github.com/sub-net/SubWindSplat/tree/117bc252fb487ea84fb2f31fd652204d93f771b4) | 17,179,837 | 6.67:1 | 4.0 | 182.0 | 118.0 |
| [WindSplat · C++17](https://github.com/waltwildwest/wind-splat/tree/210b182779325397716ea521abb6f076a5ea2064) | 17,179,837 | 6.67:1 | 4.3 | 107.5 | 71.1 |
| Zstandard level 3 · payload only | 47,934,781 | 2.39:1 | 183.9 | 630.9 | 631.0 |
| Zstandard level 9 · payload only | 46,452,248 | 2.47:1 | 34.3 | 643.9 | 655.3 |

Flux produced **6.8% smaller files** than both WSP implementations.
Compared with Rust SubWindSplat it encoded **20.9× faster** and spent
**18.1% less time decoding sequentially**. Against C++ WindSplat the figures
were **19.3× faster** and **51.6% less time**. Both were measured directly.
Flux builds on SubWindSplat, the optimized Rust port of WindSplat.

**Held-out check.** Three of the 21 clips (142 drawings) were reserved
for a blind test. Flux took **6.9% less sequential time** than Rust
SubWindSplat but used **10.3% more space**. Ninja and Wolf shrank by
15.2% and 7.9%; the larger film clip *WING IT!* grew by 15.8%.

| Workload | Drawings | Flux ratio | Mean decode per drawing | Size vs WSP |
|:--|--:|--:|--:|--:|
| Story films | 256 | 9.05:1 | 1.746 ms | −0.9% |
| Game sprites and effects | 511 | 3.65:1 | 0.100 ms | −11.0% |
| Skinned rigs | 120 | 3.44:1 | 0.142 ms | −21.4% |

Timings are in memory on one Intel Core i7-1270P laptop. MB/s counts
uncompressed record bytes. WSP6 uses four stages at level 9, WSP2 uses
level 16 and Flux uses its own predictors with levels 1–5. These presets
represent different amounts of work. Plain Zstandard compresses each
drawing independently without an animation directory or application
checksums. It decodes faster and uses about three times as much space.

[Full results and per-clip latency](bench/README.md) ·
[Measurements](bench/results.csv) · [Reproduce](bench/README.md#reproduce) ·
[How it works](docs/design.md) · [Rust API and format](docs/format.md)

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
at playback. The native Rust CLI writes FLX2 and reads FLX2 and FLX1.
Older FLX1 readers cannot open FLX2. The WSP players, WebGPU, Wasm and
C bindings do not decode Flux streams.

[Codec source](crates/sub-windsplat-core/src/flux) ·
[WSP compatibility](docs/architecture.md) ·
[SubWindSplat documentation](https://github.com/sub-net/SubWindSplat/blob/117bc252fb487ea84fb2f31fd652204d93f771b4/README.md)

Distributed under [MITNC-1.1](LICENSE), a source-available license with
exclusions. See [credits and notices](NOTICE.md).
