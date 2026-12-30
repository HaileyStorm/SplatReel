# Round 2: more games and films, faster FLX1 playback

**Six new held-out animations, 203 drawings:** 5.25% fewer bytes and 16.7×
faster encoding than [Rust SubWindSplat v0.9.1](https://github.com/sub-net/SubWindSplat/tree/117bc252fb487ea84fb2f31fd652204d93f771b4).
Shuffled reads took 24.2% less time. Sequential playback took 20.9% more.
These are native CPU measurements on one laptop, 30 December 2026.

The WSP path runs the Rust code derived from SubWindSplat at `117bc25`
in the same binary as Flux. The fork includes minor equivalent loop and
validation rewrites in the shared Rust modules.
[WindSplat v0.6.0 (C++17)](https://github.com/waltwildwest/wind-splat/tree/210b182779325397716ea521abb6f076a5ea2064)
is **its** upstream. We used its fitter; we did not time its codec.
[SubWindSplat's own comparison to C++](../subwindsplat.md#decode-performance)
used different inputs and hardware. WSP2 and WSP6 are stream versions.

## How does current Flux compare with Rust SubWindSplat?

Complete file sizes and milliseconds for a full decode pass. Arrows mean
**SubWindSplat → Flux**. Minus signs mean less space or time.
[Paired measurements including encode times](subwindsplat.csv).

| Held-out input | Drawings | Rust WSP B | Flux B | Δ bytes | Encode × | Sequential ms | Shuffled ms |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Cosmos Laundromat | 32 | 1,094,402 | 988,862 | −9.6% | 18.8× | 59.99 → 63.50 | 89.50 → 69.49 |
| Charge | 32 | 972,262 | 932,977 | −4.0% | 13.8× | 55.87 → 77.70 | 93.19 → 68.03 |
| Super Sprite Boy | 30 | 31,404 | 25,415 | −19.1% | 16.7× | 1.00 → 0.60 | 1.46 → 1.07 |
| Pixel hit effects | 58 | 49,162 | 47,410 | −3.6% | 18.9× | 0.87 → 1.13 | 0.98 → 1.15 |
| Mushroom Monster | 19 | 76,645 | 63,044 | −17.7% | 20.6× | 1.53 → 1.50 | 2.14 → 1.57 |
| Deer · Gallop Jump | 32 | 541,973 | 563,003 | +3.9% | 56.7× | 1.62 → 1.76 | 2.51 → 2.56 |
| **Total** | **203** | **2,765,848** | **2,620,711** | **−5.25%** | **16.7×** | **120.89 → 146.19** | **189.79 → 143.86** |

From 19,392,656 fitted bytes, that is 7.01:1 versus 7.40:1. Encoding took
4,959.345 versus 296.860 ms. All six SubWindSplat re-encodes matched the
input WSP files byte for byte. All six Flux streams reproduced the fitted
records in order and the timing and camera metadata exactly. Neither the RGB
fit nor skinning a mesh is a reversible step.

The two films account for most of the bytes and playback time. Both films
and all three sprite sets shrink; the deer rig grows 3.9%. The large savings
on the [first round's Fox](../benchmarks.md) did not transfer to this rig.
Fox had repeated samples of each triangle. Here every record represents a
distinct skinned vertex with varying scales. Once that redundancy is gone,
a shared interpolation matrix has much less to exploit.

## What did the second optimization pass buy?

This is a **separate experiment** comparing the two Flux releases directly
on the same six inputs, with development and control rows for context.
Use the paired table above for comparisons against SubWindSplat.

| Held-out total | First Flux | Second Flux | Change |
|:--|--:|--:|--:|
| Complete bytes | 2,629,030 | 2,620,711 | −0.32% |
| Encode ms | 301.795 | 277.396 | −8.1% |
| Sequential ms | 122.561 | 113.138 | −7.7% |
| Shuffled ms | 126.236 | 108.681 | −13.9% |

| Input | Split | Drawings | Δ bytes | Δ encode time | Δ sequential | Δ shuffled |
|:--|:--|--:|--:|--:|--:|--:|
| Spring | dev | 32 | −0.25% | +7.9% | −42.2% | −20.5% |
| Caminandes 3: Llamigos | dev | 32 | −0.25% | −27.8% | −28.5% | +112.1% |
| Robot HD | dev | 20 | −0.35% | −22.7% | −55.2% | −52.4% |
| Animated Fire | dev | 60 | 0% | −7.9% | −21.4% | −22.7% |
| Cesium Man | dev | 32 | 0% | +5.3% | +5.5% | +0.7% |
| Cosmos Laundromat | held | 32 | −0.45% | −10.3% | −8.9% | −18.9% |
| Charge | held | 32 | −0.42% | −5.5% | −5.2% | −7.8% |
| Super Sprite Boy | held | 30 | 0% | −18.2% | −30.7% | −35.6% |
| Pixel hit effects | held | 58 | 0% | −46.2% | −45.5% | −31.5% |
| Mushroom Monster | held | 19 | 0% | −12.8% | −16.5% | −17.8% |
| Deer · Gallop Jump | held | 32 | 0% | +12.5% | +10.8% | +6.1% |
| Kungfu Fan | control | 8 | +0.33% | −55.2% | −11.1% | −26.7% |

[Sizes, timings and SHA-256 digests](results.csv) · [All run medians](samples.csv)

Playback improved on five of six held-out animations in this run. The main
gain was speed: only the two films got smaller, by 8,319 bytes together.
Deer regressed on all three timing measures. Llamigos shows why timing needs
caution. In one new-build invocation its shuffled median jumped from 117 to
622 ms; the paired Rust WSP median jumped from 156 to 893 ms too. We kept
both observations. These are noisy laptop timings, not confidence bounds.

## Sources and split

[Source manifest](sources.json): original filenames, credits, licenses,
URLs, SHA-256 digests, frame starts, exact sprite cells and animation indices.
The 12 inputs (387 drawings) are new relative to round one. We separated
titles, sprite creators and rig sources, not neighboring frames. All four
films still come from Blender. We chose the sources and adapters in advance
and froze the [codec and manifests](https://github.com/HaileyStorm/FluxSplat/commit/aa986def269fecd84c3af246cb479b999417364e)
before running Flux on the held-out data. Any future tuning on these results
turns these cases into regression tests, not another blind evaluation.

* **Development, 176 drawings:** Spring, Caminandes 3, Kenney Robot,
  Animated Fire and Cesium Man. Earlier material remained available too.
* **Held-out animation, 203 drawings:** Cosmos Laundromat, Charge,
  Super Sprite Boy, hit effects, Mushroom Monster and Quaternius Deer.
* **Separate held-out capture, 8 drawings:** first eight PLY files of
  [DyNativeGaussian, Kungfu Fan](https://huggingface.co/datasets/LeeXiangNO1/DyNativeGaussian_sequence).
  See [pinned files](capture.json) and [source terms](https://huggingface.co/datasets/LeeXiangNO1/DyNativeGaussian_sequence/blob/e89c1641e51d728cc3e8f38a8ae8f3c468c831d3/LICENSE.md).
  Noncommercial numerical benchmark only. The 14,792,000 fitted bytes became
  12,036,471 in Flux versus 11,765,785 in Rust WSP2 (**2.3% larger**).
  The bounded predictor search cut encode time from 225.10 to 100.83 ms
  against first Flux at a cost of 0.33% more bytes. The capture is never
  included in the game and film totals.

### What goes into the codec

For each film we start one third and two thirds through, take 16 alternate
frames per segment and resize to 640 × 360. Each drawing lasts two ticks at
24 Hz. Sprite sheets use the listed cells at 12 Hz, with cuts between actions.
The 2D path composites transparency onto cyan, pads for the matte fitter and
adds an eight-pixel cyan border. WindSplat's matte fitter gives 16-byte
records. Full scenes can have false relief or keyed-out colors. This
experiment measures the cost of storing those records, not visual fidelity.

For the rigs, [rig_input.py](rig_input.py) samples 32 poses at 24 Hz,
collapses coincident seams in first-occurrence order, skins positions and
normals, and computes scales from deformed area. For the performance capture,
[capture_input.py](capture_input.py) keeps every vertex in original order,
uses XYZ, exponentiates log scales, maps DC color and opacity to RGBA, and
normalizes and packs quaternions. It drops higher spherical harmonics and
uses a 30 Hz test clock. Both adapters produce 32-byte records. Flux starts
**after** these conversions. No model, source ID or adapter runs in the codec.

## Measurement protocol

Intel Core i7-1270P, Windows x64, Rust 1.93.1 GNU, locked release build,
thin LTO, one codegen unit. Serial timings pinned to logical CPU 2 (mask 4).
No disk, fitting, rendering, data download or GPU work in the timers.

1. [against_subwindsplat.py](against_subwindsplat.py) calls `flux compare`
   on the six reserved game/film streams. Both implementations run in one
   process, from the same records and mandatory cuts (all input keys).
   Five passes alternate which runs first. Report the median per clip,
   then take ratios of sums. Source decoding and preparing owned inputs
   are outside the encode timer. Planning, compressing and framing are in.
   WSP6 uses pack → track → tree → accelerate, level 9, motion, group 4;
   WSP2 uses level 16, group 12. Flux uses its own transforms and Zstd
   levels 1–5. **These are different presets and amounts of encoder work.**
2. [measure.py](measure.py) calls `flux bench` as four separate processes
   per clip: old, new, new, old. Each invocation takes five passes. For each
   Flux build use the midpoint of its two run medians per clip. The WSP
   decoder columns in results.csv pool the four run medians as a control;
   that run does not measure WSP encoding. Never combine timings from the
   two experiments into one ratio.
3. Both scripts use fresh decoders each pass, including open, validation,
   reconstruction and checksums. Each order visits every drawing once;
   shuffled order is a fixed Fisher–Yates permutation in the
   [CLI](../../crates/sub-windsplat-cli/src/bin/flux.rs). File sizes include
   all indices, side data and checksums.
4. Before timing, each Flux version decoded the other's files and compared
   them with the WSP input. Six-worker encoding matched serial bytes and
   parallel unpack matched the source record digests on all 387 drawings.
   `records_sha256` covers concatenated records in timeline order. We also
   cross-read all 559 earlier drawings and checked holds, out-of-range
   ticks, variable counts, nonfinite input words and damaged streams.

## Reproduce

The second codec is [aa986de](https://github.com/HaileyStorm/FluxSplat/tree/aa986def269fecd84c3af246cb479b999417364e);
the first binary was built from the same crate sources as
[ff8d2fe](https://github.com/HaileyStorm/FluxSplat/tree/ff8d2fee0b86c31f921a519fa41a4b519da9ddcc).
Use a checkout containing this report and the scripts. Use a separate
checkout of the earlier release to keep the binaries apart. Normal native
release build, with [Windows setup notes](../benchmarks.md#reproduce):

```sh
git clone https://github.com/HaileyStorm/FluxSplat.git
cd FluxSplat
git worktree add --detach ../flux-first ff8d2fe
cargo build --locked --release -p sub-windsplat-cli --bin flux --bin wsp
cargo build --manifest-path ../flux-first/Cargo.toml --locked --release -p sub-windsplat-cli --bin flux
git clone https://github.com/waltwildwest/wind-splat.git ../wind-splat
git -C ../wind-splat checkout 210b182779325397716ea521abb6f076a5ea2064
g++ -O3 -std=c++17 ../wind-splat/examples/matte.cpp -o matte
```

Use Python with NumPy, Pillow and opencv-python (here Python 3.14.2,
NumPy 2.4.2, Pillow 12.3.0 and OpenCV 4.13.0). Start with a fresh empty
`../assets` directory. Download the `url` for each film and sprite in
[sources.json](sources.json) under its exact `file` name. The rig commands
below fetch the two GLBs, or omit `--fetch` if already present. For the
separate noncommercial control, put all eight [PLYs](capture.json) in
the same folder using their `name` values. No media is distributed here.

```sh
cd ../assets
python ../FluxSplat/docs/round2/rig_input.py dev --fetch
python ../FluxSplat/docs/round2/rig_input.py held --fetch
python ../FluxSplat/docs/round2/capture_input.py
cd ../FluxSplat
python docs/round2/prepare.py ./matte target/release/wsp ../assets ../fixtures dev
python docs/round2/prepare.py ./matte target/release/wsp ../assets ../fixtures held
python docs/round2/measure.py ../flux-first/target/release/flux target/release/flux ../fixtures ../comparison --passes 5 --cpu 2
python docs/round2/against_subwindsplat.py target/release/flux ../fixtures ../comparison/subwindsplat.csv --passes 5 --cpu 2
```

For **just the headline comparison** download the five held-out film and
sprite sources, run only the held rig conversion, and use these commands
instead of the last four above:

```sh
python docs/round2/prepare.py ./matte target/release/wsp ../assets ../fixtures held cosmos charge boy hits mushroom deer
python docs/round2/against_subwindsplat.py target/release/flux ../fixtures ../paired.csv --passes 5 --cpu 2
```

Use `RAYON_NUM_THREADS=6` to match the parallel verification; append
`.exe` to executable paths on Windows. Use a new output directory or CSV
name on each run. Omit `--cpu 2` where that logical processor or process
affinity is unavailable. Source files are hash checked. Compare the digests
printed by [prepare.py](prepare.py) to [results.csv](results.csv);
video decoding and floating-point conversions can vary across machines.

[What changed and why](../research.md#round-2-spend-work-where-it-changes-the-answer) ·
[FLX1 format](../format.md) · [First experiment](../benchmarks.md)
