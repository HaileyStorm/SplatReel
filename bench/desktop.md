# SplatReel desktop benchmarks

The workstation has an AMD Ryzen 9 7900X (12 cores, 24 hardware threads)
and an NVIDIA GeForce RTX 5090. The inputs are fitted records. Compression
ratios divide the original byte count by the complete file size.

## Stills and animation

[All 21 clips](stills.csv) were packed with `--best` and compared with
887 self-contained, one-drawing files. The standalone path gets the
drawing's camera values and grid. It cannot use another drawing as a
reference. Both paths store the exact same splat bytes. Every single
file was reopened and its records compared byte for byte.

| Group | Raw bytes | Separate stills | As animations | Saved by grouping |
|:--|--:|--:|--:|--:|
| All 21 | 114,515,728 | 18,150,833 | 15,620,362 | 13.9% |
| Four 32-byte rigs | 8,900,608 | 2,891,241 | 2,521,775 | 12.8% |
| 17 registered clips | 105,615,120 | 15,259,592 | 13,098,587 | 14.2% |

How much grouping helps depends on the drawing. For the 100-frame
[synthetic portrait, set 02](https://github.com/google/GNM/blob/aa3c1150a8b0ab75304cd8784a840accb5a47f0c/gnm/prediction/fitter/sample_data/README.md),
384 × 480 at 10 Hz with the frame-zero neutral shape held, the
100,996,192 fitted bytes occupied 8,928,928 bytes as separate files
and 8,924,968 bytes together. Each drawing used independent projected
cells. The difference is exactly 99 file headers. This is a separate
video-fitting example, outside the 21 clips.

## New inputs

The [extended inputs](extra.md) include a longer development clip, a
separate test interval and a new three-clip holdout. The first evaluation
used [this frozen source](https://github.com/HaileyStorm/SplatReel/commit/cbe5330be2fa6e82f5faf2d19acb2886ab0fa9cb).
The first three rows below were excluded from tuning. Each drawing,
hold, required key and camera word was checked against its WSP source.

| Clip | Drawings | Raw bytes | WSP | Adaptive | Best | Ordered |
|:--|--:|--:|--:|--:|--:|--:|
| Coffee Run | 120 | 165,330,240 | 19,366,071 | 20,043,343 | 19,765,464 | 41,436,226 |
| Armored Catfish | 15 | 397,440 | 137,796 | 166,389 | 138,793 | 144,963 |
| Rigged Figure | 30 | 124,800 | 43,489 | 49,542 | 42,712 | 44,389 |
| **Held out** | **165** | **165,852,480** | **19,547,356** | **20,259,274** | **19,946,969** | **41,625,578** |
| Spring, test interval | 240 | 143,287,440 | 17,535,503 | 16,829,643 | 16,577,902 | 31,840,859 |

Best achieved 8.31× on the held-out subset. WSP used 399,613 fewer
bytes in total. The first evaluation ran while other processes were
using several CPU cores. [First-run timings](first-run.csv) document
that run, with the machine load as a limitation.

## Reproduce

Use the [source manifest](sources.json) and [preparation steps](README.md#reproduce)
to get the fitted WSP files. Keep the separate capture and extra inputs
out of the 21-clip totals. The following commands take any list of WSP
paths in place of `clip.wsp`.

```sh
cargo build --release --locked -p sub-windsplat-cli --bin splatreel --example splatreel-scale
target/release/examples/splatreel-scale 9 1,2,4,6,8,12,24 clip.wsp
target/release/examples/splatreel-scale 5 12 --best clip.wsp
target/release/examples/splatreel-scale 9 1,12 --ordered clip.wsp
python3 bench/stills.py target/release/splatreel clip.wsp
```

The [native driver](../crates/sub-windsplat-cli/examples/splatreel-scale.rs)
decodes the source once before measurement. It checks a deterministic
permutation, both ends of holds, key constraints, camera bits and
record equality. A warm-up compares each parallel encoder with the
serial result and each decoder with the source. Each timed decode
opens a new reader. Single-thread decode runs in timeline order.
Multi-thread decode uses indexed prefetch, allowing callbacks out of
order. Shuffled timing uses a single open reader. Timings include
compression, checksums and memory operations inside the codec. They
exclude file I/O, fitting, rendering and source conversion.
