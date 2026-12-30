# Round 1: Flux vs Rust SubWindSplat · Windows x64 · 30 December 2026

[See round 2 for the newer codec and six new held-out animations.](round2/README.md)

**Baseline:** [sub-net/SubWindSplat v0.9.1, Rust, 117bc25](https://github.com/sub-net/SubWindSplat/tree/117bc252fb487ea84fb2f31fd652204d93f771b4),
the implementation we started from. The comparison calls its Rust
encoder and decoder in the same process as Flux. The original upstream
[waltwildwest/wind-splat v0.6.0, C++17](https://github.com/waltwildwest/wind-splat/tree/210b182779325397716ea521abb6f076a5ea2064)
provided the example streams and RGB fitter. We did **not** time the C++ codec.
In these tables and CSV files, `WSP` and `wsp_*` denote SubWindSplat's
Rust implementation of the named WSP stream version. The Flux side is
the [first public revision](https://github.com/HaileyStorm/FluxSplat/tree/ff8d2fee0b86c31f921a519fa41a4b519da9ddcc).

For context only, [SubWindSplat's own Linux measurements](subwindsplat.md#decode-performance)
reported median decode speedups over C++ of 2.25× on Showa, 2.07× on
Registered and 10.31× on Koi. Those results use other hardware and a
different protocol. They are not factors in any Flux speedup.

The primary comparison is animation for games and narrative films.
Lossless means **all fitted record bytes in painter order, timeline, frame rate,
grid and lens bits**. Neither the fit from RGB nor the mesh-to-splat conversion
is lossless. Flux creates a new file; it does not recreate a particular WSP
encoder's compressed bitstream.

## Results by workload

On the three reserved workloads, 11,299,664 bytes of records compressed to
**1,791,546 bytes** in Flux versus **2,331,734** in WSP. That is **23.2% fewer
bytes** (6.31× vs 4.85×). Serial encoding took 97.175 vs 2,994.546 ms summed
over clip medians, **30.8× faster**. Serial sequential playback was **12.0%
slower**. Shuffled seeks took **18.9% less time**. Most of the byte saving
came from the sampled rig. The film and sprite run each saved about 5–6%.

All times below are milliseconds for an entire clip. Each time pair is
**Rust SubWindSplat → Flux**. File sizes include the complete directory, shared field,
models, exceptions, anchors, literal bytes and checksums.

| Reserved input | Drawings | WSP B | Flux B | Fewer bytes | Encode × | Sequential ms | Shuffled ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Elephants Dream teaser | 32 | 397,143 | 374,933 | 5.6% | 14.1× | 17.28 → 17.36 | 28.85 → 24.32 |
| Isometric run | 64 | 839,855 | 794,360 | 5.4% | 29.4× | 10.08 → 12.86 | 16.97 → 12.82 |
| Fox Run, sampled skinned mesh | 24 | 1,094,736 | 622,253 | 43.2% | 65.6× | 5.94 → 7.09 | 8.52 → 6.93 |

These were held back from codec performance evaluation until the candidate
was frozen. The content types, drawing counts and adapter designs were known.
The run is a new action on the **same** character as the walk. The rig is a
surface sampling proxy with regular within-face sampling and a small color
set, not an independently trained animated Gaussian scene. These three clips
are not a statistically representative sample of games or studios.

| Diagnostic input | Drawings | WSP B | Flux B | Fewer bytes | Encode × | Sequential ms | Shuffled ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sintel trailer | 32 | 965,363 | 891,339 | 7.7% | 14.8× | 46.19 → 63.67 | 77.94 → 66.00 |
| Big Buck Bunny trailer | 32 | 1,009,220 | 947,280 | 6.1% | 13.9× | 41.23 → 35.22 | 66.73 → 56.94 |
| Isometric walk | 96 | 1,271,580 | 1,206,245 | 5.1% | 35.3× | 13.70 → 17.23 | 22.47 → 17.23 |
| Six pixel effects | 86 | 268,685 | 210,732 | 21.6% | 20.7× | 4.23 → 4.99 | 5.75 → 5.08 |

The first transfer experiment **lost** on both films (1,026,200 and
1,215,365 bytes). Those failures motivated cross-frame geometry reuse,
a max-of-minima surface, indexed colors and paint edits over copied runs.
The first sprite and effect results were 1,206,245 and 264,138 bytes.
These four workloads were consequently reclassified as diagnostics.
Across all seven game/film inputs: 366 drawings, 34,423,296 raw bytes,
5,846,582 → 5,047,142 B (13.7% smaller), 21.5× faster serial encode,
14.3% more sequential time and 16.7% less shuffled time.

Six-worker encoding also regenerated the same files as serial on all seven.
On the three reserved inputs WSP → Flux was 1,019.832 → 48.472 ms (21.0×).
With the same six-worker prefetch policy, full-clip decode took 13.636 →
13.926 ms (2.1% more). For all seven it was 53.208 → 55.370 ms. This improves
wall time over serial batch processing but does not show a relative prefetch
win. Single-drawing latency, frame delivery under GPU load and disk/network
I/O were not measured by these in-memory timings.

## Original examples and static control

| Input | Drawings | WSP B | Flux B | Fewer bytes | Encode × | Sequential ms | Shuffled ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Showa | 48 | 7,809,602 | 6,426,384 | 17.7% | 23.1× | 245.86 → 207.88 | 407.10 → 231.44 |
| Registered | 48 | 6,118,372 | 4,766,223 | 22.1% | 22.6× | 292.77 → 206.26 | 408.64 → 192.04 |
| Koi | 96 | 9,704,009 | 4,787,651 | 50.7% | 200.6× | 51.98 → 39.88 | 96.56 → 73.42 |
| Train prefix, static | 1 | 7,053,629 | 6,682,074 | 5.3% | 16.5× | 16.20 → 15.09 | 15.65 → 14.65 |

The three original files are **development data**. The large harmonic win
on procedurally ordered koi is not an estimate for normal game assets.
Train is an 8 MiB prefix of the [antimatter15 demo input](https://huggingface.co/cakewalk/splat-data/resolve/main/train.splat),
262,144 consecutive 32-byte records, used while developing scan prediction.
It says nothing about temporal savings.

[Timing CSV](measurements.csv) · [Hashes, counts and packet kinds](streams.csv) ·
[Algorithms and sources](research.md) · [Format](format.md)

## Method

* Local Intel Core i7-1270P, Windows x64, Rust 1.93.1 GNU, release profile,
  thin LTO, one codegen unit, locked Zstd 1.6.0. WSP2 used level 16; WSP6
  used level 9 and motion, including pack → track → tree → accelerate.
  These are the reference settings, **not matched compression effort**.
  Flux uses levels 1–3 plus its own transforms. A speedup over a level-16
  offline encoder is not a speedup over every fast WSP setting.
* The original WSP streams and all generated references were re-encoded
  identically. The in-memory comparison gives each encoder the same raw
  drawings and the same mandatory cuts (all input keys). WSP input cloning,
  WSP decoding to obtain source drawings and correctness checks are outside
  the encode timers. Flux planning, table construction and framing are inside.
* Alternate execution order per pass, fresh decoder and empty reference
  cache per pass, identical seeded Fisher–Yates shuffles, including directory
  reading, checksums and reconstruction. Serial: process affinity mask 4,
  five passes for animation transfers and three for original and static
  controls. Parallel: six Rayon workers, three passes, no fixed affinity.
  The pinned comparison preceded the addition of range prefetch and shared
  immutable table ownership; the subsequent parallel run also records serial
  timings with the final binary. Worker count designates encoder and prefetch
  workers; the sequential and shuffled columns always measure serial playback.
* Percentages use summed bytes or summed per-clip medians, not an unweighted
  average of ratios. Timing moved under laptop load. No confidence intervals,
  cross-host, mobile, GPU or universal speed claim. The first four animation
  comparisons were used to diagnose deficiencies; the three reserved inputs
  were not timed in Flux until the codec was frozen.
* Every one of the 559 real or derived drawings was compared in shuffled
  order with decoded WSP and again after unpacking the Windows build against
  the source files. Showa additionally matched all upstream pre-encode SHA-256
  values. Separate native CLI checks exercised irregular records, changed
  counts, noncanonical order, exception floats, metadata and holds, rejection
  of invalid ticks, corruption rejection and motion prediction. Only the
  actual clips are scored. The tests are finite evidence, not a formal proof.

## Reproduce

Build from the round-one revision and fetch the original examples in a sibling
directory. Use a fresh output directory. The fitter is the upstream C++
program, unmodified. Python fixture dependencies are listed in the scripts.

```sh
git clone https://github.com/HaileyStorm/FluxSplat.git flux-round1
cd flux-round1
git checkout ff8d2fee0b86c31f921a519fa41a4b519da9ddcc
cargo build --locked --release -p sub-windsplat-cli --bin wsp --bin flux
git clone https://github.com/waltwildwest/wind-splat.git ../wind-splat
git -C ../wind-splat checkout 210b182779325397716ea521abb6f076a5ea2064
g++ -O3 -std=c++17 ../wind-splat/examples/matte.cpp -o matte
target/release/flux compare ../wind-splat/docs/showa/showa.wsp 3
python docs/fixtures.py ./matte target/release/wsp ./assets ./fixtures
target/release/flux compare fixtures/sintel.6.wsp 5
target/release/flux --parallel compare fixtures/sintel.6.wsp 3
```

Use `RAYON_NUM_THREADS=6` for the worker comparisons. For the Windows
run, Rust's GNU host used `-C link-self-contained=yes` and the bundled
GNU self-contained library directory on `LIBRARY_PATH`. Append `.exe`
where needed. The input WSP CLI uses a hard link to finalize each new file.
On a normal configured Rust host the standard commands above suffice.
The WSP and Flux executables are separate programs. The static scan was
packed with `wsp pack train.wsp --level 16 --group 1 train-prefix.splat`.

### Assets, attribution and limits

Put the following files under `assets/`. [fixtures.py](fixtures.py) processes
available files; optional trailing names restrict it to specific clips. No
source media are included. OpenCV 4.13.0 and NumPy 2.4.2 were used here.

* [Sintel trailer](https://download.blender.org/durian/trailer/sintel_trailer-720p.mp4)
  as `sintel.mp4`, © 2010 Blender Foundation / www.sintel.org,
  [CC BY 3.0](https://durian.blender.org/sharing/). Start at 12 and 30 s.
* [Big Buck Bunny trailer](https://download.blender.org/peach/trailer/trailer_720p.mov)
  as `bunny.mov`, © 2008 Blender Foundation / www.bigbuckbunny.org,
  [CC BY 3.0](https://peach.blender.org/about/). Start at 10 and 19 s.
* [Elephants Dream teaser](https://download.blender.org/demo/movies/elephantsdream_teaser.mp4.zip),
  extract the MP4 as `elephants-blind.mp4`. © 2006 Blender Foundation /
  Netherlands Media Art Institute / www.elephantsdream.org,
  [CC BY 2.5](https://orange.blender.org/blog/creative-commons-license-2/).
  Start at 25 and 50 s, the integer thirds of the teaser.
* [Grab3D isometric character](https://grab3d.com/sprites/character-sprites/),
  [archive](https://grab3d.com/dl/2d/character-sprites/character-sprites-8-directions-witch.zip)
  as `witch.zip`. All eight directions at 256 px, 12 walk and 8 run poses per
  direction. [Zuujis pixel effects](https://github.com/zuujis-cc0/free-game-assets-effects),
  [archive](https://github.com/zuujis-cc0/free-game-assets/releases/download/v1.0.0/zuujis-pixel-effects.zip)
  as `effects.zip`. All six 96 px strips, 86 poses. Both archives describe
  CC0 assets with AI involvement. Use 12 ticks/s for these game controls.
* [Khronos Fox](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/Fox/README.md):
  PixelMannen model (CC0), © 2014 tomkranis rig/animation and © 2017
  @AsoboStudio and @scurest glTF conversion ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
  Place [Fox.glb](https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/Fox/glTF-Binary/Fox.glb)
  beside [prepare_fox.py](prepare_fox.py) and invoke that script from an empty
  output directory. Sample the Run action at 24 uniform times (end excluded),
  skin the mesh, evaluate ten fixed barycentric locations on each of 576
  triangles and store position, fixed scales, texture color and normal-aligned
  rotation. Use `wsp pack fox.wsp --level 16 --group 12 --fps 2880/139 --timeline timeline.tsv`.

Film runs use 16 drawings each, every other frame, resized to 512×288.
Game sprites are composited over cyan. A cyan border of eight pixels on
each side provides the required matte reference. The upstream fitter
is intended for isolated subjects: it may key out cyan in a film or
produce artificial relief on full-scene inputs. These are reproducible
**record** tests of narrative content, not native 3D movie captures, visual
quality comparisons, or compression relative to H.264. The source clips, cuts,
file names and hashes are never inputs to the predictors. Only the supplied
fitted records and their metadata enter encoding; the decoder needs FLX1 alone.
