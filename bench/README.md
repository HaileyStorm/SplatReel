# CPU benchmarks on the Core i7-1270P

[Ryzen desktop, GPU and still images](desktop.md) · [Additional inputs](extra.md)

**21 animations · 887 drawings · 6,879,089 splats · 114,515,728 raw bytes**

SplatReel encoded at 5.02 million records/s and decoded sequentially at
13.35 million records/s. All 21 animations and the separate performance
capture round-tripped exactly.

[Measurement CSV](results.csv) · [Record and stream hashes](checksums.csv) ·
[Source manifest](sources.json) · [Reproduction](#reproduce)

## Games and films

Complete files, one thread. Milliseconds are summed clip medians. MB/s uses
the number of uncompressed record bytes divided by elapsed time in decimal
megabytes. Shuffled playback visits every drawing once in a fixed permutation.

| Codec | Packed B | Ratio | Encode ms | Seq ms | Shuffled ms | Encode MB/s | Seq MB/s | Shuffled MB/s |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| SplatReel | 16,009,924 | 7.15:1 | 1371.42 | 515.42 | 592.69 | 83.5 | 222.2 | 193.2 |
| SubWindSplat (Rust) | 17,179,837 | 6.67:1 | 28614.78 | 629.21 | 970.23 | 4.0 | 182.0 | 118.0 |
| WindSplat (C++17) | 17,179,837 | 6.67:1 | 26456.65 | 1065.02 | 1609.75 | 4.3 | 107.5 | 71.1 |
| Zstandard level 3¹ | 47,934,781 | 2.39:1 | 622.86 | 181.51 | 181.47 | 183.9 | 630.9 | 631.0 |
| Zstandard level 9¹ | 46,452,248 | 2.47:1 | 3339.44 | 177.85 | 174.75 | 34.3 | 643.9 | 655.3 |

¹ Zstandard stores independent compressed records for each drawing. The
figures exclude any external index, timeline, lens data and application
checksums. They are a lower bound on storage for a complete animation.

SplatReel packed 19 of the 21 animations into fewer bytes than WSP and took
less time on 16 of 21 clips in sequential playback when compared with Rust SubWindSplat.
For the rigs as a group, sequential playback took 0.8% more time than Rust
SubWindSplat, while files took 21.4% less space.

## Held-out transfer

Three of the 21 inputs were held back: 142 drawings, 1,014,206 records,
16,730,592 raw bytes. They are included once in the full set above.
Use this subset to assess transfer; the other 18 are development inputs.

| Codec | Packed B | Ratio | Encode ms | Seq ms | Shuffled ms | Encode MB/s | Seq MB/s | Shuffled MB/s |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| SplatReel | 3,384,159 | 4.94:1 | 239.39 | 71.35 | 84.54 | 69.9 | 234.5 | 197.9 |
| SubWindSplat (Rust) | 3,068,957 | 5.45:1 | 4808.14 | 76.64 | 144.68 | 3.5 | 218.3 | 115.6 |
| WindSplat (C++17) | 3,068,957 | 5.45:1 | 4832.29 | 286.61 | 379.73 | 3.5 | 58.4 | 44.1 |
| Zstandard level 3¹ | 7,811,741 | 2.14:1 | 149.88 | 41.61 | 36.91 | 111.6 | 402.1 | 453.3 |
| Zstandard level 9¹ | 7,592,940 | 2.20:1 | 555.84 | 34.24 | 34.58 | 30.1 | 488.7 | 483.8 |

**SplatReel used 10.3% more space here**, even though both game clips shrank.
The 380,948 extra bytes on *WING IT!* outweighed the 65,746 bytes saved on
Ninja and Wolf. The WSP stream used 23 delta drawings; SplatReel selected 32
independent surface packets with per-drawing geometry fields. This
difference in packet choices is observable in the files. It does not
isolate how much of the difference any one predictor caused.

On this subset SplatReel encoded 20.1× faster, spent 6.9% less time on
sequential playback and 41.6% less time on shuffled playback than Rust
SubWindSplat. Transfer here means a new film title, sprite creator and
rig/action, not a new studio or toolchain. Wolf and Deer share an exporter.
The codec and source selections were [fixed before the blind SplatReel runs](https://github.com/HaileyStorm/SplatReel/commit/ada32be9d0957893fd6b1e7b135927c10c829aed).

## Individual animations

† Held out. WSP bytes are identical for both WSP encoders. The percentage is
the change in bytes relative to WSP. The ratio is raw fitted bytes divided
by the SplatReel file size. The three **sequential** columns include opening
the stream and decoding the whole clip. **p95** is per drawing, in ms, for
SplatReel after opening. Timings include checksum validation.

| Clip | Drawings | WSP B | SplatReel B | Δ size | Ratio | Wind ms | SubWind ms | SplatReel ms | p95 ms |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Sintel | 32 | 965,363 | 891,082 | −7.7% | 8.68× | 48.46 | 60.52 | 82.92 | 3.178 |
| Big Buck Bunny | 32 | 1,009,220 | 946,195 | −6.2% | 11.29× | 83.95 | 94.52 | 42.72 | 4.615 |
| Elephants Dream | 32 | 397,143 | 374,705 | −5.6% | 11.83× | 37.14 | 26.70 | 20.85 | 1.301 |
| Spring | 32 | 1,936,205 | 1,788,421 | −7.6% | 9.67× | 145.51 | 102.83 | 85.30 | 3.552 |
| Caminandes 3: Llamigos | 32 | 1,788,600 | 1,773,186 | −0.9% | 12.46× | 162.27 | 102.17 | 55.45 | 3.606 |
| Cosmos Laundromat | 32 | 1,094,402 | 985,119 | −10.0% | 9.58× | 85.71 | 39.16 | 33.27 | 1.407 |
| Charge | 32 | 972,262 | 923,736 | −5.0% | 8.92× | 74.29 | 60.35 | 60.09 | 3.711 |
| WING IT! † | 32 | 2,414,546 | 2,795,494 | +15.8% | 5.34× | 264.39 | 71.14 | 66.46 | 4.056 |
| Isometric walk | 96 | 1,271,580 | 1,155,305 | −9.1% | 3.24× | 29.49 | 19.02 | 18.22 | 0.178 |
| Isometric run | 64 | 839,855 | 760,274 | −9.5% | 3.22× | 21.43 | 15.09 | 13.47 | 0.254 |
| Pixel effects | 86 | 268,685 | 202,934 | −24.5% | 4.76× | 11.45 | 4.74 | 4.19 | 0.078 |
| Robot HD | 20 | 407,396 | 409,077 | +0.4% | 3.92× | 14.42 | 5.86 | 6.18 | 0.340 |
| Animated Fire | 60 | 172,006 | 121,464 | −29.4% | 4.76× | 6.64 | 2.79 | 2.47 | 0.041 |
| Super Sprite Boy | 30 | 31,404 | 25,211 | −19.7% | 5.81× | 2.14 | 0.79 | 0.47 | 0.028 |
| Hit effects | 58 | 49,162 | 46,131 | −6.2% | 2.58× | 2.76 | 0.78 | 0.92 | 0.024 |
| Mushroom Monster | 19 | 76,645 | 61,010 | −20.4% | 6.16× | 3.99 | 1.78 | 1.66 | 0.100 |
| Ninja † | 78 | 193,695 | 164,279 | −15.2% | 4.83× | 13.54 | 4.07 | 3.72 | 0.061 |
| Fox · surface samples | 24 | 1,094,736 | 622,253 | −43.2% | 7.11× | 25.45 | 9.93 | 10.49 | 0.657 |
| Cesium Man | 32 | 1,194,243 | 1,055,303 | −11.6% | 2.27× | 15.77 | 3.99 | 4.19 | 0.220 |
| Deer | 32 | 541,973 | 484,359 | −10.6% | 2.22× | 7.56 | 1.57 | 1.21 | 0.044 |
| Wolf † | 32 | 460,716 | 424,386 | −7.9% | 2.37× | 8.68 | 1.43 | 1.17 | 0.041 |

## Real Gaussian capture, separate control

[DyNativeGaussian: Kungfu Fan](https://huggingface.co/datasets/LeeXiangNO1/DyNativeGaussian_sequence)
is a performance capture, outside the game and film totals. From 14,792,000
bytes in eight drawings, SplatReel stored 12,036,471 bytes (1.23:1), **2.3% more**
than either WSP encoder. It decoded sequentially at 580.3 MB/s versus
646.8 MB/s for Rust and 124.9 MB/s for C++. Capture results are in
[results.csv](results.csv) under `kungfu`.

## Method

Measured 30 December 2026 on an Intel Core i7-1270P laptop, Windows x64.
Rust 1.93.1 GNU, locked release profile, thin LTO, one codegen unit.
GCC 15.2.0, C++17, `-O3 -DNDEBUG`. Both drivers link the same Zstandard
1.6.0 build. Timings are pinned to logical CPU 2; the six-worker
correctness check is separate. Five passes per clip per operation.
Percentages and speedups use sums of clip medians, never means of ratios.

* **WindSplat** is [waltwildwest/wind-splat 0.6.0, C++17](https://github.com/waltwildwest/wind-splat/tree/210b182779325397716ea521abb6f076a5ea2064).
  [wind.cpp](wind.cpp) includes its codec source directly, substituting a
  borrowed in-memory reader for file I/O. It includes materializing
  intermediate output streams. The same driver times plain Zstd.
* **SubWindSplat** is the Rust port, based on
  [sub-net/SubWindSplat 0.9.1](https://github.com/sub-net/SubWindSplat/tree/117bc252fb487ea84fb2f31fd652204d93f771b4).
  The [SplatReel CLI](../crates/sub-windsplat-cli/src/bin/splatreel.rs) runs the
  fork's Rust WSP implementation and SplatReel in one process, alternating their
  order each pass. The fork includes equivalent loop and validation rewrites.
* WSP6 uses level 9, group 4 and motion with pack → track → tree →
  accelerate. WSP2 uses level 16 and group 12. Both WSP re-encodes had to
  reproduce the input bytes. SplatReel uses levels 1–5 and different predictors.
  **The encoder effort is not matched.** These rates compare concrete
  presets, not the fastest possible settings of each implementation.
* All encoders receive the same fitted data. Both WSP encoders and SplatReel
  take every input key as a required cut. Input decoding and cloning,
  fitting, file I/O and rendering are outside the timers. Planning,
  predictor selection, compression and framing are included. The full
  decode timers start with a fresh decoder per pass. The p95 column is
  the median of five separate passes' nearest-rank 95th percentiles,
  timing each drawing after opening. A drawing counts once, regardless
  of its hold duration.
* The C++ and Rust drivers ran separately. Relative timings vary with
  laptop load, clock speed, caches and compiler. For instance, the
  sequential pass took longer than the shuffled one on Sintel in this
  run. All observations are included. Small differences are weak evidence.
  These measurements do not establish mobile, GPU or cross-host speeds.

## Inputs and verification

[Source URLs, SHA-256, exact selections and attribution](sources.json).
The lossless boundary is **after** fitting or conversion. The codec never
sees movie names or source meshes. No media is bundled.

* The film tests use two segments of 16 alternate frames each, with a
  two-tick hold. Three trailers use the listed second offsets and
  512 × 288 resizing. The other titles use the recorded frame starts at
  one and two thirds, resized to 640 × 360. All are Blender productions.
  These short excerpts are not full films or native camera captures.
* Sprite inputs use the listed actions or cells at 12 Hz. The walk and
  run are two actions on the same character. Grab3D and Zuujis describe
  AI involvement in their CC0 assets. [prepare.py](prepare.py) composites
  transparency over cyan, adds an eight-pixel cyan matte border and pads
  for the grid. The C++ matte fitter may key out cyan or produce synthetic
  depth in full scenes. This benchmark does not measure visual fidelity.
* [Fox](fox_input.py) samples ten positions per triangle over 24 poses.
  [Other rigs](rig_input.py) use one sample per distinct bind position
  and deformed surface area to set the radii, 32 poses at 24 Hz.
* The separate [capture adapter](capture_input.py) uses the
  [first eight pinned PLYs](capture.json) in original vertex order, with
  exp scales, DC color, sigmoid opacity and packed normalized rotations.
  Higher spherical harmonics are discarded. The test clock is 30 Hz.
  This is a noncommercial numerical control only; see the
  [source terms](https://huggingface.co/datasets/LeeXiangNO1/DyNativeGaussian_sequence/blob/e89c1641e51d728cc3e8f38a8ae8f3c468c831d3/LICENSE.md).

The native readers verified records and metadata, including shuffled reads.
For all 895 drawings, serial and six-worker SplatReel output files matched byte
for byte. Parallel unpack matched the original fitted record digests in
timeline order. [checksums.csv](checksums.csv) contains those concatenated
record hashes and the complete SplatReel file hashes. Source conversion can vary
with floating-point libraries or video decoders; compare input hashes before
comparing file sizes.

## Reproduce

To inspect the published measurements, run `python bench/report.py` from
the repository root. No third-party Python modules are needed to read the
CSVs or run the drivers against existing WSP files.

For new measurements, start from a checkout of this repository. Use Rust
and Cargo, a C/C++17 toolchain, Python 3.10+ and Zstd headers and library.
The source adapters here used Python 3.14.2, NumPy 2.4.2, Pillow 12.3.0
and OpenCV 4.13.0. Install NumPy, Pillow and opencv-python in your Python
environment for asset preparation.

```sh
cargo build --release --locked -p sub-windsplat-cli --bin splatreel --bin wsp
git clone https://github.com/waltwildwest/wind-splat.git ../wind-splat
git -C ../wind-splat checkout 210b182779325397716ea521abb6f076a5ea2064
g++ -std=c++17 -O3 ../wind-splat/examples/matte.cpp -o matte
g++ -std=c++17 -O3 -DNDEBUG -I../wind-splat/include -I../wind-splat/src bench/wind.cpp -lzstd -o wind
```

Download the files from [sources.json](sources.json) to a fresh
`../assets` directory under their `file` names. Extract the Elephants Dream
MP4 from its ZIP; leave the sprite ZIPs intact. The default preparation
builds all 21 game/film fixtures. To include the capture control in the same
run, put all eight files in the asset directory using their `name` values and
run the optional capture preparation before measuring.

```sh
python bench/prepare.py ./matte target/release/wsp ../assets ../fixtures
# Optional noncommercial capture:
python bench/prepare.py ./matte target/release/wsp ../assets ../fixtures kungfu
python bench/measure.py cpp ./wind ../fixtures ../cpp.csv --passes 5 --cpu 2
python bench/measure.py rust target/release/splatreel ../fixtures ../rust.csv --passes 5 --cpu 2
python bench/verify.py target/release/splatreel ../fixtures ../checksums.csv
python bench/report.py ../cpp.csv ../rust.csv
```

For just one clip, append its ID (for example `deer`) to the prepare command
and `--only deer` to each driver and verification command. The drivers include the
capture only if its WSP file is present or explicitly requested.
Use fresh output paths. Set `RAYON_NUM_THREADS=6` for verification. Omit
`--cpu 2` where pinning is unavailable.

On Windows add `.exe` to executable paths. This build used the Rust GNU
target with `-C link-self-contained=yes` and its bundled self-contained
library directory on `LIBRARY_PATH`. To link the exact Cargo Zstd build,
use the matching `zstd-sys-*/out/include` and `out/libzstd.a` in place of
the system include path and `-lzstd`. The Rust WSP CLI needs a filesystem
supporting hard links to finalize files.
