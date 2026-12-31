# SplatReel desktop benchmarks

The workstation has an AMD Ryzen 9 7900X (12 cores, 24 hardware threads)
and an NVIDIA GeForce RTX 5090. The inputs are fitted records. Compression
ratios divide the original byte count by the complete file size.

## CPU and WebAssembly

The same 21 animations provide 887 drawings and 114,515,728 bytes of
uncompressed records. Each number below is the total uncompressed MB
divided by the sum of the per-clip median times in seconds. One MB is
1,000,000 bytes. All rows use adaptive compression.

| Threads or workers | Native encode MB/s | Native decode MB/s | Browser encode MB/s | Browser decode MB/s | Browser open ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 319 | 644 | 225 | 326 | 7.4 |
| 2 | 610 | 1,279 | 321 | 595 | 9.9 |
| 4 | 1,005 | 2,371 | 443 | 1,079 | 11.7 |
| 6 | 1,368 | 3,353 | 498 | 1,402 | 13.9 |
| 8 | 1,412 | 4,081 | 527 | 1,756 | 17.3 |
| 12 | 1,618 | 4,439 | 550 | 2,086 | 22.7 |
| 24 | 1,488 | 4,569 | — | — | — |

The [native runs](cpu-desktop.csv) used Rust 1.93.1 on Ubuntu 26.04,
with nine passes per clip for adaptive and ordered, five for human and
best. The [browser runs](web-results.csv) used Vivaldi 8.3.4191.64
(Chromium 156), Wasm SIMD, no cross-origin isolation and GPU acceleration
disabled. We measured five passes after warm-up, including copies and worker
messages. Open time is the median across 21 clips and is excluded from
throughput. One worker is useful for an interactive seek. More workers
help when several drawings are requested together.

The browser reads the same native files, then repacks with every self-key
marked as a cut. Its 21 outputs total 16,016,268 bytes. Ninja accounts
for the 6,344 extra bytes. The same cuts reproduce its exact file with
the native packer. The extra long clips also exercise bounded browser
batches. The [worker benchmark](../web/bench.mjs) verifies the decoded
records and metadata with an independent reader. See [reproduction
instructions](../docs/web.md#reproduce).

### Compression choices

| Profile, 12 native threads | Size | Encode MB/s | Decode MB/s |
|:--|--:|--:|--:|
| Best | 15,620,362 | 243 | 4,448 |
| Human | 15,817,433 | 1,026 | 4,069 |
| Adaptive | 16,009,924 | 1,618 | 4,439 |
| Ordered | 31,679,730 | 5,575 | 10,118 |

Best saves 2.4% over adaptive at about 6.7 times the encoding cost here.
Ordered more than doubles decoding throughput, at nearly twice the size.
The same 12-thread adaptive run on the three new held-out clips measured
1,166 MB/s encoding and 4,326 MB/s decoding. Best measured 157 and 3,566 MB/s
respectively. See the size comparison [below](#new-inputs).

### Matched runs

[Paired measurements](cpu-paired.csv) compare the same 21 inputs and the
same release build settings at `f908650` and `cbe5330`. The order was
A, B, B, A with 11 passes per clip in each run. We averaged the two
aggregate times before converting to MB/s. Single-thread runs were
pinned to logical CPU 10. The OS scheduled the 12-thread runs. Both
builds used 16,009,924 compressed bytes.

| Workload | A MB/s | B MB/s | Change |
|:--|--:|--:|--:|
| 1 thread, encode | 292.5 | 333.2 | +13.9% |
| 1 thread, decode | 658.9 | 660.2 | +0.2% |
| 1 thread, shuffled decode | 550.9 | 555.8 | +0.9% |
| 12 threads, encode | 1,251.8 | 1,508.1 | +20.5% |
| 12 threads, decode | 2,885.3 | 3,954.0 | +37.0% |

This is a shared workstation. Single-thread decode varied from 633 to
690 MB/s between the two B runs. The small decode changes are within
that variation. Parallel gains were larger than the observed run-to-run
spread. Results from the separate scaling sweep above can also vary with
machine load.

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
100,996,192 fitted bytes occupied 8,084,292 bytes as separate files
and 8,080,332 bytes together with `--best`. Each drawing used independent
projected tiles. The difference is exactly 99 file headers. This is a
separate video-fitting example, outside the 21 clips. The [gallery](../demo/README.md)
retains the 8,924,968-byte projected-cell file used for the rendering
measurements below. Both files decode to the same records and cameras.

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

## GPU codecs

On all 27 inputs (1,532 drawings, 633,206,672 raw bytes), CUDA and
WebGPU each produced the same complete ordered files as the native CPU
encoder. The tests supplied the original WSP key constraints. Both GPU
backends checked the actual decoded bytes, timeline and camera values.
The CUDA test also copied the records exposed to a device consumer back
to the host and checked them independently. The ordered files on the
original 21 clips occupied 31,679,730 bytes (3.61×).

The table uses only those **21 clips**, in MB/s. Compare rows within a
backend. Each GPU benchmark timed a matching CPU decode on the same
ordered file in the same run. These are separate runs from the CPU
scaling table. Concurrent workstation load affected the absolute rates.

| Backend | Encode | Decode to host | Decode for device | Matched host CPU decode |
|:--|--:|--:|--:|--:|
| [CUDA](cuda.csv), 12 host threads | 1,865 | 3,456 | 6,362 | 5,670 parallel, 1,634 serial |
| [WebGPU](webgpu.csv), one Wasm instance | 233 | 306 | 423 | 462 serial |

With host output, a parallel CPU was faster. Keeping records on the GPU
avoids downloading the drawings and uploading them again for rendering.
One checksum per tile returns to the host. Device throughput excludes
the renderer. The CPU still handles prediction choices, Zstandard and
packet validation. The [CUDA API](../docs/cuda.md) and
[WebGPU API](../docs/webgpu.md) describe how to consume a device view.

### Where the time goes

The 192-drawing Llamigos input contains 170.51 MB. Values are milliseconds
per complete pass. CUDA event times measure copies on the device stream
and kernels. On WebGPU, upload and readback measure host calls, the GPU
column uses timestamp queries, and wait includes synchronization and
transfers. The columns overlap and exclude different amounts of host work.
Only **Total** measures the whole warm codec operation.

| Llamigos, ordered | Total | Upload | GPU | Readback | Browser wait |
|:--|--:|--:|--:|--:|--:|
| CUDA encode | 90.39 | 7.76 | 0.22 | 10.95 | — |
| CUDA decode to host | 41.56 | 14.60 | 0.58 | 9.15 | — |
| CUDA decode for device | 22.69 | 10.69 | 1.50 | 0.02 | — |
| WebGPU encode | 613.50 | 26.20 | 0.20 | 0.16 | 142.67 |
| WebGPU decode to host | 454.64 | 19.24 | 1.73 | 20.84 | 138.90 |
| WebGPU decode for device | 324.86 | 23.09 | 1.83 | 0.11 | 125.46 |

The native driver measured nine warm passes per clip on a GeForce RTX
5090, compute capability 12.0, driver 620.73.04, CUDA 13.5. It reports
the event timings of the median wall-time pass. The median device setup
across the 27 trials was 152 ms. [Raw data](cuda.csv) includes the first
encode and decode, plus 1, 4, 8 and 24 threads on two clips.

The browser ran five warm passes on the same GPU in a fresh headless
Vivaldi profile, with WebGPU and Vulkan enabled, Vulkan ANGLE, the X11
backend and cross-origin isolation. The browser reported NVIDIA
Blackwell, with no fallback adapter. Setup for the shared device and
pipelines took 144 ms. Each interval is its own median. The benchmark
reused a host output buffer and excluded loading, opening the input and
adding drawings to the encoder. With default headless settings the
browser exposed the API but returned no adapter. A separate Vulkan
run rendered Moon tide without the experimental WebGPU override.
The public player needs no browser flags to run on CPU.

### Overlapping a transfer with CPU work

For large clips the CUDA backend can prepare the next input while a
batch is in flight. The same process measured each mode with 12 threads,
nine passes and checked outputs. Values are warm milliseconds for
device-resident decode. The single-buffer measurement follows the
overlapped measurement, so system load and run order can affect the gap.

| Clip | One staging buffer | Overlap | Time saved |
|:--|--:|--:|--:|
| Llamigos | 27.66 | 22.69 | 18% |
| Spring | 22.51 | 17.59 | 22% |
| Coffee Run | 19.09 | 15.90 | 17% |

The [worker comparison](gpu-workers.csv) uses the same ordered input
and output choices for GPU and CPU workers, including transfer of
results back to JavaScript. On Llamigos, moving from one to eight
WebGPU workers decreased encoding time from 1,093 to 573 ms and
decoding time from 850 to 438 ms. Eight CPU workers took 328 and
132 ms. Multiple GPU workers have separate devices, buffers and
startup costs. For Showa, four GPU workers decoded faster than eight.

### Simultaneous encode and decode

[Duplex](duplex.csv) encodes the 48-drawing Showa capture and decodes
the separate 192-drawing Llamigos clip. The GPU side uses ordered packets
and the CPU side uses adaptive packets. Times are milliseconds for both
jobs. Native tests used 15 repeats and the browser used seven, alternating
sequential and concurrent runs. Disk I/O, input conversion and setup
are excluded. The native file commands also reproduced both independent
outputs byte for byte in both directions.

| Encode / decode | CPU workers + CUDA host workers | Sequential, split | Sequential, full pool | Together |
|:--|--:|--:|--:|--:|
| CPU / CUDA | 8 + 4 | 105.5 | 98.2 | 73.4 |
| CUDA / CPU | 10 + 2 | 98.7 | 71.4 | 62.7 |
| CPU / WebGPU | 12 + browser | 729.0 | — | 676.0 |
| WebGPU / CPU | 12 + browser | 368.2 | — | 299.1 |

The two sequential native columns keep each job's assigned share or let
each use the full 12 threads. The browser uses the same pool in both
cases. The two directions compress different streams. Compare each row
with itself. The browser reuses the saved input keys, which can change
the ordered output size.

To reproduce, use [the CUDA CLI](../docs/cuda.md#cli) and
[the browser drivers](../docs/webgpu.md#measure). Supply the WSP
self-key mask as `cuts` to `bench` for the cross-encoder comparison.
The standalone worker and duplex tests use the keys in their respective
input files.

## Rendering the demos

The [browser renderer test](../demo/source/compare.mjs) decodes and
renders every drawing from the [three gallery files](../demo/README.md)
at full resolution with no display-rate limit. It compares one decode
worker plus the CPU painter with the WebGPU pipeline, including completed
submissions. Medians cover three warm passes, alternating the order.
The player can also use a second CPU painter. These rates describe
throughput, independent of the display refresh rate and the clip's
recorded frame rate.

| Scene | Resolution | CPU drawings/s | WebGPU drawings/s | Speedup |
|:--|--:|--:|--:|--:|
| Moon tide | 1280 × 640 | 26.5 | 187.6 | 7.09× |
| Koi pond | 1280 × 640 | 31.8 | 204.6 | 6.44× |
| Portrait, three views | 1152 × 576 | 24.2 | 130.1 | 5.37× |

[Per-drawing comparisons](player.csv) include normal rendering, centers,
depth, turned views where supported, and nonsequential seeks. For all 12
sample images the mean absolute RGB difference was below 0.47 of 255 per
channel. The painters use different arithmetic and filtering. Lossless
compression guarantees exact decoded records. It does not guarantee
identical pixels across renderers. The portrait uses CPU projected-cell
decode followed by rendering on the GPU.

To repeat the test, build the WebAssembly files, serve `demo/` and `web/`
as siblings on a local server and import `compare` from
`demo/source/compare.mjs` in a browser module. Run `await compare("moon")`,
`await compare("koi")` and `await compare("portrait")`.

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
