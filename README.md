# SplatReel

**SplatReel turns images and video into Gaussian splats with interactive 3D views, then compresses the fitted records losslessly for seekable playback.** [Drag the jellyfish in Moon tide](https://haileystorm.github.io/splatreel/#moon) to change perspective while it plays. [Shift the camera in a depth-guided scene](https://haileystorm.github.io/splatreel/fit/#scene) to see parallax.

Start from pixels alone, supply reference splats or keyframes, or pack your own splats directly. Screen-space fits keep a fixed viewpoint. Depth-guided fits capture visible surfaces, so moving the camera can reveal gaps.

<p align="center">
  <a href="https://haileystorm.github.io/splatreel/assets/splatreel-demo-v3.mp4"><img src="https://haileystorm.github.io/splatreel/assets/splatreel-demo-v3.gif" width="440" alt="Moon tide plays, then pauses as the camera turns through Render, Centers and Depth. A synthetic video appears beside its 3D portrait, followed by three views of Koi pond."></a><br>
  <a href="https://haileystorm.github.io/splatreel/assets/splatreel-demo-v3.mp4">Watch the 29-second demo in 1080p</a> · Silent MP4 · 13.4 MB
</p>

On **400 frames fitted from video** with depth and a tracked subject, SplatReel packed **1.04 GB of 3D splats into 66.98 MB** (15.49×) with `--best`. The [faster adaptive encoder](bench/guides.md#full-scene-depth-and-compression) stored the same splats in 79.92 MB at 3,880 MB/s. On the bridge shot, tracking the person on the right raised [subject detail from 35.3 to 47.6 dB](bench/guides.md) in the screen-space fit. The file grew from 10.24 to 11.41 MB.

On **21 game and film animations**, SplatReel stored **114.52 MB in 15.62 MB** with `--best`. Every one of the 887 drawings decoded byte-for-byte, in painter order, with its original timing and camera values.

| Same 6,879,089 splats | Stored bytes | Compression | Encode MB/s | Decode MB/s |
|:--|--:|--:|--:|--:|
| **21 animations · best** | **15,620,362** | **7.33×** | 243 | 4,448 |
| 21 animations · adaptive | 16,009,924 | 7.15× | 1,618 | 4,439 |
| 21 animations · ordered for GPU playback | 31,679,730 | 3.61× | 5,575 | 10,118 |
| 887 separate stills · best | 18,150,833 | 6.31× | — | — |

Speeds are in-memory codec throughput on a Ryzen 9 7900X with 12 CPU threads. The sizes include all headers, indexes, shared data and checksums. Fitting approximates the source image. The ratios compare the fitted records with complete `.sreel` files.

**[Play and inspect](https://haileystorm.github.io/splatreel/)** · **[Fit a video or image](https://haileystorm.github.io/splatreel/fit/)** · [Try the 3D sample](https://haileystorm.github.io/splatreel/fit/#scene) · [Rendered videos and downloads](demo/README.md)

| [Moon tide](https://haileystorm.github.io/splatreel/#moon) | [Koi pond](https://haileystorm.github.io/splatreel/#koi) | [Portrait](https://haileystorm.github.io/splatreel/#portrait) |
|:--:|:--:|:--:|
| [![Glowing jellyfish](demo/assets/moon.webp)](https://haileystorm.github.io/splatreel/#moon) | [![Koi among water lilies](demo/assets/koi.webp)](https://haileystorm.github.io/splatreel/#koi) | [![Three views of one synthetic face](demo/assets/portrait.webp)](https://haileystorm.github.io/splatreel/#portrait) |
| Procedural 3D splats · 8.32× | Procedural screen-space splats · 14.86× | One video + GNM Lite · 11.32× |

Scrub to a drawing, switch to **Centers** or **Depth**, then choose **Inspect** and pick a splat to see its exact bytes. The three portrait views share one fit. The fitter used the first frame for head shape and inferred depth from tracked landmarks. No demo used a separate depth map, mask or reference file. [See all demo inputs](demo/README.md#demo-inputs).

[Desktop and held-out results](bench/desktop.md) · [Fitting quality](bench/fitting.md) · [Codec comparisons](bench/README.md) · [Stills vs. sequences](bench/stills.csv) · [How it works](docs/design.md) · [Format and Rust API](docs/format.md) · [Browser API](docs/web.md)

## What you can make

- **Full frames.** Fit an image or every frame of a video to screen-space splats. No model is required. Protect fine detail with a box, a mask, EdgeTAM subject tracking or face landmarks.
- **3D scenes.** Supply depth maps or estimate relative depth with Depth Anything V2 Small. Move the camera a little to see parallax across the whole frame. The fit records the surfaces visible in each image. A new viewpoint can expose gaps.
- **3D portraits.** Fit a textured view of a visible head or track 729 camera-space landmarks. An optional reference can keep the head shape consistent as expressions change. The fit estimates one face and the visible surface. It cannot reconstruct the back of the head or an entire 3D scene.
- **Existing splats.** Pack 16-byte registered drawings, 32-byte splats or a WindSplat animation. A seek reads at most one key and one target packet after opening the index. A held pose needs only one drawing.

Playback needs no source image, reference, mesh or model.

## Try a video or image

Build the Rust CLI with Cargo, Rust 1.87 or newer and a C compiler for Zstandard. The video adapter also uses Python, NumPy and OpenCV.

```sh
cargo build --release --locked -p sub-windsplat-cli --bin splatreel
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy opencv-python-headless
python human/track.py clip.mp4 output --splatreel target/release/splatreel
target/release/splatreel verify output/raster.sreel
target/release/splatreel extract output/raster.sreel 0 first.raw
```

Substitute a PNG or a directory of images for the movie. Use a fresh output directory. The local adapter writes uncompressed intermediate frames, so allow space for them.

For **subject detail and depth**, use `--mask masks/` for grayscale masks and `--depth depth/` for 16-bit camera depth in millimetres. See [guide options and local models](docs/guides.md). To try it without a model, open the [3D sample](https://haileystorm.github.io/splatreel/fit/#scene), choose **Fit and encode**, then move **Camera shift**.

For **optional references**, pass `--raster-guide first.raw` for an aligned drawing, or a timed `.sreel` guide for several drawings. In portrait mode, `--shot` estimates head shape from the whole track in two passes. Use `--keyframe 0` to hold the first estimated shape. Use `--reference 0=first.splat --reference 48=next.splat` for calibrated 729-point head references. See [video and portrait fitting](docs/gnm-native.md) for the local model files and camera requirements.

## Pack existing splats

```sh
target/release/splatreel --best still pose.sreel 32 1280 720 pose.splat
target/release/splatreel --threads 12 pack scene.sreel 32 1280 720 24/1 12 timeline.tsv
target/release/splatreel --threads 12 encode scene.wsp converted.sreel
target/release/splatreel verify converted.sreel scene.wsp
```

Use one timeline row per drawing, with start tick, hold length, forced cut (0 or 1), four lens values and a path relative to the timeline. Here the first drawing lasts two ticks.

```text
0 2 1 900 900 640 360 poses/idle.splat
2 1 0 900 900 640 360 poses/blink.splat
```

The default encoder selects a predictor from the input. `--best` spends more time comparing actual packet sizes, including different predictors within one drawing. `--human` adds portrait-specific trials. `--ordered` targets GPU playback. All four recover the same fitted bytes.

## Desktop and browser

Build with `--features cuda` for [NVIDIA acceleration](docs/cuda.md). Use `--cuda` before a command for the ordered GPU path. The CPU handles entropy coding and can decode other packet kinds. The [duplex command](docs/cuda.md#two-clips-at-once) can encode one clip on the CPU while decoding another on CUDA, or reverse the roles.

[Build the WebAssembly workers](docs/web.md#build) and run `python3 web/serve.py` to open the local video fitter. Select files on your device for [face guidance](docs/gnm-web.md), [subject tracking or depth](docs/guides.md). [WebGPU](docs/webgpu.md) is optional. The worker pool also runs on CPU-only browsers and Node.js.

Twelve browser workers reached **550 MB/s encoding** and **2,086 MB/s decoding** on the same 21 animations with adaptive compression. For the three demos, decoding and rendering directly on an RTX 5090 through WebGPU was [5.4–7.1× faster](bench/desktop.md#rendering-the-demos) than using a single CPU worker and painter. Returning all records to the host favors CPU workers on this machine.

## How SplatReel compares with WindSplat

SplatReel builds on [SubWindSplat](https://github.com/sub-net/SubWindSplat), the Rust port of [WindSplat](https://github.com/waltwildwest/wind-splat). The Rust WSP encoder in this repository and the original C++ encoder produced byte-identical files.

The [original comparison](bench/README.md#method) ran on one thread of an Intel Core i7-1270P. All three codecs received the same 887 fitted drawings and required keyframes. Sizes cover complete files. Speeds count uncompressed MB processed per second in memory. Encoder effort differed across presets.

| 21 animations | Stored bytes | Encode MB/s | Sequential decode MB/s | Shuffled decode MB/s |
|:--|--:|--:|--:|--:|
| **SplatReel · adaptive** | **16,009,924** | **83.5** | **222.2** | **193.2** |
| SubWindSplat · Rust | 17,179,837 | 4.0 | 182.0 | 118.0 |
| WindSplat · C++17 | 17,179,837 | 4.3 | 107.5 | 71.1 |

SplatReel used **6.8% fewer bytes** overall and produced smaller files on [19 of 21 clips](bench/README.md#individual-animations). WSP was smaller on *Robot HD* and *WING IT!*. Across the [three held-out clips](bench/README.md#held-out-transfer), the larger *WING IT!* file outweighed savings on *Ninja* and *Wolf*, so SplatReel used **10.3% more bytes**.

[Source](crates/sub-windsplat-core/src/reel) · [License](LICENSE) · [Credits](NOTICE.md)
