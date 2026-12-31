# SplatReel

**SplatReel turns images and video into Gaussian splats, then compresses the fitted splats losslessly for seekable playback.** Supply a reference drawing or keyframes to guide the fit, start from the pixels alone, or pack your own splats directly.

On **21 game and film animations**, SplatReel stored **114.52 MB in 15.62 MB** with `--best`. Every one of the 887 drawings decoded byte-for-byte, in painter order, with its original timing and camera values.

| Same 6,879,089 splats | Stored bytes | Compression |
|:--|--:|--:|
| **21 animations · best** | **15,620,362** | **7.33×** |
| 21 animations · adaptive | 16,009,924 | 7.15× |
| 887 separate stills · best | 18,150,833 | 6.31× |
| 21 animations · ordered for GPU playback | 31,679,730 | 3.61× |

The sizes include all headers, indexes, shared data and checksums. Fitting approximates the source image. These ratios compare the fitted records with the complete `.sreel` files. They don't measure compression of the original movie.

[Desktop and held-out results](bench/desktop.md) · [Codec comparisons](bench/README.md) · [Stills vs. sequences](bench/stills.csv) · [How it works](docs/design.md) · [Format and Rust API](docs/format.md) · [Browser API](docs/web.md)

## What you can make

- **Full frames.** Fit an image or every frame of a video to screen-space splats. No model is required. Optional face tracking protects fine detail around a face while keeping the rest of the frame.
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

For **optional references**, pass `--raster-guide first.raw` for an aligned drawing, or a timed `.sreel` guide for several drawings. In portrait mode, `--keyframe 0` holds the first estimated neutral shape. Use `--reference 0=first.splat --reference 48=next.splat` for calibrated 729-point head references. See [video and portrait fitting](docs/gnm-native.md) for the local model files and camera requirements.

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

Build with `--features cuda` for NVIDIA acceleration. Use `--cuda` before a command for the ordered GPU path. The CPU handles entropy coding and can decode other packet kinds. The `duplex` command can encode one clip on the CPU while decoding another on CUDA, or reverse the roles.

[Build the WebAssembly workers](docs/web.md#build) and run `python3 web/serve.py` to open the local video fitter. Select files on your device for [optional face guidance](docs/gnm-web.md). [WebGPU](docs/webgpu.md) is optional. The worker pool also runs on CPU-only browsers and Node.js.

[Source](crates/sub-windsplat-core/src/reel) · [License](LICENSE) · [Credits](NOTICE.md)
