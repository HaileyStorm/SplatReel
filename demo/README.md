# SplatReel player

[Play Moon tide](https://haileystorm.github.io/splatreel/#moon) and drag the jellyfish to change the 3D viewpoint. Watch the nearer strands shift against the ones behind them. Koi pond shows the fixed-view alternative. In the [depth-guided sample](https://haileystorm.github.io/splatreel/fit/#scene), choose **Fit and encode** and move **Camera shift** to try parallax yourself.

Pause on a drawing, switch to **Centers** or **Depth**, then open **Inspect**. Click anywhere on the image to select the closest projected center, or enter its position in drawing order. The panel shows the decoded record, its exact bytes, the packet type, its key and the camera. **Save drawing** exports every record of the displayed drawing in order.

| Play the splats | Drawings | Records per drawing | Raw bytes | Complete file | Watch the render |
|:--|--:|:--|--:|--:|:--|
| [Moon tide](https://haileystorm.github.io/splatreel/#moon) | 96 at 24 fps | 21,887 × 32 B | 67,236,864 | [8,080,942 B](assets/moon.sreel) | [4 s MP4](https://haileystorm.github.io/splatreel/assets/moon.mp4) |
| [Koi pond](https://haileystorm.github.io/splatreel/#koi) | 144 at 24 fps | 28,052 × 16 B | 64,631,808 | [4,349,032 B](assets/koi.sreel) | [6 s MP4](https://haileystorm.github.io/splatreel/assets/koi.mp4) |
| [Portrait](https://haileystorm.github.io/splatreel/#portrait) | 100 at 10 fps | Variable × 32 B | 100,996,192 | [8,924,968 B](assets/portrait.sreel) | [10 s MP4](https://haileystorm.github.io/splatreel/assets/portrait.mp4) |

## Demo inputs

The two animations started as splats. Only Portrait started as video.
None used an external depth map, mask, reference file, mesh, EdgeTAM or
Depth Anything. The main player needs no model or original video.

| Sample | Original input | Camera | CPU encoding |
|:--|:--|:--|:--|
| [Moon tide](#moon-tide) | Procedural 3D splats | Scripted pinhole | Ordered, 8 threads |
| [Koi pond](#koi-pond) | Procedural screen-space splats | None | Ordered, 8 threads |
| [Portrait](#portrait) | [One synthetic video](assets/portrait-source.mp4) and GNM Lite | Default pinhole | Best, 4 threads |

Run the commands below from the repository root. The [packing script](source/pack.py)
uses a fresh path for each output and checks every drawing, timing and
camera after decoding. Each file uses the [SRL1 format](../docs/format.md)
with one tick per drawing, no skipped frames and a maximum group of 12.

```sh
cargo build --release --locked -p sub-windsplat-cli --bin splatreel
```

The two procedural generators require Python and NumPy. For each frame
they write the splats directly, along with a timeline. The commands
under each recipe show the wrapper first, then the equivalent internal
CLI step. The wrapper manages the temporary paths.

### Moon tide

[![Moon tide, a glowing jellyfish](assets/moon.webp)](https://haileystorm.github.io/splatreel/#moon)

[Moon tide](source/moon.py) generates 21,887 camera-space splats per
drawing (32 bytes each, random seed 921). The generator supplies the
motion, geometry, color and camera. No video, image, tracking or fitting
step is involved. The 1280 × 640 camera has focal lengths of 1,792 px
and center (640, 320). The encoder packs 96 drawings at 24 fps.

```sh
python3 demo/source/pack.py moon target/examples
# Inside the wrapper, using its generated timeline
# splatreel --threads 8 --ordered pack moon.sreel 32 1280 640 24/1 12 timeline.tsv
```

[Drag the jellyfish](https://haileystorm.github.io/splatreel/#moon)
to turn the view up to 32° in either direction. The renderer adds the
light from overlapping splats. **Centers** reveals individual strands.
[Playback and export](#playback-and-export) uses the recorded 3D positions.

### Koi pond

[![Three koi swimming among water lilies](assets/koi.webp)](https://haileystorm.github.io/splatreel/#koi)

[Koi pond](source/koi.py) animates 28,052 screen-space splats per
drawing (16 bytes each, random seed 153). It generates the fish, lily
pads, reflections and water in painter order. No video, image, camera,
tracking or fitting step is involved. All four lens fields are zero.
The encoder packs 144 drawings at 1280 × 640 and 24 fps.

```sh
python3 demo/source/pack.py koi target/examples
# Inside the wrapper, using its generated timeline
# splatreel --threads 8 --ordered pack koi.sreel 16 1280 640 24/1 12 timeline.tsv
```

[Play the fixed view](https://haileystorm.github.io/splatreel/#koi)
and step through **Inspect** to see when a drawing depends on a key.
[Playback and export](#playback-and-export) blends splats in file order.

### Portrait

[![Three views of a synthetic portrait](assets/portrait.webp)](https://haileystorm.github.io/splatreel/#portrait)

The only footage was [Google GNM set 02](assets/portrait-source.mp4),
384 × 480 at 10 fps. The [native fitter](../human/track.py) decoded
all 100 frames to RGBA at their original size. It used the default
centered camera with focal lengths of 532.345764 px and center (192, 240).
There was no supplied calibration, extra image or external keyframe.

Follow the [GNM Lite setup](../docs/gnm-native.md#run-locally) for
OpenCV, ONNX Runtime and the pinned files. The CPU run used YuNet
(`face_detector.onnx`), FP32 `landmarks.onnx`, `params.onnx` and
`geometry.npz`. It tracked 729 landmarks in every frame. Frame zero
provided neutral head shape. Pose, expression and color followed each
current frame. The fitter estimated visible depth from the landmarks
and trimmed the outline using color edges. No frame needed a fallback.

```sh
python3 demo/source/pack.py portrait target/examples \\
  --video demo/assets/portrait-source.mp4 --model-dir "$models"
```

To keep intermediate files, run the same two stages separately in fresh
directories. The first writes each RGBA frame, a 729-point head and a
timeline. The second fits the textured surface to 32-byte records and
packs them. The wrapper also compares the result with an ordered encoding.

```sh
python3 human/track.py demo/assets/portrait-source.mp4 target/portrait-input \\
  --model-dir "$models" --device cpu --mode portrait --keyframe 0 --strict --threads 4
target/release/splatreel --threads 4 --best portrait-fit target/head.sreel \\
  384 480 10/1 12 target/portrait-input/portrait/timeline.tsv
target/release/splatreel verify target/head.sreel
```

The [published portrait](https://haileystorm.github.io/splatreel/#portrait)
uses the 8,924,968-byte projected-cell file from the [gallery build](https://github.com/HaileyStorm/SplatReel/tree/e7b7820/demo).
The current `--best` encoder packs the [same records in 8,080,332 bytes](../bench/desktop.md#stills-and-animation)
using projected tiles. [Playback and export](#playback-and-export) draw
one set of records at −18°, 0° and +18° before any viewer adjustment.
Turning exposes approximate edges where the camera could not see behind
the face.

## Playback and export

The [format](../docs/format.md) stores records, a timeline, camera values, prediction data and checksums. The [player](player.mjs) downloads the selected file, decodes it in the browser and follows its timing. The choice of light accumulation, painter blending or the three portrait views belongs to the [scene renderer](scenes.mjs). The main player draws the decoded splats. The MP4 links above are separate renders of those same records.

The selected thumbnail loops silently while visible. **Source** shows the [original synthetic portrait video](assets/portrait-source.mp4) before fitting. Moon tide and Koi pond began as splats, so their previews show the corresponding **Render**. If reduced motion is enabled or video playback is unavailable, the thumbnails remain still.

Use the arrow keys to step, Home and End to seek, Space to play or pause, and F for full screen where available. Focused buttons and sliders also have their native keyboard actions. With reduced motion enabled, the player waits for Play.

The player tries **WebGPU** first and falls back to WebAssembly workers and a CPU painter if WebGPU is unavailable or fails. Choose **CPU** under **Renderer** to keep using it as you switch scenes.

WebGPU keeps a window of six drawings on the device. Moon tide and Koi pond use the ordered GPU transform. Portrait uses a compact projected-cell packet decoded by the CPU and uploaded for WebGPU rendering. See the [timings and image comparisons](../bench/desktop.md#rendering-the-demos).

### Run locally

[Build the workers](../docs/web.md#build). From the repository root, create a fresh static site and serve its directory.

```sh
python3 demo/source/site.py target/gallery
python3 -m http.server 8000 --bind 127.0.0.1 --directory target/gallery
```

Open <http://127.0.0.1:8000/>. The [staging script](source/site.py) copies only the player, its runtime, the three examples and notices. The gallery works in a subdirectory and needs no cross-origin isolation.

The **Fit a clip** link opens the [video fitter](https://haileystorm.github.io/splatreel/fit/).
To include it in your own site, follow [static hosting](../docs/web.md#stage-a-static-site).
The [point study](https://haileystorm.github.io/splatreel/fit/#scene) supplies its own
color and depth. Fit the sample to try the camera shift without installing
models.

### Render the MP4s

After building the [WebAssembly workers](../docs/web.md#build) and running
the packing commands above, use Node.js 22 and FFmpeg with libx264 and
libwebp. Use fresh output paths. Omit the names to render all three.

```sh
node demo/source/render.mjs target/examples moon koi portrait
```

The [exporter](source/render.mjs) decodes the files on the CPU, paints
each drawing in the browser renderer's default view, and writes one RGB
frame per tick. Moon tide and Koi pond render at 1280 × 640. The portrait
triptych renders at 1152 × 576. FFmpeg uses H.264, CRF 15, the slow
preset, three threads, YUV 4:2:0, fast start and no audio. It also
exports WebP posters at quality 92 from drawings 0, 42 and 66 respectively.

## Credits

Moon tide and Koi pond are original procedural animations. Portrait was fitted to [Google GNM's synthetic video set 02](https://github.com/google/GNM/blob/aa3c1150a8b0ab75304cd8784a840accb5a47f0c/gnm/prediction/fitter/sample_data/README.md), by Google LLC (GNM Team), under [Apache 2.0](assets/Apache-2.0.txt). See the [sample notice](assets/NOTICE.txt) for modifications and fitting credits. The project [license](../LICENSE), [credits](../NOTICE.md) and [WebAssembly notices](third-party.txt) accompany the player.
