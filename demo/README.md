# SplatReel player

[Play Moon tide](https://haileystorm.github.io/splatreel/#moon) and drag the jellyfish to change the 3D viewpoint. Watch the nearer strands shift against the ones behind them. Koi pond shows the fixed-view alternative. In the [depth-guided sample](https://haileystorm.github.io/splatreel/fit/#scene), choose **Fit and encode** and move **Camera shift** to try parallax yourself.

Pause on a drawing, switch to **Centers** or **Depth**, then open **Inspect**. Click anywhere on the image to select the closest projected center, or enter its position in drawing order. The panel shows the decoded record, its exact bytes, the packet type, its key and the camera. **Save drawing** exports every record of the displayed drawing in order.

| Play the splats | Drawings | Records per drawing | Raw bytes | Complete file | Watch the render |
|:--|--:|:--|--:|--:|:--|
| [Moon tide](https://haileystorm.github.io/splatreel/#moon) | 96 at 24 fps | 21,887 × 32 B | 67,236,864 | [8,080,942 B](assets/moon.sreel) | [4 s MP4](https://haileystorm.github.io/splatreel/assets/moon.mp4) |
| [Koi pond](https://haileystorm.github.io/splatreel/#koi) | 144 at 24 fps | 28,052 × 16 B | 64,631,808 | [4,349,032 B](assets/koi.sreel) | [6 s MP4](https://haileystorm.github.io/splatreel/assets/koi.mp4) |
| [Portrait](https://haileystorm.github.io/splatreel/#portrait) | 100 at 10 fps | Variable × 32 B | 100,996,192 | [8,924,968 B](assets/portrait.sreel) | [10 s MP4](https://haileystorm.github.io/splatreel/assets/portrait.mp4) |

[![Moon tide, a glowing jellyfish](assets/moon.webp)](https://haileystorm.github.io/splatreel/#moon)

[Moon tide](source/moon.py) uses camera-space splats to draw a glowing jellyfish. Drag horizontally to turn it. The colors add together, so a faint strand may be easier to see with **Centers** selected.

[![Three koi swimming among water lilies](assets/koi.webp)](https://haileystorm.github.io/splatreel/#koi)

[Koi pond](source/koi.py) uses screen-space splats. It paints the fish, lily pads, reflections and water in file order. These records have a fixed view. Look at a sequence of drawings in **Inspect** to see which depend on an earlier key.

[![Three views of a synthetic portrait](assets/portrait.webp)](https://haileystorm.github.io/splatreel/#portrait)

**Portrait** uses the visible surface fitted from one synthetic video. The first frame supplies a neutral head shape. Expressions, pose and colors follow the current frame. Each drawing is stored once. The renderer turns it by different angles in the three panels. Turning too far exposes gaps and approximate edges where the camera saw too little.

## What's in the file

The [format](../docs/format.md) stores records, a timeline, camera values, prediction data and checksums. The [player](player.mjs) downloads the selected file, decodes it in the browser and follows its timing. The choice of light accumulation, painter blending or the three portrait views belongs to the [scene renderer](scenes.mjs). The main player draws the decoded splats. The MP4 links above are separate renders of those same records.

The selected thumbnail loops silently while visible. **Source** shows the [original synthetic portrait video](assets/portrait-source.mp4) before fitting. Moon tide and Koi pond began as splats, so their previews show the corresponding **Render**. If reduced motion is enabled or video playback is unavailable, the thumbnails remain still.

Use the arrow keys to step, Home and End to seek, Space to play or pause, and F for full screen where available. Focused buttons and sliders also have their native keyboard actions. With reduced motion enabled, the player waits for Play.

The default path uses WebAssembly workers and a CPU painter. On supported browsers the **WebGPU** option keeps a window of six drawings on the device. Moon tide and Koi pond use the ordered GPU transform. Portrait uses a compact projected-cell packet decoded by the CPU and uploaded for WebGPU rendering. See the [timings and image comparisons](../bench/desktop.md#rendering-the-demos).

## Run locally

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

## Regenerate the examples

Use Python with NumPy for the two original scenes. For Portrait, follow the [model and synthetic clip instructions](../docs/gnm-native.md) for set 02. The [generator](source/pack.py) uses a fresh output path for each scene, verifies decoded camera and timing values and compares every record. For rendering, use Node.js 22 and FFmpeg with libx264 and libwebp.

```sh
cargo build --release --locked -p sub-windsplat-cli --bin splatreel
python3 demo/source/pack.py moon target/examples
python3 demo/source/pack.py koi target/examples
python3 demo/source/pack.py portrait target/examples --video bench/data/set_02.mp4 --model-dir "$models"
node demo/source/render.mjs target/examples
```

The published portrait is the exact file used for the playback benchmarks.
The current `--best` encoder can [pack those same records in 8.08 MB](../bench/desktop.md#stills-and-animation)
using projected tiles. The rendered frames are unchanged.

Pass scene names after the directory to [render](source/render.mjs) only those scenes. Rendering consumes the files in that directory and needs no generator, model or source video.

## Credits

Moon tide and Koi pond are original procedural animations. Portrait was fitted to [Google GNM's synthetic video set 02](https://github.com/google/GNM/blob/aa3c1150a8b0ab75304cd8784a840accb5a47f0c/gnm/prediction/fitter/sample_data/README.md), by Google LLC (GNM Team), under [Apache 2.0](assets/Apache-2.0.txt). See the [sample notice](assets/NOTICE.txt) for modifications and fitting credits. The project [license](../LICENSE), [credits](../NOTICE.md) and [WebAssembly notices](third-party.txt) accompany the player.
