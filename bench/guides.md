# Is it worth tracking a subject?

On the bridge, tracking a person raised subject PSNR from **35.3 to
47.6 dB** and increased file size from **10.24 to 11.41 MB**. A rectangle
following the same person gave virtually the same quality at 12.33 MB.
A fixed rectangle missed parts of the moving subject. In a steady close-up,
a fixed box can give the same quality without running a tracker.

[Try the fitter](https://haileystorm.github.io/splatreel/fit/) ·
[Guide setup](../docs/guides.md) · [All detail runs](guides.csv) ·
[3D codec runs](scene-codec.csv)

## Full-frame detail

Each entry gives **subject PSNR in dB / complete file size in decimal MB**.
Higher PSNR means less RGB error. Each run uses the same opaque source
pixels and adaptive compression of 16-byte registered drawings.

| Clip | Plain | Fixed box | Moving box | EdgeTAM with 3 px margin |
|---|---:|---:|---:|---:|
| Koi, 144 frames | 35.7 / 21.83 | 36.8 / 24.44 | 50.2 / 25.46 | **50.2 / 24.99** |
| Bridge, 96 | 35.3 / 10.24 | 43.5 / 12.46 | 47.6 / 12.33 | **47.6 / 11.41** |
| Close-up, 60 | 35.6 / 4.99 | 46.4 / 7.90 | 46.4 / 7.79 | **46.4 / 6.43** |
| Synthetic set_02, 100 | 35.8 / 3.24 | 44.8 / 6.70 | 45.5 / 6.66 | **45.4 / 6.37** |

The moving box is the bounding rectangle of each EdgeTAM mask. This
control gives the rectangle exactly the same tracking information. Both
boxes are filled with 255. The tracked silhouette saves space by avoiding
unrelated detail. On set_02 the subject fills much of the image and strong
guidance nearly doubles the file size. For facial features alone,
[landmark guidance](fitting.md) cost less on this clip.

The three-pixel margin protects mixed pixels at silhouettes. On the
bridge, PSNR in the boundary band rose from 39.1 to 47.3 dB for 187,502
extra bytes over the unexpanded mask. A six-pixel margin cost another
120,260 bytes for 0.46 dB. The CSV also compares 128 and 255 inside the
mask, and a 128-valued ring around a 255-valued mask. `plain` is the
default. `strong_margin` is the three-pixel expansion.

### What counts as the subject?

For Koi, [the labeling script](koi_labels.mjs) decodes the original
drawing and paints the third fish white, all other splats black. Opacity
and painter order stay unchanged. This gives the fish's exact contribution
to the rendered color, including its translucent fins and overlying water
highlights. At a threshold of 128/255 the mean per-frame intersection over
union was **88.9%** for [SAM 2.1 Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny)
and **87.1%** for [EdgeTAM](https://huggingface.co/facebook/EdgeTAM).
At 64/255 it was **95.6%** and **95.2%**. These comparisons use the
unexpanded binary predictions. Neither is a reliable alpha matte.

For the three human clips, the scoring regions come from an independent
[SAM 2.1 Tiny run](sam2_masks.py) given the same first-frame box. These
are estimates. As a separate check on the two film shots, EdgeTAM matched
127 of 128 [hand-marked sample points](guide_points.json), SAM 2.1 Tiny
126 of 128. Use the majority in a 5×5 window around each marked center.
The coordinates in the file are half resolution, foreground list first.
The check covers eight frames, with some ambiguity around fingers and
the moving mechanical arm. It cannot establish whole-mask accuracy.

[guide_quality.py](guide_quality.py) decodes the drawings and fills each
square cell like the fitter's front view. It pools squared RGB error
over pixels and frames before converting to PSNR with peak 255. The
boundary is the difference between 7×7 dilation and erosion of the scoring
region. `marked_db` uses 13×13 windows around the hand-marked foreground
points. No mask or depth measurements are part of the lossless guarantee.

## Full-scene depth and compression

We added a [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2)
map and the unexpanded EdgeTAM mask to each frame. The resulting 32-byte
camera-space cells were identical inputs to each codec profile. Numbers
below use three timed in-memory passes per clip on a Ryzen 9 7900X with
12 threads, summing the per-clip median times. Decoded records were
compared byte for byte. These runs include all 400 frames, with
**1,037,834,496 bytes** of raw fitted records.

| Profile | Complete bytes | Ratio | Encode MB/s | Decode MB/s |
|---|---:|---:|---:|---:|
| Best | 66,979,509 | 15.49× | 648 | 4,405 |
| Human | 77,504,197 | 13.39× | 1,583 | 6,707 |
| Adaptive | 79,916,012 | 12.99× | 3,880 | 6,142 |
| Ordered | 196,075,750 | 5.29× | 3,551 | 9,871 |

These profiles encode the same already-fitted geometry and color. The
benchmark reads the human-profile files first and treats their keys as
cuts. The [21-animation corpus](desktop.md) covers other kinds of splats.

Use adaptive for fast encoding and best when size matters more than
decode speed. Best stores depth separately when the original splats
follow the tile order of the registered color fit. It saved 24.2% over
the [earlier projected-cell encoding](https://github.com/HaileyStorm/SplatReel/blob/b6ca84e/bench/scene-codec.csv)
on the same inputs (88,310,920 bytes), with a decode cost. That earlier
best run decoded at 12,176 MB/s. The ordered transform is unchanged,
so its row uses the original run. Throughput varies with system load.

The depth model gives each frame a relative ordering. We mapped its 1st
and 99th percentiles to a virtual range of 800–1,200 mm. To check temporal
stability, take pixels outside the tracked subject on both frames where
no channel changes by more than three levels. For each consecutive pair
measure mean absolute movement along Z at those pixels, then take the
median over pairs. With the color and depth filter, the bridge result
fell from 1.27 to 0.52 virtual mm, the close-up from 3.00 to 1.18,
set_02 from 1.96 to 0.84 and Koi from 3.24 to 1.22. This measures apparent
movement at similar pixels. A real camera can move even when color barely
changes. These figures say nothing about true distance.

## Inference on this PC

The GPU was an RTX 5090. Native ONNX Runtime 1.32.0 used four host
threads, FP32 and CUDA with CPU fallback. Separate profiling confirmed
CUDA execution in all four tracking graphs and the depth graph. Guide
timings include preprocessing, inference, transfers and conversion to a
mask or relative depth array. They exclude model setup, file I/O and
the first frame.

* Across four clips, the median per-frame EdgeTAM time ranged from
  61.5–64.7 ms when returning intermediates to the host. Reusing the
  high-resolution tensors on the GPU and packing RGB directly into
  channel planes reduced that range to **29.4–32.0 ms**. The resulting
  binary masks were identical across all 400 frames. The depth model
  took 9.8–22.9 ms, depending on image dimensions.
* In Vivaldi with ONNX Runtime Web 1.31.1, keeping large intermediate
  buffers on WebGPU reduced the tracking median from 171 to 136 ms
  on frames 2–24 of Koi. On a longer run through all 144 frames, the
  WebGPU medians were 182 ms for tracking and 120 ms for depth. Mean
  mask overlap with native CUDA after the margin was 99.5%. The
  four-frame CPU check on eight isolated Wasm threads took 1.14 and
  1.71 seconds per frame after the first. Browser timings vary with
  load and startup. These are offline fitting options.
* On the 96-frame bridge shot, the native guide tool read local PNGs,
  ran both models and wrote both map series in 6.52 s after 1.63 s
  setup. The browser's combined worker took **31.7 s** from prepared
  RGBA frames and selected local files through model setup, GNM face
  guidance, tracking, depth, scene fitting and ordered WebGPU encoding.
  CPU and WebGPU decoding agreed on all 273,034,080 fitted bytes,
  including out-of-order seeks. With identical native maps, landmarks
  and pixels, the Wasm and native fitters agreed on all 273,822,432
  bytes. Independent inference can change a mask edge or a depth value.

## Reproduce

Use the [model setup](../docs/guides.md#local-model-files), the
[film frames and synthetic video](fitting.md#inputs-and-reproduction)
and fresh output paths. The source for Koi is the decoded gallery
drawing at 1280 × 640. Generate its lossless images and reference masks
with the [browser codec built](../docs/web.md#build).

```sh
node bench/koi_labels.mjs bench/data/koi
clip=bench/data/koi/photos
box=350,45,766,280
cli=target/release/splatreel
python human/guides.py "$clip" bench/data/maps --edgetam "$models" --box "$box" --device cuda
python human/track.py "$clip" bench/data/plain --splatreel "$cli"
python human/track.py "$clip" bench/data/strong_margin --mask bench/data/maps/mask --splatreel "$cli"
python bench/guide_quality.py "$cli" koi bench/data/koi/truth bench/data/plain bench/data/strong_margin
```

Omit `--device cuda` for CPU. Use `--margin 0` to reproduce the raw
silhouette and add `--depth-model "$models/model.onnx"` to generate the
depth maps. For the 3D runs use `--depth` and `--mask` together. The
[scaling tool](../crates/sub-windsplat-cli/examples/splatreel-scale.rs)
accepts `3 12 --best`, `3 12 --human` or `3 12 --ordered` followed
by the four `scene.sreel` paths. The benchmark used OpenCV 5.1.0 and
NumPy 2.6.0 on Python 3.12.

| Clip | First-frame box in source pixels | Frames/s |
|---|---|---:|
| Koi | 350,45,766,280 | 24 |
| Bridge | 454,40,668,359 | 24 |
| Close-up | 109,0,517,359 | 24 |
| set_02 | 60,47,324,466 | 10 |

To reproduce the human scoring masks, use a separate CPU environment
with PyTorch 2.9.1, Transformers 5.27.1, NumPy and OpenCV.
[The reference checkpoint](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5)
needs `config.json` and `model.safetensors` in a local directory. For
the bridge, run `python bench/sam2_masks.py frames/bridge masks/bridge
checkpoint 454 40 668 359`. The outputs are also valid `--mask` inputs.
