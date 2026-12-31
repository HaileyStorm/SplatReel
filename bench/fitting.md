# How much does face guidance help?

On two shots from *Tears of Steel*, landmark guidance raised RGB PSNR near
the tracked face from **34.8 to 46.7 dB** on the bridge and from **35.6 to
46.2 dB** in the close-up. The full-frame files grew by **1.6%** and
**10.6%**. The face covers a larger part of the close-up.

[All measurements](fitting.csv) · [Measurement script](fit_quality.py) ·
[Local fitting](../docs/gnm-native.md) · [Browser fitting](../docs/gnm-web.md)

## How much of the frame changes?

The two runs use identical source frames and adaptive compression, with
and without image-space landmarks. The measurements include all 556 frames.
The 16-byte drawings were decoded and painted as aligned square cells,
as in the full-frame fitter preview. Higher PSNR means smaller RGB error.

| Clip | Frames | Face dB, plain → guided | Whole image dB, plain → guided | File MB, plain → guided |
|---|---:|---:|---:|---:|
| Bridge | 96 | 34.75 → 46.69 | 35.61 → 35.67 | 10.24 → 10.40 |
| Close-up | 60 | 35.58 → 46.21 | 35.76 → 36.10 | 4.99 → 5.52 |
| set_01 | 100 | 36.35 → 45.47 | 37.22 → 38.52 | 3.02 → 4.52 |
| set_02 | 100 | 35.61 → 45.65 | 37.15 → 38.76 | 3.24 → 4.98 |
| set_03 | 100 | 36.46 → 45.42 | 37.64 → 39.09 | 2.71 → 4.25 |
| set_04 | 100 | 36.69 → 45.42 | 37.75 → 39.18 | 2.64 → 4.16 |

The face region is the union of 7×7 windows around in-frame GLR landmarks
with predicted uncertainty at most 0.018 crop widths. Both runs use this
same region for scoring. Pool squared errors over all selected pixels,
frames and channels before taking the logarithm, with peak 255. These
figures measure the fit against the opaque source in one view. The
compression step preserves the fitted records exactly.

## How stable is the head?

For the separate 32-byte landmark output, the table shows the median
absolute change in distance between relatively rigid marker pairs from
one drawing to the next. Smaller values indicate steadier geometry.
The last column measures how far the projections fall from the original
image observations. A steadier fit can move slightly farther from them.

| Clip | Per frame, mm | First frame reference, mm | Whole shot, mm | Projection error in px, per frame → whole shot |
|---|---:|---:|---:|---:|
| Bridge | 0.250 | — | 0.229 | 0.326 → 0.282 |
| Close-up | 0.340 | — | 0.217 | 0.164 → 0.123 |
| set_01 | 0.634 | 0.444 | 0.438 | 0.275 → 0.233 |
| set_02 | 0.445 | 0.269 | 0.264 | 0.408 → 0.326 |
| set_03 | 0.344 | 0.279 | 0.274 | 0.242 → 0.258 |
| set_04 | 0.450 | 0.261 | 0.255 | 0.350 → 0.373 |

The first-frame reference came from the corresponding unconstrained fit.
The whole-shot pass used no external reference. To choose the 88 markers,
reshape the expression basis to 383 × 729 × 3, take the Euclidean norm
over the first and last axes and require the lowest quartile and joint 1
weight above 0.95. Of the possible pairs, 3,437 are over 40 mm apart on
the neutral template. Pool all their successive changes. The projection
metric uses all 729 points and each drawing's own camera. Neither metric
establishes true 3D accuracy.

The bridge has a long profile turn. In forward order, 26 frames gave
a direct 3D pose and 70 used a rigid refit against new image observations.
In reverse order, the streaming fit had no usable starting pose for 70
frames. In two passes, 27 direct fits and 69 rigid refits covered all 96
frames, including the leading profile. A rigid refit can miss changes in
expression. The close-up produced 60 direct fits. These are observations
on individual shots, with no subject recognition or automatic cut detection.

## What does tracking cost?

On a Ryzen 9 7900X and RTX 5090 under Linux, with the same 100 decoded
384 × 480 frames from set_01 and FP32 landmarks, native tracking and
729-point fitting took a median **2,936 ms on CPU** across five warm
passes and **404 ms with CUDA** across seven. Setup took 128 and 286 ms,
and the complete first passes took 2,891 and 1,087 ms. Only the image
landmark network moved to CUDA. Both ran with four inference threads and
one OpenBLAS thread. Media decode, export and compression are excluded.
The largest CPU versus CUDA position difference across set_01 and set_02
was 0.00052 mm. A codec comparison should reuse one set of fitted bytes.

In Vivaldi 8.3.4191.64 with cross-origin isolation and ONNX Runtime Web
1.31.1, **tracking alone** took a median **68.4 ms per frame on eight Wasm
threads** or **17.5 ms with WebGPU** on frames 2–100. The first frames
took 211 and 876 ms after 231 and 1,112 ms of setup. The WebGPU run issued
58,883 compute dispatches. These figures include detection when acquiring
a track and parameter estimation. The native numbers also include head
fitting and color sampling.

## Inputs and reproduction

The [film clips](people.json) are two contiguous 864 × 360 excerpts at
24 Hz, selected before the first tracker run. See [people.py](people.py)
for frame extraction and verification. The [Google GNM samples](https://github.com/google/GNM/blob/aa3c1150a8b0ab75304cd8784a840accb5a47f0c/gnm/prediction/fitter/sample_data/README.md)
are synthetic, 384 × 480 at 10 Hz. All four were used to train the
estimator. They can test a codec but cannot establish how well the
estimator generalizes.

Use the [native setup and model bundle](../docs/gnm-native.md#run-locally).
These measurements used Python 3.12.16, NumPy 2.6.0, OpenCV 5.1.0 and ONNX
Runtime 1.32.0. For example, with a local set_01 video and fresh directories,
run the following commands. For image sequences set the same `--fps` on
all runs. Omit the reference run and argument for the film rows.

```sh
export OPENBLAS_NUM_THREADS=1
cli=target/release/splatreel
models=bench/data/gnm
clip=bench/data/set_01.mp4
out=bench/data/measure
python human/track.py "$clip" "$out/plain" --splatreel "$cli"
python human/track.py "$clip" "$out/set_01" --model-dir "$models" --mode both --splatreel "$cli"
python human/track.py "$clip" "$out/first" --model-dir "$models" --reference "$out/set_01/landmarks/0000000.splat"
python human/track.py "$clip" "$out/shot" --model-dir "$models" --shot
python bench/fit_quality.py "$cli" "$models" "$out/set_01" "$out/plain/raster.sreel" --reference "$out/first" --shot "$out/shot"
```
