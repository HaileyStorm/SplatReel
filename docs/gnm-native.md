# Video, still images and mesh-free portraits

[track.py](../human/track.py) takes an ordinary local video, one 8-bit RGB(A)
image, or a directory of images in filename order. It samples each frame. Optional GNM tracking follows **one face**.

| Mode | Use it for | Output per drawing |
|---|---|---|
| `landmarks` (default with models) | A sparse animated head with stable point order | 729 camera-space records in a 32-byte-per-point `.splat` |
| `raster` (default without models) | The entire frame, including bodies, hair and background | Packed RGBA8 and, when available, 729 image-space landmarks to guide the native 16-byte fitter |
| `portrait` | A textured view of the visible head surface | Camera-space 32-byte color splats, fitted from each RGBA frame and tracked head |
| `both` | Comparing the two or measuring reference stability | Both directories, with one shared detection pass |

No source mesh, triangles, training or face recognition are needed. The
head estimate is sparse. It cannot recover the hidden side of a head or
the depth of a whole body. Fitting and sampling are approximate. The
[lossless guarantee](format.md) begins with the fitted record bytes.

## Run locally

For a whole video or one RGB(A) image, only Python, NumPy and OpenCV are
needed in addition to the CLI. The model-free path produces adaptive
screen-space cells at one depth. Use a fresh output directory.

```sh
python human/track.py clip.mp4 output --splatreel target/release/splatreel
python human/track.py frame.png still --codec best --splatreel target/release/splatreel
```

For optional face tracking, use Python, NumPy, ONNX Runtime and OpenCV with
YuNet and FFmpeg support. The following commands explicitly download
dependencies and the [pinned GNM v4 Lite bundle](https://huggingface.co/sayakaaiart/gnm-v4-lite/tree/5c626890145ff9773ec131a3516e336d206893e8).
The adapter itself opens local files only. Keep the model's licenses and
notices with the files. For raster-only use, omit `params.onnx` and
`geometry.npz`.

```sh
python3 -m venv bench/data/human-env
. bench/data/human-env/bin/activate
python -m pip install numpy opencv-python-headless onnxruntime
models=bench/data/gnm
mkdir -p "$models/licenses"
url=https://huggingface.co/sayakaaiart/gnm-v4-lite/resolve/5c626890145ff9773ec131a3516e336d206893e8
for f in face_detector.onnx landmarks.onnx params.onnx geometry.npz LICENSE NOTICE licenses/GNM.txt licenses/YuNet.txt
do
  curl -fL "$url/$f" -o "$models/$f" || exit 1
done
cargo build --release --locked -p sub-windsplat-cli --bin splatreel
export OPENBLAS_NUM_THREADS=1
python human/track.py clip.mp4 bench/data/first --model-dir "$models" --mode both --splatreel target/release/splatreel
python human/track.py clip.mp4 bench/data/face --model-dir "$models" --mode portrait --codec best --splatreel target/release/splatreel
```

The portrait path stores its result in `portrait.sreel`. It places color
cells on a depth field estimated from the visible landmarks. A color-edge
filter trims the outline. Angle changes can expose gaps at the silhouette,
hair or ears. It does not infer an unseen back of the head.

`--device cpu|cuda` selects the landmark network. CUDA needs a matching GPU
build of ONNX Runtime and cuDNN. `--fp16` selects the optional
`landmarks_fp16.onnx`. The independent `--codec` choice is `adaptive`,
`human`, `best`, `ordered` or `cuda`. The last requires the CLI built with
`--features cuda`. Tracking and packing can use different devices.
The CLI defaults to adaptive for raster and human for the two 3D modes.

Choose a fresh output directory on every run. Omit `--splatreel` to export just
the inputs. The adapter writes `landmarks/timeline.tsv` or
`raster/timeline.tsv` beside the numbered files. With `--splatreel` it also asks
the native CLI to create `landmarks.sreel` or `raster.sreel` in the output
root. For a 384 × 480 clip at 10 Hz the equivalent commands are

```sh
target/release/splatreel --threads 4 --human pack bench/data/head.sreel 32 384 480 10/1 12 bench/data/first/landmarks/timeline.tsv
target/release/splatreel --threads 4 human-fit bench/data/frame.sreel 384 480 10/1 12 bench/data/first/raster/timeline.tsv
```

The defaults are four landmark inference threads and a maximum group of
12 drawings. `--threads` also sets the native packer's worker count.
`track.json` reports setup, total input processing and writing, and the
subset spent tracking and fitting. Optional pack times include starting
the CLI, reading its inputs, fitting for raster mode and writing the stream.
They are separate from Python processing. Check the exit code before using
the directory. Failure can leave partial files.

## Guiding the fit with a keyframe or reference

For the full-frame mode, supply an aligned registered drawing or a sequence
of them. Fine cells in a guide encourage the fitter to preserve more detail
at those locations. It samples current colors from the current frame.

```sh
python human/track.py clip.mp4 guided --mode raster --raster-guide first.raw --splatreel target/release/splatreel
python human/track.py clip.mp4 timed --mode raster --raster-guide poses.sreel --splatreel target/release/splatreel
```

A single guide applies throughout. A timed guide uses its own hold lengths
at the input tick rate and must cover the sampled ticks. The guide grid
must match the source grid.

For a steady portrait shot, pick a clear frame to lock the neutral shape and joint
positions while expression, head movement and sampled colors keep changing.
These are **zero-based source frame numbers**, independent of timeline ticks.
An anchor applies from that frame forward until a new anchor, authored cut,
loss or redetection. Supply another anchor after a cut if needed.

```sh
python human/track.py clip.mp4 bench/data/locked --model-dir "$models" --keyframe 0
python human/track.py clip.mp4 bench/data/calibrated --model-dir "$models" \
  --reference bench/data/first/landmarks/0000000.splat \
  --reference 35=bench/data/first/landmarks/0000035.splat
```

`--reference [FRAME=]FILE.splat` implies a keyframe. The default frame is
zero. Each file must contain 729 points in the **same GLR order**, already
aligned to that frame's camera. A generic scene splat has no such
correspondence. The adapter checks length, positive depth and scales,
finite coordinates, and median projection agreement. It accepts the
reference positions and scales at the anchor, estimates a global depth
ratio and rotates local offsets with the head thereafter. Current pixels
supply the colors. Reference color and quaternion bytes are ignored.
Use `--keyframe` alone if there is no independent geometric calibration.

For subsequent frames, a confidence-weighted translation aligns the
locked shape to observed rays. Live image observations have more weight
when the fixed shape would otherwise bias the projection. A missing or
unusable requested anchor is an error. These options affect the 32-byte
track only, including when exporting both modes.

## What the files contain

* YuNet selects a large, confident detection. GLR predicts 729 locations
  and uncertainties from the crop. The tracker retries detection in the
  same frame if the previous crop loses the face. A `.glr` file contains
  interleaved little-endian float32 `x, y, sigma`. Coordinates are in
  source pixels, and sigma is a fraction of the crop side. The sibling
  `.rgba` has top-to-bottom rows without padding.
* The 32-byte path also runs `params.onnx`. It applies the estimated
  shape and expression vectors to the reduced landmark basis, transforms
  the points by the four weighted joints, and adjusts their projections
  toward confident GLR observations. Each record has little-endian float32
  XYZ in camera metres, three float32 scales, RGBA8 and WXYZ8. Positive
  Z points into the image, X right and Y down. The camera-facing splats
  use neutral fourth-neighbour spacing for their radii, 40% thickness,
  and bilinear image samples. Coordinates outside the image can be transparent.
* Every input frame gets a timeline row. On a miss, raster mode keeps the
  pixels and omits the `.glr`. A failed 3D fit produces a clearly different
  fallback, a 27 × 27 grid sampling the **current** frame at a nominal depth
  of one metre. A change between grid and face starts a key. Inspect the
  zero-based `missing_glr` and `fallback_grid` lists in `track.json`, or use
  `--strict` to reject any missing fit. The detector cannot guarantee
  identity continuity across people, occlusions or cuts.
* The grid size stays fixed and each dimension must be at most 4096.
  Video uses the reported constant frame rate, images default to 24 Hz.
  Use `--fps 30000/1001` to specify the tick rate. For authored holds or
  variable durations, also pass `--timing metadata.tsv` with one row per
  decoded image, `start_tick hold_ticks cut fx fy cx cy`. Holds must be
  positive and contiguous. Lens values round-trip as finite float32,
  including signed zeros. If either focal length is nonpositive the fit
  uses the default 60° diagonal camera while keeping the supplied metadata.
  Without a sidecar each frame lasts one tick. Audio is excluded.

## Reference experiment

Two synthetic Google GNM clips, 100 drawings each at 384 × 480 and 10 Hz,
were fitted with and without the first drawing as a reference. All 200
drawings yielded a face. The initial reference came from the unanchored
fit, so the experiment measures the effect of **locking shape**, without
introducing extra 3D information.

| Development clip | Median change in pair length, mm | With reference, mm | Median GLR projection gap, px | With reference, px |
|---|---:|---:|---:|---:|
| set_01 | 0.631 | 0.417 | 0.275 | 0.234 |
| set_02 | 0.415 | 0.267 | 0.411 | 0.326 |

The median change in pair length fell by **34% and 36%**. To repeat the
calculation, reshape `expression_basis` to 383 × 729 × 3 and take the
Euclidean norm over the first and last axes. Choose the 88 markers in
the lowest quartile with `weights[:, 1] > 0.95`. Keep the 3,437 unordered
pairs separated by over 40 mm in the neutral template. Pool absolute
changes in 3D pair distance over successive frames and take the median.
For the second metric project every fitted XYZ with its timeline camera
and take the median 2D distance to the corresponding GLR observation.
Rigid movement leaves true pair lengths unchanged. The measurements
indicate temporal stability and agreement with the detector. Neither
establishes true depth or visual quality. The model's estimator used all
four sample clips during training.

The local run used a Ryzen 9 7900X, Python 3.12.16, NumPy 2.6.0, OpenCV
5.1.0 and ONNX Runtime 1.32.0 on CPU, with four inference threads and one
OpenBLAS thread. Floating-point libraries can change the low bits of
newly fitted records. For a codec comparison, reuse the same exported
files. To reproduce with the [pinned synthetic clips and source hashes](https://github.com/google/GNM/blob/aa3c1150a8b0ab75304cd8784a840accb5a47f0c/gnm/prediction/fitter/sample_data/README.md)
from Google LLC (GNM Team), use fresh directories and the model setup above.

```sh
base=https://raw.githubusercontent.com/google/GNM/aa3c1150a8b0ab75304cd8784a840accb5a47f0c/gnm/prediction/fitter/sample_data/video
for name in set_01 set_02
do
  curl -fL "$base/$name/clip_01.mp4" -o "bench/data/$name.mp4" || exit 1
  python human/track.py "bench/data/$name.mp4" "bench/data/$name" --model-dir "$models" --mode both
  python human/track.py "bench/data/$name.mp4" "bench/data/$name-ref" --model-dir "$models" \
    --reference "bench/data/$name/landmarks/0000000.splat"
done
```

See the [model notice](https://huggingface.co/sayakaaiart/gnm-v4-lite/blob/5c626890145ff9773ec131a3516e336d206893e8/NOTICE)
for attribution to GNM Tracker contributors, Google GLR and GNM, Salvador
Medina and YuNet. Weights, videos and per-frame data stay outside Git.
