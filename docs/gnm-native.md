# Video, still images and mesh-free portraits

[track.py](../human/track.py) takes an ordinary local video, one 8-bit RGB(A)
image, or a directory of images in filename order. It samples each frame. Optional GNM tracking follows **one face**.

| Mode | Use it for | Output per drawing |
|---|---|---|
| `landmarks` (default with models) | A sparse animated head with stable point order | 729 camera-space records in a 32-byte-per-point `.splat` |
| `raster` (default without models) | The entire frame, including bodies, hair and background | Packed RGBA8 and, when available, 729 image-space landmarks to guide the native 16-byte fitter |
| `scene` (with depth maps) | The full visible scene, with parallax | 32-byte color splats using a [depth image for each frame](guides.md) |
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
notices with the files. For raster or scene guidance, omit `params.onnx` and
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
The CLI defaults to adaptive for raster and human for the 3D modes. The separate [guide generator](guides.md#generate-guides-on-the-device) can also use CPU or CUDA.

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

## Fitting a whole shot

For a clip that begins in profile, try a two-pass fit. The first pass
estimates one neutral shape from all accepted observations in each
uninterrupted track. A later clear pose can also guide earlier frames.
The second pass revisits the source for each frame's colors, pose and
expression. The landmark image network runs once per tracking step.
A temporary file holds about 8.8 kB of observations per frame. Keep the
source unchanged until both passes finish.

```sh
python human/track.py clip.mp4 shot --model-dir "$models" --mode portrait --shot --splatreel target/release/splatreel
```

A cut, lost detection or fresh acquisition separates tracks. Mark known
cuts with `--timing`. A supplied keyframe or reference takes precedence
from its frame until the next anchor, cut or loss. `shot_shapes` in
`track.json` gives the track start, count of shape observations, first
usable pose and earliest frame it could guide. With `--mode both`, the
second pass changes only the 3D landmark fit. Whole-shot fitting models
one head at a time. It does not jointly reconstruct the rest of a scene.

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
  pixels and omits the `.glr`. If the parameter estimator rejects the pose but
  the visible landmarks remain reliable, the fitter tries to align the
  last usable 3D shape to the current image with a rotation and translation.
  The refit checks depth and projection error. It can preserve a turned
  profile but may miss changes in expression. A failed fit falls back to
  a 27 × 27 grid sampling the **current** frame at a nominal depth of one
  metre. A change between grid and face starts a key. Inspect the
  zero-based `missing_glr`, `pose_refit` and `fallback_grid` lists in `track.json`, or use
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

## Results

On four synthetic portrait clips, holding the first estimated shape
reduced the median change in marker-pair length by 19–42%. Fitting the
whole shot reduced it by 20–43%. The projections on two clips moved
slightly farther from their image landmarks. The
[measurements and reproduction steps](../bench/fitting.md) include
two live-action shots, the effect of facial guidance on full-frame image
quality and the cost of CPU, CUDA, Wasm and WebGPU tracking.

See the [model notice](https://huggingface.co/sayakaaiart/gnm-v4-lite/blob/5c626890145ff9773ec131a3516e336d206893e8/NOTICE)
for attribution to GNM Tracker contributors, Google GLR and GNM, Salvador
Medina and YuNet. Local model files and source footage stay outside Git. The [portrait demo](../demo/README.md) includes the fitted splats and renders with their credits.
