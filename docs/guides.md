# Detail masks and full-scene depth

[Try a 3D fit in the browser](https://haileystorm.github.io/splatreel/fit/#scene) · [Measured quality and cost](../bench/guides.md) · [Portrait fitting](gnm-native.md)

Choose **Fit and encode** on the built-in sample. Each frame supplies its
own depth buffer. Move **Camera shift** to see the nearer strands of the
knot move relative to the farther ones. Uncheck **Fill exposed gaps** to
see where a change of viewpoint reveals missing data. Filling a gap
changes only the preview. The saved file contains the fitted splats.

## Which guide should I use?

| Goal | Input | What changes |
|---|---|---|
| Keep detail in one part of the picture | Fixed box or 8-bit mask | Smaller cells in the selected area |
| Follow a moving subject | First-frame box and EdgeTAM, or one mask per drawing | The detail area moves with the subject |
| Protect facial features | [GNM Lite](gnm-web.md) | Confident landmarks request fine cells |
| Keep an existing subdivision | Aligned 16-byte `.raw` or timed `.sreel` | Fine footprints request more detail |
| See parallax across the frame | Depth images, or Depth Anything V2 Small | 32-byte camera-space splats for the visible scene |
| Hold head shape across a turn | [Whole shot, keyframe or 729-point reference](gnm-native.md#guiding-the-fit-with-a-keyframe-or-reference) | One tracked 3D head |

For a full frame, combine any of the first five guides. The strongest
detail request wins at each location. A mask leaves the background in
the image and never cuts out the subject. Supply alpha in the source
RGBA if you want transparency. A depth image controls geometry. Neither
the models nor their input guides are needed at playback.

## In the browser

1. Open a local still or video in the [fitter](https://haileystorm.github.io/splatreel/fit/).
   Pick the part of the clip, sampling rate and output size.
2. Choose **Full frame · registered** for a flat fit, or **3D scene · depth**
   for a visible surface. In scene mode choose **Depth maps** or **Depth
   Anything V2 Small**.
3. Under **Extra detail**, choose **Fixed box**, **Follow subject · EdgeTAM**
   or **Detail masks**. Drag on the first source frame or type the box
   bounds in pixels. The coordinates refer to the displayed fitting
   resolution. A static rectangle needs no model.
4. For model-assisted fits, choose the required files together via
   **Files** or **Model folder**. Choose **Model processing** independently
   from **Compression**, then **Fit and encode**. Scrub the comparison
   before saving the `.sreel`.

The fitter reads media and model files on the device. **Remember file
locations** is optional. It saves model file handles in this browser
for this origin. Browsers may require permission again. **Forget** clears
the saved handles. The site serves the fitting code, codec and, only for
model-assisted work, ONNX Runtime. It never fetches model weights.
For threaded CPU inference, [serve the app locally](web.md#build) with
cross-origin isolation. Codec workers also run without isolation.

## Use existing maps locally

Follow the [CLI and Python setup](gnm-native.md#run-locally). Use fresh
output directories. These operations require no model runtime.

```sh
cli=target/release/splatreel
python human/track.py clip.mp4 detail --mask masks/ --splatreel "$cli"
python human/track.py clip.mp4 scene --depth depth/ --mask masks/ --codec best --splatreel "$cli"
"$cli" verify scene/scene.sreel
```

`--depth` selects scene mode. `--mask` alone selects raster mode. Either
can also take a single map, repeated on every frame. For a directory,
give one map per input image in sorted filename order, using zero-padded
numbers. A hold needs just one map. In the browser, select one map or a
set that matches the sampled frames and output grid. Maps must already be
aligned, with the same dimensions as the frame.

| Data | Grayscale image | Packed file |
|---|---|---|
| Detail | 8-bit PNG | `.mask`, one unsigned byte per pixel |
| Optical-axis depth | 16-bit PNG, **positive millimetres** | `.depth`, one little-endian uint16 per pixel |

Use noninterlaced grayscale PNGs without alpha. The native adapter also
accepts PGM. Packed rows run top to bottom without padding. In a detail
mask, values 0–63 use ordinary fitting, 64–191 halve the color variation
threshold and 192–255 reduce it to one quarter. The finest level is
one pixel. An unusually complex frame can reach the record limit and
require coarser cells.

For depth, supply camera-space Z from 1 through 65,535 mm, including at
transparent pixels. Convert inverse depth and distance along a ray first.
Use `--timing` for [calibrated cameras, cuts and holds](gnm-native.md#what-the-files-contain).
In scene mode, even a solid-color cell subdivides across a depth jump
greater than about 1.6%, subject to the same record budget. The rounded
mean depth of each cell sets its position and footprint. The fit snaps
positions and radii to the same grid as a portrait. Preserve the source
map separately if you need its original pixels.

The CLI also accepts `human-fit` for registered drawings and `scene-fit`
for camera-space drawings. Both use the [usual timeline](../README.md#pack-existing-splats),
with `.rgba` in the path column and optional sibling `.glr` and `.mask`
files. Scene mode also reads a sibling `.depth` for each drawing.
Both accept an optional registered reference as the final argument.

## Generate guides on the device

[guides.py](../human/guides.py) makes reusable maps. Inspect or edit them
before fitting. A fixed rectangle works with just NumPy and OpenCV.

```sh
python human/guides.py clip.mp4 boxes --box 100,50,320,340 --box 35=190,40,410,330
python human/track.py clip.mp4 boxed --mask boxes/mask --splatreel "$cli"
```

Boxes use `left,top,right,bottom` in source pixels with exclusive right
and bottom bounds. The optional prefix gives a zero-based drawing index.
A new box replaces the old one. With EdgeTAM it starts a new track.
A cut in the optional `--timing` file clears the previous subject and
the depth filter. Use the same timing file for both tools. With no new
box after a cut the detail mask stays black.

### Local model files

Choose only the models you need. Use these exact exports. Both adapters
check the hashes of the files before using them.

| Model | Files | Total download |
|---|---|---:|
| [EdgeTAM video ONNX](https://huggingface.co/jax-image-tools/edgetam-video-onnx/tree/8ca3d3e4169938e65b552cdf14542fde25e8badb) and [EdgeTAM checkpoint](https://huggingface.co/yonigozlan/EdgeTAM-hf/tree/c266ce53b3fc00f0f495b583f6a116c4e57f53bb) | `vision_encoder.onnx`, `mask_decoder.onnx`, `memory_attention.onnx`, `memory_encoder.onnx`, `model.safetensors` | 121.1 MB |
| [Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx) | FP32 `model.onnx` | 99.1 MB |

The four tracking graphs use two small learned arrays from the separate
checkpoint. Keep all five tracking files together. The browser reads
only the top level of a selected folder. Keep upstream licenses and
notices with your copies. These explicit download commands place both
sets in one directory.

```sh
models=bench/data/guides
mkdir -p "$models"
url=https://huggingface.co/jax-image-tools/edgetam-video-onnx/resolve/8ca3d3e4169938e65b552cdf14542fde25e8badb
for f in vision_encoder.onnx mask_decoder.onnx memory_attention.onnx memory_encoder.onnx
do
  curl -fL "$url/$f" -o "$models/$f" || exit 1
done
curl -fL https://huggingface.co/yonigozlan/EdgeTAM-hf/resolve/c266ce53b3fc00f0f495b583f6a116c4e57f53bb/model.safetensors -o "$models/model.safetensors"
curl -fL https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx -o "$models/model.onnx"
```

For CPU inference install `onnxruntime` in the Python environment. For
CUDA use a compatible `onnxruntime-gpu` installation with cuDNN and pass
`--device cuda` to the guide generator. Select a box within your own
frame. To produce only masks, omit `--depth-model`. For depth alone,
omit `--edgetam` and `--box`.

```sh
python human/guides.py clip.mp4 maps --box 100,50,320,340 --edgetam "$models" \
  --depth-model "$models/model.onnx"
python human/track.py clip.mp4 fitted --depth maps/depth --mask maps/mask \
  --codec best --splatreel "$cli"
```

A tracked mask expands by three pixels by default. Use `--margin 0` for
the raw silhouette or `--weight 128` for moderate detail. `--raw` writes
packed maps. Use `--near` and `--far` to change the virtual range from
800–1,200 mm. The monocular model estimates **relative depth**. The tool
maps the central 98% of each frame's estimates into that range and
smooths small changes where colors agree. An external depth map bypasses
both steps. Scene cuts, mirrors, transparent objects, occlusion and
rapid motion can all fool a single-view estimate. A camera shift may
reveal holes or stretch an outline. The fit cannot recover an unseen
surface or put a moving camera on a shared world trajectory.
